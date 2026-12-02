"""GeoScan_auto 采砂船激光雷达体积测量系统（v4.2 算法 + 触屏风格 + GeoScan 原生 3D 实时预览）。

核心融合：
1. 算法完全采用 lidar_v-measure_v4.2（config_loader + sand_pipeline + 船底局部平面补洞 + 船底投影 TIN + 隔板洞口识别）。
2. 界面深度参考 lidar_v-measure_v4.2 的 touch_ui.py 风格（#f1f5f8 / #183042 / #176b8a 海洋蓝灰触屏风、
   单窗口全屏切页、响应式缩放、PagedList 大触控列表），并彻底取消 Linux Tk 粗体字重，解决中文方块乱码。
3. 开启 GeoScan 原生 C++ RViz 实时 3D 点云预览（open_rviz: true），扫描期间主窗口收起、
   顶部铺满 GeoScan 原生实时 3D 点云，底部弹出置顶触控条（实时计时 + 结束本站），不卡顿且体验与 GeoScan 一致。
4. 全程通过 RuntimeReport 从启动记录到退出，实时写入 logs/latest_run.log。
"""

from __future__ import annotations

import json
import math
import os
import platform
import queue
import shutil
import subprocess
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk
import yaml

from auto_cut import crop_with_spec, derive_crop_spec, save_crop_spec
from bottom_equation_fit import fit_bottom_plane_file
from config_loader import load_measurement_config
from geoscan_bridge import DeviceSnapshot, GeoScanBridge
from gui_records import (
    display_log_text,
    history_records,
    load_history_details,
    measurement_time,
    natural_ship_key,
)
from hole_volume import run_hole_volume
from registration_b_a import align_after_to_before
from runtime_report import RuntimeReport
from sand_pipeline import run_sand_pipeline
from v_measure import (
    read_point_cloud,
    register_and_merge_scans,
    save_matrix,
    write_json,
    write_point_cloud,
)


PROJECT_ROOT = Path(__file__).resolve().parent
RECORDS_ROOT = PROJECT_ROOT / "records"
REGISTRY_PATH = RECORDS_ROOT / "records.json"
TASKS_ROOT = RECORDS_ROOT / "tasks"
COMPUTATION_LOCK = threading.Lock()


def serialized_computation(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        if not COMPUTATION_LOCK.acquire(blocking=False):
            raise RuntimeError("已有计算任务正在运行，请等待完成后再启动新的任务。")
        try:
            return function(*args, **kwargs)
        finally:
            COMPUTATION_LOCK.release()
    return guarded


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_name(value: str) -> str:
    value = value.strip()
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    cleaned = "".join(char if char in allowed else "_" for char in value)
    return cleaned or "unnamed"


def load_yaml_config() -> dict[str, Any]:
    """统一读取本目录 config.yaml（兼容 v4.2 的 config_loader + geoscan 配置段）。"""
    config = load_measurement_config(PROJECT_ROOT / "config.yaml")
    config.setdefault("visualization", {})["enabled"] = False
    config.setdefault("geoscan", {})
    return config


def detect_chinese_font(root: tk.Tk, report: RuntimeReport | None = None) -> str:
    """精准选择简体中文字体（绝不误选 TC/KR/JP 导致简体字变方块）。

    注意：conda-forge 的 Tk 虽然支持 Xft 渲染 fontconfig 字体，但 tkfont.families()
    可能不列出所有 CJK 家族，因此必须直接基于 fc-list :lang=zh-cn 与 fc-match 选出
    SC / WenQuanYi 简体字体，绝不回退到 fc_zh[0] (往往是 Noto Sans CJK TC)。
    """
    if platform.system() == "Windows":
        chosen = "Microsoft YaHei UI"
        if report:
            report.log("FONT", f"Windows 字体: {chosen}")
        return chosen

    tk_families = list(tkfont.families(root))
    tk_lower = {name.lower(): name for name in tk_families}

    fc_zh: list[str] = []
    try:
        proc = subprocess.run(
            ["fc-list", ":lang=zh-cn", "family"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                for part in line.split(","):
                    name = part.strip()
                    if name and name not in fc_zh:
                        fc_zh.append(name)
    except Exception:
        pass
    fc_lower = {name.lower(): name for name in fc_zh}

    fc_matched = ""
    try:
        proc = subprocess.run(
            ["fc-match", ":lang=zh-cn", "-f", "%{family[0]}"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0:
            fc_matched = proc.stdout.strip()
    except Exception:
        pass

    # 严格按简体中文字体优先级匹配（同时检查 fc_lower 与 tk_lower，彻底避免跳过 Noto Sans CJK SC！）
    preferred_sc = [
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Droid Sans Fallback",
        "Noto Sans CJK SC",
        "Source Han Sans CN",
        "Noto Serif CJK SC",
        "AR PL UMing CN",
        "AR PL UKai CN",
        "Microsoft YaHei",
        "SimHei",
    ]
    chosen = ""
    for cand in preferred_sc:
        key = cand.lower()
        if key in fc_lower:
            chosen = fc_lower[key]
            break
        if key in tk_lower:
            chosen = tk_lower[key]
            break

    # 若优先级表未命中，优先使用 fc-match 给出的非 TC/KR/JP/HK 字体
    def _is_non_sc(name: str) -> bool:
        upper = f" {name.upper()} "
        return any(tag in upper for tag in (" TC ", " JP ", " KR ", " HK ", " CJK TC", " CJK JP", " CJK KR", " CJK HK"))

    if not chosen and fc_matched and not _is_non_sc(fc_matched):
        chosen = fc_matched

    if not chosen:
        for fam in fc_zh:
            if not _is_non_sc(fam):
                chosen = fam
                break

    if not chosen:
        chosen = "Noto Sans CJK SC"

    # 校验 Tk 实际解析出的字体信息，写入调试报告方便核对
    actual_info: dict[str, Any] = {}
    try:
        probe = tkfont.Font(root=root, family=chosen, size=-24, weight="normal")
        actual_info = dict(probe.actual())
    except Exception:
        pass

    if report:
        report.log(
            "FONT",
            f"最终选用简体字体: {chosen!r} (fc-match={fc_matched!r})",
            {
                "tk_actual": actual_info,
                "fc_zh_sc_candidates": [f for f in fc_zh if not _is_non_sc(f)][:12],
                "fc_zh_total": len(fc_zh),
            },
        )
    return chosen


class SystemOskGuard:
    """运行期间自动抑制 Ubuntu GNOME 系统 26 键虚拟键盘，退出时原样恢复。"""

    SCHEMA = "org.gnome.desktop.a11y.applications"
    KEY = "screen-keyboard-enabled"

    def __init__(self, report: RuntimeReport | None = None):
        self.report = report
        self._prev_value: str | None = None
        self._suppressed = False

    def suppress(self) -> None:
        if platform.system() == "Windows" or shutil.which("gsettings") is None:
            return
        try:
            proc = subprocess.run(
                ["gsettings", "get", self.SCHEMA, self.KEY],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0:
                self._prev_value = proc.stdout.strip()
            subprocess.run(
                ["gsettings", "set", self.SCHEMA, self.KEY, "false"],
                capture_output=True,
                timeout=2,
            )
            self._suppressed = True
            if self.report:
                self.report.log("OSK", f"已临时关闭 GNOME 系统虚拟键盘 (原值={self._prev_value!r})")
        except Exception as exc:
            if self.report:
                self.report.log("OSK", f"抑制系统虚拟键盘失败: {exc}")

    def restore(self) -> None:
        if not self._suppressed or platform.system() == "Windows" or shutil.which("gsettings") is None:
            return
        try:
            if self._prev_value in ("true", "false"):
                subprocess.run(
                    ["gsettings", "set", self.SCHEMA, self.KEY, self._prev_value],
                    capture_output=True,
                    timeout=2,
                )
                if self.report:
                    self.report.log("OSK", f"已恢复 GNOME 系统虚拟键盘设置: {self._prev_value}")
        except Exception:
            pass
        finally:
            self._suppressed = False


def tile_rviz_above_hud(screen_w: int, screen_h: int, hud_height: int, report: RuntimeReport | None = None) -> None:
    """尽最大努力将 GeoScan 原生 RViz 窗口置前并排布到悬浮底栏上方（若系统装有 wmctrl）。"""
    if platform.system() == "Windows":
        return
    if shutil.which("wmctrl") is None:
        return
    target_h = max(240, screen_h - hud_height)
    try:
        proc = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True, timeout=2)
        if proc.returncode != 0:
            return
        for line in proc.stdout.splitlines():
            low = line.lower()
            if "rviz" in low:
                win_id = line.split()[0]
                subprocess.run(
                    ["wmctrl", "-i", "-r", win_id, "-b", "remove,maximized_vert,maximized_horz"],
                    capture_output=True,
                    timeout=2,
                )
                subprocess.run(
                    ["wmctrl", "-i", "-r", win_id, "-e", f"0,0,0,{screen_w},{target_h}"],
                    capture_output=True,
                    timeout=2,
                )
                subprocess.run(["wmctrl", "-i", "-a", win_id], capture_output=True, timeout=2)
                if report:
                    report.log("RVIZ", f"已自动置前并排布 RViz 窗口 {win_id}: {screen_w}x{target_h}")
                break
    except Exception:
        pass


def focus_main_window_wm(title: str, report: RuntimeReport | None = None) -> None:
    """配合 wmctrl 强制激活主窗口，避免 GNOME 焦点保护导致窗口留在后台。"""
    if platform.system() == "Windows" or shutil.which("wmctrl") is None:
        return
    try:
        subprocess.run(["wmctrl", "-a", title], capture_output=True, timeout=2)
        if report:
            report.log("WINDOW", f"wmctrl 已激活主窗口: {title}")
    except Exception:
        pass


# ====================================================================
# 任务记录与 v4.2 测量后端（与 lidar_v-measure_v4.2 完全兼容）
# ====================================================================
class RecordStore:
    """基于 JSON 的轻量任务索引，保存在本机 records/records.json。"""

    def __init__(self, path: Path = REGISTRY_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {"version": 1, "records": []}
        self.load()
        self.reconcile_missing_outputs()

    def load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                with self.path.open("r", encoding="utf-8") as stream:
                    loaded = json.load(stream)
                if isinstance(loaded, dict) and isinstance(loaded.get("records"), list):
                    self._data = loaded
            except (OSError, json.JSONDecodeError):
                self._data = {"version": 1, "records": []}
        return self._data

    def save(self) -> None:
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self._data, stream, ensure_ascii=False, indent=2)
        temporary.replace(self.path)

    @property
    def records(self) -> list[dict[str, Any]]:
        return self._data.setdefault("records", [])

    def add(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self.save()

    def update(self, record_id: str, **changes: Any) -> dict[str, Any] | None:
        for record in self.records:
            if record.get("record_id") == record_id:
                record.update(changes)
                self.save()
                return record
        return None

    @staticmethod
    def _has_result_file(record: dict[str, Any]) -> bool:
        output_path = record.get("output_path")
        if not output_path:
            return False
        try:
            path = Path(str(output_path))
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def reconcile_missing_outputs(self) -> None:
        changed = False
        for record in self.records:
            if record.get("stage") not in {"before", "after"}:
                continue
            if record.get("status") != "success" or self._has_result_file(record):
                continue
            record["status"] = "stale"
            record["stale_at"] = now_text()
            record["stale_reason"] = "配准结果文件不存在或为空"
            changed = True
        if changed:
            self.save()

    def successful(self, stage: str) -> list[dict[str, Any]]:
        return [
            record
            for record in self.records
            if record.get("stage") == stage
            and record.get("status") == "success"
            and self._has_result_file(record)
        ]

    def known_ship_ids(self) -> list[str]:
        ships = {
            str(record.get("ship_id", "")).strip()
            for record in self.records
            if str(record.get("ship_id", "")).strip()
        }
        return sorted(ships, key=natural_ship_key)

    def latest_successful(self, ship_id: str, stage: str) -> dict[str, Any] | None:
        candidates = [
            record for record in self.successful(stage) if record.get("ship_id") == ship_id
        ]
        return max(candidates, key=lambda item: item.get("completed_at", ""), default=None)


def validate_pcd_directory(directory: str) -> tuple[Path, list[Path]]:
    path = Path(directory).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"输入目录不存在：{path}")
    if not path.is_dir():
        raise NotADirectoryError(f"输入路径不是目录：{path}")
    files = sorted(
        (item for item in path.iterdir() if item.is_file() and item.suffix.lower() == ".pcd"),
        key=lambda item: item.name.lower(),
    )
    if not files:
        raise FileNotFoundError(f"目录中没有 PCD 文件：{path}")
    return path, files


def infer_collection_time(files: list[Path]) -> str:
    from backend_core import infer_collection_time as _infer_collection_time

    return _infer_collection_time(files)


def make_record_id(ship_id: str, stage: str) -> str:
    return f"{safe_name(ship_id)}_{stage}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


def _replace_path_prefix(value: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(value, str):
        result = value.replace(old_prefix, new_prefix)
        return result.replace(old_prefix.replace("\\", "/"), new_prefix.replace("\\", "/"))
    if isinstance(value, list):
        return [_replace_path_prefix(item, old_prefix, new_prefix) for item in value]
    if isinstance(value, dict):
        return {key: _replace_path_prefix(item, old_prefix, new_prefix) for key, item in value.items()}
    return value


def _relocate_task_record(record: dict[str, Any], task_dir: Path, bucket: str) -> Path:
    if bucket not in {"success", "failed"}:
        raise ValueError(f"不支持的任务归档状态：{bucket}")
    task_dir = task_dir.resolve()
    destination = (TASKS_ROOT / safe_name(str(record["ship_id"])) / bucket / task_dir.name).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if task_dir != destination:
        if destination.exists():
            raise FileExistsError(f"任务归档目录已存在：{destination}")
        shutil.move(str(task_dir), str(destination))
    updated = _replace_path_prefix(record, str(task_dir), str(destination))
    record.clear()
    record.update(updated)
    record["task_directory"] = str(destination)
    warnings = []
    for artifact in destination.rglob("*"):
        if not artifact.is_file() or artifact.suffix.lower() not in {".json", ".yaml", ".yml"}:
            continue
        try:
            text = artifact.read_text(encoding="utf-8-sig")
            is_json = artifact.suffix.lower() == ".json"
            payload = json.loads(text) if is_json else yaml.safe_load(text)
            repaired = _replace_path_prefix(payload, str(task_dir), str(destination))
            if repaired != payload:
                content = (
                    json.dumps(repaired, ensure_ascii=False, indent=2)
                    if is_json
                    else yaml.safe_dump(repaired, allow_unicode=True, sort_keys=False)
                )
                tmp = artifact.with_name(artifact.name + ".archive_tmp")
                tmp.write_text(content, encoding="utf-8")
                tmp.replace(artifact)
        except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
            warnings.append(f"{artifact.name}: {type(exc).__name__}: {exc}")
    if warnings:
        record["archive_warnings"] = warnings
    if "run_id" in record:
        record["report_path"] = str(destination / "measurement_report.json")
        record.setdefault("outputs", {}).setdefault("log", str(destination / "volume.log"))
        write_json(destination / "measurement_report.json", record)
    write_json(destination / "task_record.json", record)
    return destination


def run_before_hole_volume(
    input_path: Path,
    task_dir: Path,
    config: dict[str, Any],
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    hole_config = dict(config.get("before_hole_volume", {}))
    if not hole_config.get("enabled", True):
        return {"enabled": False}
    source_config = Path(str(hole_config.get("config_path", PROJECT_ROOT / "hole_volume_config.yaml")))
    if not source_config.is_absolute():
        source_config = PROJECT_ROOT / source_config
    if not source_config.exists():
        raise FileNotFoundError(f"找不到内置洞口模块配置：{source_config}")
    hole_output_dir = task_dir / "partition_hole_volume"
    if log:
        log("\n=== 装砂前隔板洞口识别与体积计算 ===\n")
    summary = run_hole_volume(input_path, hole_output_dir, source_config)
    if log:
        log(
            f"隔板洞口识别完成：洞口 {summary['hole_count']} 个，"
            f"保留 {summary['kept_hole_count']} 个，体积 {summary['total_volume_m3']:.6f} m³\n"
        )
    return summary


@serialized_computation
def run_registration(
    store: RecordStore,
    ship_id: str,
    stage: str,
    input_directory: str,
    collection_time: str,
    log: Callable[[str], None] | None = None,
    existing_task_dir: Path | None = None,
    hole_scan_enabled: bool | None = None,
) -> dict[str, Any]:
    """执行 v4.2 多视点配准与空舱隔板洞口识别，并登记结果。"""
    if stage not in {"before", "after"}:
        raise ValueError(f"不支持的配准阶段：{stage}")
    ship_id = ship_id.strip()
    if not ship_id:
        raise ValueError("船号不能为空")
    input_path, scan_paths = validate_pcd_directory(input_directory)
    from backend_core import sync_stage_pcd_dir

    stage_pcd_dir = sync_stage_pcd_dir(ship_id, stage, scan_paths)
    config = load_yaml_config()

    if existing_task_dir is not None:
        task_dir = Path(existing_task_dir)
        record_id = task_dir.name
    else:
        record_id = make_record_id(ship_id, stage)
        task_dir = TASKS_ROOT / safe_name(ship_id) / "running" / record_id
    task_dir.mkdir(parents=True, exist_ok=True)
    output_path = task_dir / f"{stage}_full.pcd"
    transform_dir = task_dir / "transforms"
    log_path = task_dir / "registration.log"
    record: dict[str, Any] = {
        "record_id": record_id,
        "ship_id": ship_id,
        "stage": stage,
        "status": "running",
        "input_directory": str(input_path),
        "input_directories": [str(input_path)],
        "input_files": [str(path) for path in scan_paths],
        "stage_pcd_directory": str(stage_pcd_dir) if stage_pcd_dir is not None else "",
        "collection_time": collection_time.strip() or infer_collection_time(scan_paths),
        "started_at": now_text(),
        "task_directory": str(task_dir),
        "output_path": str(output_path),
        "log_path": str(log_path),
    }
    store.add(record)
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
            class Tee:
                def write(self, value: str) -> int:
                    log_file.write(value)
                    log_file.flush()
                    if log:
                        log(value)
                    return len(value)

                def flush(self) -> None:
                    log_file.flush()

            stream = Tee()
            with redirect_stdout(stream), redirect_stderr(stream):
                print(f"船号：{ship_id}")
                print(f"阶段：{'空舱' if stage == 'before' else '装砂'}配准")
                print(f"输入目录：{input_path}")
                merged, report = register_and_merge_scans(
                    scan_paths=scan_paths,
                    label=stage,
                    output_path=output_path,
                    transform_dir=transform_dir,
                    params=config["multi_view_registration"],
                    config=config,
                )
                del merged
                write_json(task_dir / "registration_report.json", report)
                if stage == "before":
                    if hole_scan_enabled is False:
                        record["hole_volume"] = {
                            "enabled": False, "status": "skipped_by_user",
                            "hole_count": 0, "kept_hole_count": 0, "total_volume_m3": 0.0,
                        }
                        if log:
                            log("\n=== 装砂前跳过隔板洞口扫描（按用户选择，洞口体积为 0）===\n")
                    else:
                        record["hole_volume"] = run_before_hole_volume(
                            output_path, task_dir, config, log=log
                        )
        if not output_path.exists():
            raise RuntimeError("配准结束，但没有生成合并点云")
        record.update(
            status="success",
            completed_at=now_text(),
            report_path=str(task_dir / "registration_report.json"),
            report=report,
        )
        _relocate_task_record(record, task_dir, "success")
        changes = dict(record)
        changes.pop("record_id", None)
        store.update(record_id, **changes)
        return record
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        record.update(status="failed", completed_at=now_text(), error=error)
        _relocate_task_record(record, task_dir, "failed")
        changes = dict(record)
        changes.pop("record_id", None)
        store.update(record_id, **changes)
        raise


@serialized_computation
def run_volume_calculation(
    store: RecordStore,
    after_record: dict[str, Any],
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """执行 v4.2 前后配准 + 自动裁剪 + 底面拟合 + 船底局部平面补洞 + 船底投影 TIN 体积计算。"""
    ship_id = str(after_record["ship_id"])
    before_record = store.latest_successful(ship_id, "before")
    if before_record is None:
        raise ValueError(f"船号 {ship_id} 没有空舱基准，请先完成空舱采集。")
    config = load_yaml_config()
    before_path = Path(before_record["output_path"])
    after_path = Path(after_record["output_path"])
    if not before_path.exists() or not after_path.exists():
        raise FileNotFoundError("登记的配准结果文件不存在，请重新采集")

    run_id = f"volume_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    output_dir = TASKS_ROOT / safe_name(ship_id) / "running" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "volume.log"
    before_hole = before_record.get("hole_volume") or {}
    hole_volume_m3 = float(before_hole.get("total_volume_m3", 0.0) or 0.0)
    report: dict[str, Any] = {
        "run_id": run_id,
        "ship_id": ship_id,
        "collection_time": after_record.get("collection_time"),
        "before_record_id": before_record.get("record_id"),
        "after_record_id": after_record.get("record_id"),
        "before_input_directory": before_record.get("input_directory"),
        "after_input_directory": after_record.get("input_directory"),
        "before_input_files": before_record.get("input_files", []),
        "after_input_files": after_record.get("input_files", []),
        "started_at": now_text(),
        "outputs": {},
    }

    class Tee:
        def __init__(self, file_handle):
            self.file_handle = file_handle

        def write(self, value: str) -> int:
            self.file_handle.write(value)
            self.file_handle.flush()
            if log:
                log(value)
            return len(value)

        def flush(self) -> None:
            self.file_handle.flush()

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
            with redirect_stdout(Tee(log_file)), redirect_stderr(Tee(log_file)):
                before_full = read_point_cloud(before_path)
                after_full = read_point_cloud(after_path)
                transform_dir = output_dir / "transforms"
                print("=== 1. 装砂后到装砂前坐标系配准 ===")
                before_after_config = dict(config["before_after_registration"])
                before_after_config.pop("use_curvature_filter", None)
                after_aligned, transform, ba_report = align_after_to_before(
                    source_after=after_full,
                    target_before=before_full,
                    **before_after_config,
                )
                aligned_path = output_dir / "03_after_aligned_to_before.pcd"
                write_point_cloud(aligned_path, after_aligned)
                save_matrix(transform, transform_dir / "03_T_after_to_before")
                write_json(output_dir / "03_before_after_registration_report.json", ba_report)

                print("=== 2. 船舱区域裁剪 ===")
                crop_spec, _, _ = derive_crop_spec(before_full, **config["auto_cut"])
                crop_spec_path = output_dir / "04_crop_spec.json"
                save_crop_spec(crop_spec, crop_spec_path)
                before_crop, _ = crop_with_spec(before_full, crop_spec)
                after_crop, _ = crop_with_spec(after_aligned, crop_spec)
                before_crop_path = output_dir / "04_before_crop.pcd"
                after_crop_path = output_dir / "04_after_crop.pcd"
                write_point_cloud(before_crop_path, before_crop)
                write_point_cloud(after_crop_path, after_crop)

                print("=== 3. 空仓底面拟合与补全 ===")
                bottom_filled_path = output_dir / "05_before_bottom_filled.pcd"
                bottom_plane_path = output_dir / "05_bottom_plane.json"
                _, bottom_plane, bottom_report, _ = fit_bottom_plane_file(
                    before_crop_path,
                    output_path=bottom_filled_path,
                    plane_output=bottom_plane_path,
                    visualize=False,
                    **config["bottom_plane"],
                )

                print("=== 4-5. v4.2 泥砂局部平面补洞与船底投影 TIN 体积计算 ===")
                sand_result = run_sand_pipeline(after_crop_path, output_dir, bottom_plane, config)
                volume = sand_result["volume_m3"]
                volume_report = sand_result["volume_report"]
                if sand_result["fill_report"] is not None:
                    report["fill_holes"] = sand_result["fill_report"]

        report.update(
            status="success",
            completed_at=now_text(),
            tin_volume_m3=float(volume),
            hole_volume_m3=hole_volume_m3,
            volume_m3=float(volume) + hole_volume_m3,
            volume_total_m3=float(volume) + hole_volume_m3,
            hole_volume=before_hole,
            bottom_plane=bottom_report,
            volume=volume_report,
            outputs={
                "aligned_after": str(aligned_path),
                "crop_spec": str(crop_spec_path),
                "before_crop": str(before_crop_path),
                "after_crop": str(after_crop_path),
                "bottom_filled": str(bottom_filled_path),
                "bottom_plane": str(bottom_plane_path),
                **sand_result["outputs"],
                "log": str(log_path),
            },
        )
        report_path = output_dir / "measurement_report.json"
        write_json(report_path, report)
        report["report_path"] = str(report_path)
        report["task_directory"] = str(output_dir)
        _relocate_task_record(report, output_dir, "success")
        store.add(report)
        return report
    except Exception as exc:
        report.update(status="failed", completed_at=now_text(), error=f"{type(exc).__name__}: {exc}")
        _relocate_task_record(report, output_dir, "failed")
        store.add(report)
        raise


# ====================================================================
# 触控基础组件（参考 v4.2 touch_ui.py 风格）
# ====================================================================
class WrapLabel(ttk.Label):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, wraplength=1, **kwargs)
        self.bind("<Configure>", lambda event: self.configure(wraplength=max(60, event.width - 8)))


class PagedList(ttk.Frame):
    """参考 v4.2 touch_ui 的大按钮分页列表，专为触屏单手点击设计。"""

    def __init__(self, parent, app, describe, choose):
        super().__init__(parent)
        self.app, self.describe, self.choose = app, describe, choose
        self.items: list[Any] = []
        self.page = 0
        self.page_size = 3
        self.selected = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.rows = ttk.Frame(self)
        self.rows.grid(row=0, column=0, sticky="nsew")
        self.rows.columnconfigure(0, weight=1)
        self.rows.bind("<Configure>", self._resize)

        self.pager = ttk.Frame(self)
        self.pager.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.pager.columnconfigure(1, weight=1)
        self.previous = ttk.Button(
            self.pager, text="上一页", style="Nav.TButton", command=lambda: self.move(-1)
        )
        self.previous.grid(row=0, column=0, sticky="ew")
        self.page_var = tk.StringVar(value="0 / 0")
        ttk.Label(
            self.pager, textvariable=self.page_var, anchor="center", style="Small.TLabel"
        ).grid(row=0, column=1, sticky="ew")
        self.following = ttk.Button(
            self.pager, text="下一页", style="Nav.TButton", command=lambda: self.move(1)
        )
        self.following.grid(row=0, column=2, sticky="ew")

    def _resize(self, event) -> None:
        count = max(1, min(5, int(event.height / max(58, 92 * self.app.scale))))
        if count != self.page_size:
            start = self.page * self.page_size
            self.page_size = count
            self.page = start // count
            self.render()

    def set_items(self, items: list[Any], selected=None, reset: bool = False, reveal_selected: bool = False) -> None:
        self.items = list(items)
        self.selected = selected
        if reset:
            self.page = 0
        if reveal_selected and selected is not None and selected in self.items:
            idx = self.items.index(selected)
            self.page = idx // max(1, self.page_size)
        self.render()

    def move(self, delta: int) -> None:
        pages = math.ceil(len(self.items) / self.page_size) if self.items else 0
        self.page = max(0, min(max(0, pages - 1), self.page + delta))
        self.render()

    def render(self) -> None:
        for w in self.rows.winfo_children():
            w.destroy()
        for r in range(6):
            self.rows.rowconfigure(r, weight=0, uniform="", minsize=0)
        pages = math.ceil(len(self.items) / self.page_size) if self.items else 0
        self.page = max(0, min(self.page, max(0, pages - 1)))
        self.page_var.set(f"{self.page + 1 if pages else 0} / {pages}")
        self.previous.configure(state="normal" if self.page > 0 else "disabled")
        self.following.configure(state="normal" if self.page + 1 < pages else "disabled")
        if not self.items:
            self.rows.rowconfigure(0, weight=1)
            WrapLabel(self.rows, text="暂无记录", anchor="center", style="Small.TLabel").grid(
                row=0, column=0, sticky="nsew"
            )
            return
        start = self.page * self.page_size
        for row, item in enumerate(self.items[start : start + self.page_size]):
            self.rows.rowconfigure(row, weight=1, uniform="rows")
            btn = ttk.Button(
                self.rows,
                text=self.describe(item),
                style="Selected.TButton" if item == self.selected else "List.TButton",
                command=lambda val=item: self.choose(val),
            )
            btn.grid(row=row, column=0, sticky="nsew", pady=4)


class ScanHudOverlay:
    """扫描期间置顶悬浮底栏：上方完整展示 GeoScan 原生 3D RViz 点云预览，底部单手点【结束本站】。"""

    HUD_HEIGHT = 112

    def __init__(
        self,
        parent: tk.Tk,
        font_family: str,
        on_end: Callable[[], None],
        on_cancel: Callable[[], None],
    ):
        self.parent = parent
        self.win = tk.Toplevel(parent)
        self.win.title("实时扫描控制栏")
        sw = parent.winfo_screenwidth()
        sh = parent.winfo_screenheight()
        y = max(0, sh - self.HUD_HEIGHT - 4)
        self.win.geometry(f"{sw}x{self.HUD_HEIGHT}+0+{y}")
        self.win.configure(bg="#183042")
        self.win.resizable(False, False)
        try:
            self.win.attributes("-topmost", True)
        except tk.TclError:
            pass
        self.win.protocol("WM_DELETE_WINDOW", on_cancel)

        bar = tk.Frame(self.win, bg="#183042", padx=16, pady=10)
        bar.pack(fill="both", expand=True)

        self.status_var = tk.StringVar(value="扫描中…")
        self.status_label = tk.Label(
            bar,
            textvariable=self.status_var,
            bg="#183042",
            fg="#ffffff",
            font=(font_family, 20),
            anchor="w",
        )
        self.status_label.pack(side="left", fill="both", expand=True)

        self.btn_cancel = tk.Button(
            bar,
            text="取消",
            command=on_cancel,
            bg="#405c70",
            fg="#ffffff",
            activebackground="#2d4454",
            activeforeground="#ffffff",
            font=(font_family, 18),
            relief="flat",
            padx=22,
            pady=14,
        )
        self.btn_cancel.pack(side="right", padx=(12, 0))

        self.btn_end = tk.Button(
            bar,
            text="结束本站",
            command=on_end,
            bg="#176b8a",
            fg="#ffffff",
            activebackground="#104c64",
            activeforeground="#ffffff",
            disabledforeground="#b0c4d0",
            font=(font_family, 22),
            relief="flat",
            padx=32,
            pady=14,
            state="disabled",
        )
        self.btn_end.pack(side="right")

    def update_state(self, text: str, can_end: bool, bg_accent: str = "#183042") -> None:
        if not self.win.winfo_exists():
            return
        self.status_var.set(text)
        self.status_label.configure(bg=bg_accent)
        self.btn_end.configure(
            state="normal" if can_end else "disabled",
            bg="#1e7e4f" if can_end else "#5c7687",
        )
        try:
            self.win.lift()
            self.win.attributes("-topmost", True)
        except tk.TclError:
            pass

    def close(self) -> None:
        try:
            if self.win.winfo_exists():
                self.win.destroy()
        except tk.TclError:
            pass


# ====================================================================
# 主触控应用（参考 v4.2 touch_ui.py 风格）
# ====================================================================
class GeoScanAutoApp:
    def __init__(self, report: RuntimeReport) -> None:
        self.report = report
        self.osk_guard = SystemOskGuard(report=self.report)
        self.osk_guard.suppress()
        self.config = load_yaml_config()
        self.report.log("CONFIG", "已加载 v4.2 合并 config.yaml", self.config.get("geoscan"))

        self.bridge = GeoScanBridge(self.config.get("geoscan"), report=self.report)
        self.store = RecordStore()
        self._last_snapshot = DeviceSnapshot(online=False)
        self._ui_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._running = True
        self.scale = 1.0
        self._resize_id = None
        self._hud: ScanHudOverlay | None = None
        self._rviz_tiled = False

        # 当前分站采集状态
        self.cap_ship_id = ""
        self.cap_stage = "before"
        self.cap_task_dir: Path | None = None
        self.cap_raw_dir: Path | None = None
        self.cap_stations: list[dict[str, Any]] = []
        self.cap_scanning = False
        self.cap_busy = False
        self.cap_scan_started = 0.0
        self.cap_active_project = ""
        self.cap_active_index = 1
        self._details_previous = "history"

        self.root = tk.Tk()
        self.app_title = "采砂船采砂体积测量系统"
        self.root.title(self.app_title)
        self.root.configure(background="#f1f5f8")
        self.root.report_callback_exception = self._on_tk_exception
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<F11>", lambda _e: self.toggle_fullscreen())
        self.root.bind("<Control-Shift-Q>", lambda _e: self.prompt_force_exit())
        self.root.bind("<Control-Shift-q>", lambda _e: self.prompt_force_exit())
        self._title_tap_times: list[float] = []

        self.font_family = detect_chinese_font(self.root, report=self.report)
        self._configure_theme()

        self.pages: dict[str, ttk.Frame] = {}
        self.current_page = ""
        self._build_shell()
        self._build_home_page()
        self._build_ship_page()
        self._build_capture_page()
        self._build_computing_page()
        self._build_result_page()
        self._build_history_page()
        self._build_details_page()
        self._build_offline_page()

        self.show_page("home", self.app_title)
        self.root.bind("<Configure>", self._schedule_resize, add="+")
        self.root.after_idle(self.lock_fullscreen)
        self._start_heartbeat_thread()
        self.root.after(80, self._poll_ui_queue)
        self.root.after(200, self._tick_capture_timer)

    def _on_tk_exception(self, exc_type, exc_value, exc_tb) -> None:
        self.report.exception("Tkinter 主循环回调异常", (exc_type, exc_value, exc_tb))

    def _configure_theme(self) -> None:
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.report.log("SCREEN", f"屏幕分辨率: {sw}x{sh}")
        self.scale = max(0.58, min(1.5, sw / 1280, sh / 720))

        # 关键：全站使用 weight="normal"（绝不在 Linux Tk 请求 bold，彻底消除中文方块）
        self.base_sizes = {
            "home": 48,
            "title": 38,
            "big": 54,
            "body": 32,
            "button": 32,
            "small": 24,
            "text": 24,
        }
        self.fonts = {
            name: tkfont.Font(
                root=self.root,
                family=self.font_family,
                size=-max(16, round(px * self.scale)),
                weight="normal",
            )
            for name, px in self.base_sizes.items()
        }
        for default_name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont", "TkCaptionFont"):
            try:
                tkfont.nametofont(default_name, root=self.root).configure(
                    family=self.font_family, size=-max(16, round(24 * self.scale)), weight="normal"
                )
            except tk.TclError:
                pass

        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self.style.configure("TFrame", background="#f1f5f8")
        self.style.configure("Card.TFrame", background="#ffffff")
        self.style.configure("TLabel", background="#f1f5f8", foreground="#183042", font=self.fonts["body"])
        self.style.configure("Card.TLabel", background="#ffffff", foreground="#183042", font=self.fonts["body"])
        self.style.configure("Small.TLabel", background="#f1f5f8", foreground="#405c70", font=self.fonts["small"])
        self.style.configure("Title.TLabel", background="#f1f5f8", foreground="#183042", font=self.fonts["title"])
        self.style.configure("TEntry", padding=8)
        self._apply_scale()

    def _apply_scale(self) -> None:
        for name, px in self.base_sizes.items():
            self.fonts[name].configure(size=-max(15, round(px * self.scale)))
        self.style.configure("TEntry", padding=max(4, round(8 * self.scale)))

        for name, vpad, fkey in (
            ("Home.TButton", 22, "home"),
            ("Touch.TButton", 22, "button"),
            ("Primary.TButton", 24, "button"),
            ("Success.TButton", 24, "button"),
            ("Warn.TButton", 24, "button"),
            ("Danger.TButton", 14, "small"),
            ("Nav.TButton", 14, "small"),
            ("List.TButton", 14, "small"),
            ("Selected.TButton", 14, "small"),
        ):
            self.style.configure(
                name,
                font=self.fonts[fkey],
                padding=(round(16 * self.scale), round(vpad * self.scale)),
                foreground="#183042",
                background="#e0e9ef",
                borderwidth=1,
                anchor="center",
            )
            self.style.map(
                name,
                background=[("disabled", "#e6ebef"), ("pressed", "#bdd7e5"), ("active", "#cddfea")],
                foreground=[("disabled", "#8295a3")],
            )

        for name, bg, active, pressed in (
            ("Primary.TButton", "#176b8a", "#205e7b", "#104c64"),
            ("Selected.TButton", "#176b8a", "#205e7b", "#104c64"),
            ("Success.TButton", "#1e7e4f", "#186941", "#135434"),
            ("Warn.TButton", "#c85a17", "#ad4c12", "#8e3e0e"),
            ("Danger.TButton", "#b83232", "#9e2929", "#822020"),
        ):
            self.style.configure(name, foreground="#ffffff", background=bg)
            self.style.map(
                name,
                background=[("disabled", "#9cb0bc"), ("pressed", pressed), ("active", active)],
                foreground=[("disabled", "#eef4f7"), ("!disabled", "#ffffff")],
            )
        self.style.configure("List.TButton", anchor="w")
        self.style.configure("Selected.TButton", anchor="w")

    def lock_fullscreen(self) -> None:
        """像 GeoScan 原生工作台一样锁定全屏（铺满屏幕，不露桌面与任务栏）。"""
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"{sw}x{sh}+0+0")
        try:
            self.root.attributes("-fullscreen", True)
        except tk.TclError:
            try:
                if platform.system() == "Windows":
                    self.root.state("zoomed")
                else:
                    self.root.attributes("-zoomed", True)
            except tk.TclError:
                pass
        try:
            self.root.lift()
            self.root.focus_force()
        except tk.TclError:
            pass

    def unlock_fullscreen_keep_maximized(self) -> None:
        """扫描开启 RViz 时解除全屏置顶锁，但绝不最小化（避免退回桌面）。"""
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        try:
            self.root.attributes("-fullscreen", False)
            self.root.attributes("-topmost", False)
        except tk.TclError:
            pass
        self.root.geometry(f"{sw}x{sh}+0+0")
        try:
            if platform.system() == "Windows":
                self.root.state("zoomed")
            else:
                self.root.attributes("-zoomed", True)
        except tk.TclError:
            pass

    def toggle_fullscreen(self) -> None:
        try:
            cur = bool(self.root.tk.getboolean(self.root.attributes("-fullscreen")))
            self.root.attributes("-fullscreen", not cur)
        except tk.TclError:
            pass

    def _on_title_tap(self, _event=None) -> None:
        """任意页面连续快速点 5 次左上角标题，可呼出强制退出（无键盘触屏保底）。"""
        now = time.monotonic()
        self._title_tap_times = [t for t in self._title_tap_times if now - t <= 2.5]
        self._title_tap_times.append(now)
        if len(self._title_tap_times) >= 5:
            self._title_tap_times.clear()
            self.prompt_force_exit()

    def _schedule_resize(self, event) -> None:
        if event.widget is not self.root:
            return
        if self._resize_id is not None:
            self.root.after_cancel(self._resize_id)
        self._resize_id = self.root.after(90, self._on_resize)

    def _on_resize(self) -> None:
        self._resize_id = None
        w = max(480, self.root.winfo_width())
        h = max(360, self.root.winfo_height())
        self.scale = max(0.55, min(1.5, w / 1280, h / 720))
        self._apply_scale()

    # ====================================================================
    # 顶栏与页面容器
    # ====================================================================
    def _build_shell(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        self.header = ttk.Frame(self.root, padding=(16, 10))
        self.header.grid(row=0, column=0, sticky="ew")
        self.header.columnconfigure(1, weight=1)

        self.title_var = tk.StringVar(value=self.app_title)
        title_lbl = ttk.Label(self.header, textvariable=self.title_var, style="Title.TLabel")
        title_lbl.grid(row=0, column=0, sticky="w")
        title_lbl.bind("<Button-1>", self._on_title_tap)

        # 右侧紧凑雷达状态胶囊
        status_wrap = ttk.Frame(self.header)
        status_wrap.grid(row=0, column=1, sticky="e", padx=(12, 12))
        self.dot_label = tk.Label(
            status_wrap, text="●", bg="#f1f5f8", fg="#b83232", font=self.fonts["small"]
        )
        self.dot_label.pack(side="left", padx=(0, 6))
        self.device_status_var = tk.StringVar(value="检测雷达中")
        ttk.Label(status_wrap, textvariable=self.device_status_var, style="Small.TLabel").pack(
            side="left"
        )

        self.reset_button = ttk.Button(
            self.header, text="复位雷达", style="Danger.TButton", command=self.reset_device
        )
        self.reset_button.grid(row=0, column=2, sticky="e", padx=(0, 8))

        self.home_button = ttk.Button(
            self.header, text="返回首页", style="Nav.TButton", command=self.back_to_home
        )
        self.home_button.grid(row=0, column=3, sticky="e")

        self.exit_button = ttk.Button(
            self.header, text="退出", style="Nav.TButton", command=self.close
        )
        self.exit_button.grid(row=0, column=3, sticky="e")

        self.content = ttk.Frame(self.root, padding=(16, 4, 16, 10))
        self.content.grid(row=1, column=0, sticky="nsew")
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)

        self.footer_var = tk.StringVar(value="")
        self.footer_label = WrapLabel(
            self.root, textvariable=self.footer_var, style="Small.TLabel", padding=(16, 4)
        )
        self.footer_label.grid(row=2, column=0, sticky="ew")

    def show_page(self, name: str, title: str = "") -> None:
        self.report.action(f"切换页面 -> {name}")
        for page in self.pages.values():
            page.grid_remove()
        self.pages[name].grid(row=0, column=0, sticky="nsew")
        self.current_page = name
        if title:
            self.title_var.set(title)
        if name == "home":
            self.home_button.grid_remove()
            self.exit_button.grid()
        else:
            self.exit_button.grid_remove()
            self.home_button.grid()
        self._update_footer()

    def _update_footer(self) -> None:
        before_cnt = len(self.store.successful("before"))
        after_cnt = len(self.store.successful("after"))
        vol_cnt = sum(r.get("status") == "success" for r in history_records(self.store))
        if self.current_page == "history":
            self.footer_var.set(
                f"历史统计：空舱 {before_cnt} 条，装砂 {after_cnt} 条，体积计算 {vol_cnt} 条"
            )
            self.footer_label.grid()
        elif self.current_page == "home":
            self.footer_var.set(
                f"记录：空舱 {before_cnt} 条 | 测方 {vol_cnt} 条 | 报告：logs/latest_run.log"
            )
            self.footer_label.grid()
        else:
            self.footer_label.grid_remove()

    # ====================================================================
    # 页面 1：首页（v4.2 风格 2×2 巨型触控按钮）
    # ====================================================================
    def _build_home_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["home"] = page
        for i in range(2):
            page.columnconfigure(i, weight=1, uniform="home")
            page.rowconfigure(i, weight=1, uniform="home")

        tiles = [
            ("空舱采集", "Home.TButton", lambda: self.open_ship_step("before")),
            ("装砂测方", "Home.TButton", lambda: self.open_ship_step("after")),
            ("历史结果", "Home.TButton", self.open_history),
            ("离线计算", "Home.TButton", self.open_offline),
        ]
        for idx, (label, style_name, cmd) in enumerate(tiles):
            btn = ttk.Button(page, text=label, style=style_name, command=cmd)
            btn.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=10, pady=10)

    # ====================================================================
    # 页面 2：填船号步骤页（内置超大触控数字键盘，不触发系统虚拟键盘 + 已有船号快选）
    # ====================================================================
    def _build_ship_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["ship"] = page
        page.columnconfigure(0, weight=6)
        page.columnconfigure(1, weight=4)
        page.rowconfigure(0, weight=1)

        # 左侧：船号大显示框（使用不可编辑 Label，绝不触发 Ubuntu 系统键盘）+ 内置大数字键盘
        left = ttk.Frame(page, padding=(0, 0, 12, 0))
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)

        self.ship_var = tk.StringVar()
        self.ship_display_var = tk.StringVar(value="请点击下方数字输入船号")
        self.ship_display = tk.Label(
            left,
            textvariable=self.ship_display_var,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["title"],
            anchor="w",
            padx=16,
            pady=12,
            relief="solid",
            bd=1,
            takefocus=0,
        )
        self.ship_display.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.ship_hint_var = tk.StringVar(value="点击数字键输入船号，或在右侧点选已有船号")
        WrapLabel(left, textvariable=self.ship_hint_var, style="Small.TLabel").grid(
            row=1, column=0, sticky="ew", pady=(0, 8)
        )

        # 内置 3×4 超大触控数字键盘
        pad = ttk.Frame(left)
        pad.grid(row=2, column=0, sticky="nsew")
        for c in range(3):
            pad.columnconfigure(c, weight=1, uniform="numpad_col")
        for r in range(4):
            pad.rowconfigure(r, weight=1, uniform="numpad_row")

        keys = [
            ("1", lambda: self._numpad_append("1"), "Touch.TButton"),
            ("2", lambda: self._numpad_append("2"), "Touch.TButton"),
            ("3", lambda: self._numpad_append("3"), "Touch.TButton"),
            ("4", lambda: self._numpad_append("4"), "Touch.TButton"),
            ("5", lambda: self._numpad_append("5"), "Touch.TButton"),
            ("6", lambda: self._numpad_append("6"), "Touch.TButton"),
            ("7", lambda: self._numpad_append("7"), "Touch.TButton"),
            ("8", lambda: self._numpad_append("8"), "Touch.TButton"),
            ("9", lambda: self._numpad_append("9"), "Touch.TButton"),
            ("清空", self._numpad_clear, "Nav.TButton"),
            ("0", lambda: self._numpad_append("0"), "Touch.TButton"),
            ("退格", self._numpad_backspace, "Warn.TButton"),
        ]
        for idx, (label, action, style_name) in enumerate(keys):
            ttk.Button(
                pad, text=label, style=style_name, command=action, takefocus=False
            ).grid(row=idx // 3, column=idx % 3, sticky="nsew", padx=4, pady=4)

        # 右侧：已有空舱记录自动预选 + 装砂后配准(未预选灰显) + 进入空舱配准
        right = ttk.Frame(page, padding=(12, 0, 0, 0))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        ttk.Label(right, text="已配准空舱记录（输入船号自动预选）", style="Small.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.ship_list = PagedList(
            right,
            self,
            describe=self._describe_before_ship_record,
            choose=self._pick_before_ship_record,
        )
        self.ship_list.grid(row=1, column=0, sticky="nsew", pady=(0, 10))

        self.btn_enter_after = ttk.Button(
            right,
            text="装砂后配准（采集测方）",
            style="Success.TButton",
            command=lambda: self.confirm_ship_and_enter_capture("after"),
            state="disabled",
            takefocus=False,
        )
        self.btn_enter_after.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        self.btn_enter_before = ttk.Button(
            right,
            text="进入空舱配准（采集空舱）",
            style="Primary.TButton",
            command=lambda: self.confirm_ship_and_enter_capture("before"),
            state="disabled",
            takefocus=False,
        )
        self.btn_enter_before.grid(row=3, column=0, sticky="ew")

        # 保留实体键盘调试支持（不依赖 Entry，仍可外接键盘敲数字）
        self.root.bind("<Key>", self._on_ship_page_key, add="+")

    def _before_ship_records(self) -> list[dict[str, Any]]:
        """每条船取最新一条成功的空舱配准记录，按船号自然顺序排列。"""
        latest: dict[str, dict[str, Any]] = {}
        for rec in self.store.successful("before"):
            ship = str(rec.get("ship_id", "")).strip()
            if not ship:
                continue
            prev = latest.get(ship)
            if prev is None or str(rec.get("completed_at", "")) > str(prev.get("completed_at", "")):
                latest[ship] = rec
        return [latest[ship] for ship in sorted(latest, key=natural_ship_key)]

    @staticmethod
    def _describe_before_ship_record(record: dict[str, Any]) -> str:
        ship = str(record.get("ship_id", ""))
        ts = str(record.get("collection_time") or record.get("completed_at") or "")
        short_ts = ts[5:16] if len(ts) >= 16 else ts
        return f"船号 {ship}  |  已配空舱 ({short_ts})"

    def _set_ship_value(self, value: str) -> None:
        cleaned = value.strip()[:20]
        self.ship_var.set(cleaned)
        if cleaned:
            self.ship_display_var.set(f"船号：{cleaned}")
            self.ship_display.configure(fg="#183042")
        else:
            self.ship_display_var.set("请点击数字输入船号")
            self.ship_display.configure(fg="#7a8f9e")
        self._sync_ship_preselection()

    def _sync_ship_preselection(self) -> None:
        """用户输入船号时实时匹配已有空舱记录：已配准过则自动预选并点亮【装砂后配准】。"""
        ship = self.ship_var.get().strip()
        records = self._before_ship_records()
        matched = next((r for r in records if str(r.get("ship_id", "")).strip() == ship), None) if ship else None
        self.ship_list.set_items(records, selected=matched, reveal_selected=matched is not None)

        has_ship = bool(ship)
        self.btn_enter_before.configure(
            state="normal" if has_ship else "disabled",
            text="重新采集空舱配准" if matched is not None else "进入空舱配准（采集空舱）",
        )
        self.btn_enter_after.configure(state="normal" if matched is not None else "disabled")

        if not has_ship:
            self.ship_hint_var.set("点击数字键输入船号，或直接点选右侧已有空舱记录")
        elif matched is not None:
            ts = str(matched.get("collection_time") or matched.get("completed_at") or "")
            self.ship_hint_var.set(f"已自动预选船号 {ship} 的空舱记录（{ts}），可直接点【装砂后配准】或【重新采集空舱配准】")
        else:
            self.ship_hint_var.set(f"船号 {ship} 尚未建立空舱记录，请点击右下角【进入空舱配准】")

    def _numpad_append(self, digit: str) -> None:
        cur = self.ship_var.get()
        if len(cur) < 16:
            self._set_ship_value(cur + digit)

    def _numpad_backspace(self) -> None:
        cur = self.ship_var.get()
        self._set_ship_value(cur[:-1])

    def _numpad_clear(self) -> None:
        self._set_ship_value("")

    def _on_ship_page_key(self, event) -> None:
        if self.current_page != "ship":
            return
        if event.char and event.char.isdigit():
            self._numpad_append(event.char)
        elif event.keysym == "BackSpace":
            self._numpad_backspace()
        elif event.keysym in ("Return", "KP_Enter"):
            ship = self.ship_var.get().strip()
            if not ship:
                return
            has_before = self.store.latest_successful(ship, "before") is not None
            self.confirm_ship_and_enter_capture("after" if has_before else "before")

    def open_ship_step(self, stage: str) -> None:
        self.cap_stage = stage
        self._set_ship_value(self.ship_var.get())
        title = "空舱配准 · 输入船号" if stage == "before" else "装砂后配准 · 输入船号"
        self.show_page("ship", title)

    def _pick_before_ship_record(self, record: dict[str, Any]) -> None:
        ship_id = str(record.get("ship_id", "")).strip()
        self._set_ship_value(ship_id)

    def _refresh_ship_hint(self) -> None:
        self._sync_ship_preselection()

    def confirm_ship_and_enter_capture(self, stage: str | None = None) -> None:
        target_stage = stage or self.cap_stage
        self.cap_stage = target_stage
        ship = self.ship_var.get().strip()
        if not ship:
            self.notify("请输入船号", "请填写或选择船号后再操作。")
            return
        if target_stage == "after" and self.store.latest_successful(ship, "before") is None:
            self.notify("缺少空舱基准", f"船号 {ship} 还没有空舱配准记录，请先点击【进入空舱配准】。")
            return
        if not self._last_snapshot.online:
            self.notify("雷达未连接", f"未检测到本机 GeoScan 任务中心 ({self.bridge.base_url})。\n如需离线测试请返回首页使用【离线计算】。")
            return
        if not self._last_snapshot.is_idle:
            self.notify("雷达正忙", f"当前雷达状态为 {self._last_snapshot.statuses}，请先点击右上角【复位雷达】。")
            return

        self.cap_ship_id = ship
        rec_id = make_record_id(ship, target_stage)
        self.cap_task_dir = TASKS_ROOT / safe_name(ship) / "running" / rec_id
        self.cap_raw_dir = self.cap_task_dir / "raw_stations"
        self.cap_raw_dir.mkdir(parents=True, exist_ok=True)
        self.cap_stations = []
        self.cap_scanning = False
        self.cap_busy = False
        self.cap_active_project = ""
        self.cap_stage_synced = False

        label = "空舱采集" if target_stage == "before" else "装砂后采集"
        self.cap_state_var.set("第 1 站：站稳后点击【开始本站】（自动打开实时 3D 预览）")
        self._refresh_capture_ui()
        self.show_page("capture", f"{label} · 船号 {ship}")

    # ====================================================================
    # 页面 3：分站扫描页（+ GeoScan 原生 3D RViz 实时预览）
    # ====================================================================
    def _build_capture_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["capture"] = page
        page.columnconfigure(0, weight=5)
        page.columnconfigure(1, weight=5)
        page.rowconfigure(0, weight=1)

        left = ttk.Frame(page, padding=(0, 4, 10, 0))
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)

        self.cap_state_var = tk.StringVar(value="待机中")
        self.cap_state_label = tk.Label(
            left,
            textvariable=self.cap_state_var,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["small"],
            wraplength=360,
            justify="left",
            padx=14,
            pady=14,
            relief="flat",
        )
        self.cap_state_label.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        self.btn_start_station = ttk.Button(
            left, text="开始第 1 站", style="Success.TButton", command=self.start_station
        )
        self.btn_start_station.grid(row=1, column=0, sticky="ew", pady=8)

        self.btn_end_station = ttk.Button(
            left, text="结束本站", style="Warn.TButton", command=self.end_station, state="disabled"
        )
        self.btn_end_station.grid(row=2, column=0, sticky="ew", pady=8)

        self.btn_finish_capture = ttk.Button(
            left,
            text="全部完成，开始计算",
            style="Primary.TButton",
            command=self.finish_capture_and_compute,
            state="disabled",
        )
        self.btn_finish_capture.grid(row=3, column=0, sticky="ew", pady=(14, 0))

        right = ttk.Frame(page, padding=(10, 4, 0, 0))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        ttk.Label(right, text="已采集站点", style="Small.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.station_list = PagedList(
            right,
            self,
            describe=lambda s: f"第 {s['index']} 站  {s['time']}  ({s['size_mb']:.1f} MB)",
            choose=lambda _s: None,
        )
        self.station_list.grid(row=1, column=0, sticky="nsew")

        self.btn_delete_last = ttk.Button(
            right,
            text="删除上一站",
            style="Nav.TButton",
            command=self.delete_last_station,
            state="disabled",
        )
        self.btn_delete_last.grid(row=2, column=0, sticky="ew", pady=(8, 0))

    def _refresh_capture_ui(self) -> None:
        self.station_list.set_items(self.cap_stations)
        can_op = not self.cap_scanning and not self.cap_busy
        next_idx = len(self.cap_stations) + 1
        self.btn_start_station.configure(
            text=f"开始第 {next_idx} 站", state="normal" if can_op else "disabled"
        )
        if not self.cap_scanning:
            self.btn_end_station.configure(state="disabled")
        self.btn_finish_capture.configure(
            state="normal" if (can_op and len(self.cap_stations) >= 1) else "disabled"
        )
        self.btn_delete_last.configure(
            state="normal" if (can_op and len(self.cap_stations) >= 1) else "disabled"
        )

    def _open_scan_hud(self) -> None:
        self._close_scan_hud(restore_fullscreen=False)
        if not self.bridge.open_rviz:
            return
        self._rviz_tiled = False
        # 关键：只解除 fullscreen 让 RViz 浮到上层，绝不 iconify 最小化，避免结束后退回桌面！
        self.unlock_fullscreen_keep_maximized()
        self._hud = ScanHudOverlay(
            self.root,
            self.font_family,
            on_end=self.end_station,
            on_cancel=self.cancel_active_station,
        )
        self.root.after(
            1200,
            lambda: tile_rviz_above_hud(
                self.root.winfo_screenwidth(),
                self.root.winfo_screenheight(),
                ScanHudOverlay.HUD_HEIGHT,
                self.report,
            ),
        )

    def _close_scan_hud(self, restore_fullscreen: bool = True) -> None:
        if self._hud is not None:
            self._hud.close()
            self._hud = None
        if restore_fullscreen:
            try:
                self.root.deiconify()
                self.lock_fullscreen()
                self.root.update_idletasks()
            except tk.TclError:
                pass
            threading.Thread(
                target=focus_main_window_wm,
                args=(self.app_title, self.report),
                daemon=True,
            ).start()
            # 二次补拉，确保 RViz 退出后主界面立刻重新锁定全屏在前台
            self.root.after(350, self.lock_fullscreen)

    def _tick_capture_timer(self) -> None:
        if not self._running:
            return
        if self.cap_scanning:
            elapsed = time.monotonic() - self.cap_scan_started
            min_s = self.bridge.min_scan_seconds
            can_end = elapsed >= min_s
            if not can_end:
                remain = max(1, int(min_s - elapsed + 0.99))
                msg = f"第 {self.cap_active_index} 站扫描中：{elapsed:.1f} 秒（还需 {remain} 秒）"
                self.cap_state_var.set(msg)
                self.btn_end_station.configure(state="disabled")
                if self._hud is not None:
                    self._hud.update_state(msg, False, "#183042")
            else:
                msg = f"第 {self.cap_active_index} 站扫描中：{elapsed:.1f} 秒（可点击结束本站）"
                self.cap_state_var.set(msg)
                self.btn_end_station.configure(state="normal")
                if self._hud is not None:
                    self._hud.update_state(msg, True, "#183042")
            # 若开启 RViz 后首次排布尚未完成，再轻触发一次对齐
            if self._hud is not None and not self._rviz_tiled and elapsed > 2.0:
                self._rviz_tiled = True
                threading.Thread(
                    target=tile_rviz_above_hud,
                    args=(
                        self.root.winfo_screenwidth(),
                        self.root.winfo_screenheight(),
                        ScanHudOverlay.HUD_HEIGHT,
                        self.report,
                    ),
                    daemon=True,
                ).start()
        if self.root.winfo_exists():
            self.root.after(200, self._tick_capture_timer)

    def start_station(self) -> None:
        if self.cap_scanning or self.cap_busy:
            return
        self.cap_busy = True
        self.cap_active_index = len(self.cap_stations) + 1
        proj = self.bridge.make_station_project_name(
            self.cap_ship_id, self.cap_stage, self.cap_active_index
        )
        self.report.action(
            f"开始第 {self.cap_active_index} 站 (open_rviz={self.bridge.open_rviz}): {proj}"
        )
        self.cap_state_var.set(f"第 {self.cap_active_index} 站：正在启动雷达与 3D 实时预览…")
        self._refresh_capture_ui()

        def worker() -> None:
            try:
                path = self.bridge.start_station(proj)
                self._post("station_started", project_path=path, error="")
            except Exception as exc:
                self.report.exception("start_station 异常", exc)
                self._post("station_started", project_path="", error=str(exc))

        threading.Thread(target=worker, name="start_station", daemon=True).start()

    def _on_station_started(self, project_path: str, error: str) -> None:
        self.cap_busy = False
        if error:
            self.cap_state_var.set("启动失败，请重试或点击右上角【复位雷达】")
            self._refresh_capture_ui()
            self.notify("启动失败", error)
            return
        self.cap_active_project = project_path
        self.cap_scanning = True
        self.cap_scan_started = time.monotonic()
        self.report.log("STATION", f"第 {self.cap_active_index} 站进入扫描态")
        self._refresh_capture_ui()
        self._open_scan_hud()

    def end_station(self) -> None:
        if not self.cap_scanning or self.cap_busy or self.cap_raw_dir is None:
            return
        self.cap_scanning = False
        self.cap_busy = True
        self.btn_end_station.configure(state="disabled")
        if self._hud is not None:
            self._hud.update_state(f"第 {self.cap_active_index} 站正在保存点云，请稍候…", False)
        self.cap_state_var.set(f"第 {self.cap_active_index} 站：正在保存点云，请稍候…")
        from backend_core import make_station_pcd_filename, parse_pcd_filename_time

        dest_pcd = self.cap_raw_dir / make_station_pcd_filename(
            self.cap_active_index, when=datetime.now().replace(microsecond=0)
        )
        proj_path = self.cap_active_project
        self.report.action(f"结束第 {self.cap_active_index} 站 -> {dest_pcd}")

        def worker() -> None:
            try:
                saved = self.bridge.end_station(dest_pcd, project_path=proj_path)
                parsed_dt = parse_pcd_filename_time(saved)
                if parsed_dt is not None:
                    ts = parsed_dt.timestamp()
                    try:
                        os.utime(str(saved), (ts, ts))
                    except OSError:
                        pass
                self._post("station_saved", pcd_path=saved, error="")
            except Exception as exc:
                self.report.exception("end_station 异常", exc)
                self._post("station_saved", pcd_path=None, error=str(exc))

        threading.Thread(target=worker, name="end_station", daemon=True).start()

    def _on_station_saved(self, pcd_path: Path | None, error: str) -> None:
        self.cap_busy = False
        self._close_scan_hud()
        if error or pcd_path is None:
            self.cap_state_var.set("保存失败，请重试或点击复位")
            self._refresh_capture_ui()
            self.notify("保存失败", error or "未生成单站点云")
            return
        size_mb = pcd_path.stat().st_size / (1024 * 1024)
        self.cap_stations.append(
            {
                "index": self.cap_active_index,
                "path": pcd_path,
                "time": datetime.now().strftime("%H:%M:%S"),
                "size_mb": size_mb,
            }
        )
        try:
            from backend_core import sync_stage_pcd_dir

            sync_stage_pcd_dir(
                self.cap_ship_id,
                self.cap_stage,
                [Path(s["path"]) for s in self.cap_stations],
            )
            self.cap_stage_synced = True
        except Exception as exc:
            self.report.exception("同步阶段点云目录失败", exc)
        self.cap_state_var.set(f"第 {self.cap_active_index} 站已保存 ({size_mb:.1f} MB)，可前往下一站")
        self._refresh_capture_ui()

    def cancel_active_station(self) -> None:
        self.report.action("用户在悬浮栏取消当前站")
        self.cap_scanning = False
        self.cap_busy = True
        self._close_scan_hud()
        self.cap_state_var.set("正在中止本站并恢复雷达空闲…")
        self._refresh_capture_ui()

        def worker() -> None:
            msg = self.bridge.abort_and_clean()
            self._post("station_canceled", message=msg)

        threading.Thread(target=worker, name="cancel_station", daemon=True).start()

    def delete_last_station(self) -> None:
        if not self.cap_stations or self.cap_scanning or self.cap_busy:
            return
        removed = self.cap_stations.pop()
        try:
            Path(removed["path"]).unlink(missing_ok=True)
        except OSError:
            pass
        if getattr(self, "cap_stage_synced", False):
            try:
                from backend_core import sync_stage_pcd_dir

                sync_stage_pcd_dir(
                    self.cap_ship_id,
                    self.cap_stage,
                    [Path(s["path"]) for s in self.cap_stations],
                    allow_empty=True,
                )
            except Exception as exc:
                self.report.exception("删除站点后同步阶段点云目录失败", exc)
        self.report.action(f"删除第 {removed['index']} 站")
        self.cap_state_var.set(f"已删除第 {removed['index']} 站")
        self._refresh_capture_ui()

    def _ask_hole_scan(self) -> bool | None:
        """大字号触屏询问弹窗：空舱配准完成后是否执行洞口扫描。"""
        choice: list[bool | None] = [None]
        dlg = tk.Toplevel(self.root)
        dlg.title("是否进行洞口扫描")
        dlg.configure(background="#f1f5f8")
        dlg.transient(self.root)
        try:
            dlg.attributes("-topmost", True)
        except tk.TclError:
            pass
        w = max(560, int(self.root.winfo_width() * 0.72))
        h = max(300, int(self.root.winfo_height() * 0.48))
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        dlg.geometry(f"{w}x{h}+{x}+{y}")
        dlg.columnconfigure(0, weight=1)
        dlg.rowconfigure(1, weight=1)

        ttk.Label(dlg, text="是否进行洞口扫描", style="Title.TLabel", padding=(20, 16)).grid(
            row=0, column=0, sticky="ew"
        )
        tk.Label(
            dlg,
            text="空舱配准完成后，是否识别隔板洞口并计算洞口体积？\n选择【跳过扫描】将按 0 个洞口（洞口体积 0 m³）继续。",
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["small"],
            justify="left",
            anchor="w",
            padx=18,
            pady=16,
            wraplength=max(360, w - 72),
        ).grid(row=1, column=0, sticky="nsew", padx=20)

        btn_row = ttk.Frame(dlg, padding=(20, 16))
        btn_row.grid(row=2, column=0, sticky="ew")
        for col in range(3):
            btn_row.columnconfigure(col, weight=1)

        def pick(val: bool | None) -> None:
            choice[0] = val
            dlg.destroy()

        ttk.Button(
            btn_row, text="进行洞口扫描", style="Primary.TButton", command=lambda: pick(True), takefocus=False
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(
            btn_row, text="跳过扫描（洞口为0）", style="Warn.TButton", command=lambda: pick(False), takefocus=False
        ).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(
            btn_row, text="取消", style="Nav.TButton", command=lambda: pick(None), takefocus=False
        ).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        dlg.protocol("WM_DELETE_WINDOW", lambda: pick(None))
        dlg.grab_set()
        self.root.wait_window(dlg)
        if choice[0] is None:
            self.report.action("空舱洞口扫描弹窗：取消返回")
            return None
        self.report.action(f"空舱洞口扫描选择：{'执行' if choice[0] else '跳过（0个洞口）'}")
        return choice[0]

    def finish_capture_and_compute(self) -> None:
        if not self.cap_stations or self.cap_raw_dir is None or self.cap_task_dir is None:
            return
        hole_scan_enabled = None
        if self.cap_stage == "before":
            hole_scan_enabled = self._ask_hole_scan()
            if hole_scan_enabled is None:
                return
            self.cap_hole_scan_enabled = hole_scan_enabled
        self.report.action(
            f"全部采完，启动 v4.2 计算: ship={self.cap_ship_id}, stage={self.cap_stage}, count={len(self.cap_stations)}"
        )
        self._run_compute_pipeline(
            ship_id=self.cap_ship_id,
            stage=self.cap_stage,
            pcd_dir=str(self.cap_raw_dir),
            existing_task_dir=self.cap_task_dir,
            hole_scan_enabled=hole_scan_enabled,
        )

    # ====================================================================
    # 页面 4：计算进度页 & 页面 5：超大字 TIN 体积结果页
    # ====================================================================
    def _build_computing_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["computing"] = page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)

        self.comp_title_var = tk.StringVar(value="正在计算，请稍候…")
        ttk.Label(page, textvariable=self.comp_title_var, style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(12, 12)
        )
        self.comp_step_var = tk.StringVar(value="准备中…")
        tk.Label(
            page,
            textvariable=self.comp_step_var,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["body"],
            wraplength=680,
            justify="left",
            padx=20,
            pady=24,
        ).grid(row=1, column=0, sticky="nsew", pady=12)
        ttk.Label(
            page,
            text=f"详细报告实时写入：{self.report.latest_path}",
            style="Small.TLabel",
        ).grid(row=2, column=0, sticky="w", pady=(8, 0))

    def _build_result_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["result"] = page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)

        self.res_big_var = tk.StringVar(value="")
        self.res_big_label = tk.Label(
            page,
            textvariable=self.res_big_var,
            bg="#dff3e8",
            fg="#14532d",
            font=self.fonts["big"],
            pady=28,
        )
        self.res_big_label.grid(row=0, column=0, sticky="ew", pady=(12, 16))

        self.res_detail_var = tk.StringVar(value="")
        tk.Label(
            page,
            textvariable=self.res_detail_var,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["small"],
            justify="left",
            anchor="nw",
            padx=20,
            pady=18,
        ).grid(row=1, column=0, sticky="nsew", pady=(0, 16))

        ttk.Button(
            page, text="返回首页", style="Primary.TButton", command=self.back_to_home
        ).grid(row=2, column=0, sticky="ew")

    # ====================================================================
    # 页面 6：历史结果页 & 页面 7：详情日志页（参考 v4.2 touch_ui）
    # ====================================================================
    def _build_history_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["history"] = page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)

        self.history_list = PagedList(
            page,
            self,
            describe=self._describe_history_item,
            choose=self._open_history_detail,
        )
        self.history_list.grid(row=0, column=0, sticky="nsew")

    @staticmethod
    def _describe_history_item(record: dict[str, Any]) -> str:
        ship = record.get("ship_id", "未知")
        when = measurement_time(record)
        if record.get("status") == "success" and record.get("volume_m3") is not None:
            vol_val = float(record["volume_m3"])
            if "tin_volume_m3" in record:
                tin_val = float(record.get("tin_volume_m3", vol_val))
                hole_val = float(record.get("hole_volume_m3", 0.0))
                vol_text = f"总体积 {vol_val:.2f} m³ (TIN {tin_val:.2f} + 洞口 {hole_val:.2f})"
            else:
                vol_text = f"TIN {vol_val:.2f} m³"
        else:
            vol_text = "计算失败"
        return f"船号 {ship}  |  {vol_text}  |  {when}"

    def open_history(self) -> None:
        self.history_list.set_items(history_records(self.store), reset=True)
        self.show_page("history", "历史结果")

    def _open_history_detail(self, record: dict[str, Any]) -> None:
        text = load_history_details(self.store, record)
        self._details_previous = "history"
        self.details_text.configure(state="normal")
        self.details_text.delete("1.0", "end")
        self.details_text.insert("1.0", display_log_text(text))
        self.details_text.configure(state="disabled")
        self.show_page("details", f"船号 {record.get('ship_id', '')} · 详情与日志")

    def _build_details_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["details"] = page
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)

        self.details_text = tk.Text(
            page,
            wrap="word",
            state="disabled",
            takefocus=0,
            font=self.fonts["text"],
            background="#ffffff",
            foreground="#183042",
            relief="flat",
            padx=14,
            pady=12,
        )
        self.details_text.grid(row=0, column=0, sticky="nsew")

        nav = ttk.Frame(page)
        nav.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        nav.columnconfigure(0, weight=1)
        nav.columnconfigure(1, weight=1)
        nav.columnconfigure(2, weight=1)
        ttk.Button(
            nav, text="上翻", style="Nav.TButton", command=lambda: self.details_text.yview_scroll(-1, "pages")
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(
            nav, text="下翻", style="Nav.TButton", command=lambda: self.details_text.yview_scroll(1, "pages")
        ).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(
            nav, text="返回列表", style="Primary.TButton", command=lambda: self.show_page(self._details_previous, "历史结果")
        ).grid(row=0, column=2, sticky="ew", padx=(4, 0))

    # ====================================================================
    # 页面 8：离线目录计算（无雷达调试/复算，船号同样使用内置大数字键盘）
    # ====================================================================
    def _build_offline_page(self) -> None:
        page = ttk.Frame(self.content)
        self.pages["offline"] = page
        page.columnconfigure(1, weight=1)

        self.off_ship_var = tk.StringVar()
        self.off_stage_var = tk.StringVar(value="before")
        self.off_dir_var = tk.StringVar()

        ttk.Label(page, text="船号：").grid(row=0, column=0, sticky="w", pady=10, padx=(0, 10))
        self.off_ship_display = tk.Label(
            page,
            textvariable=self.off_ship_var,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["body"],
            anchor="w",
            padx=12,
            pady=10,
            relief="solid",
            bd=1,
            takefocus=0,
        )
        self.off_ship_display.grid(row=0, column=1, sticky="ew", pady=10)
        self.off_ship_display.bind("<Button-1>", lambda _e: self._open_offline_numpad())
        ttk.Button(
            page, text="数字键盘", style="Nav.TButton", command=self._open_offline_numpad, takefocus=False
        ).grid(row=0, column=2, padx=(10, 0), pady=10)

        ttk.Label(page, text="类型：").grid(row=1, column=0, sticky="w", pady=10, padx=(0, 10))
        srow = ttk.Frame(page)
        srow.grid(row=1, column=1, columnspan=2, sticky="w", pady=10)
        tk.Radiobutton(
            srow, text="空舱配准", variable=self.off_stage_var, value="before", bg="#f1f5f8", fg="#183042", font=self.fonts["small"]
        ).pack(side="left", padx=(0, 20))
        tk.Radiobutton(
            srow, text="装砂并算 TIN 体积", variable=self.off_stage_var, value="after", bg="#f1f5f8", fg="#183042", font=self.fonts["small"]
        ).pack(side="left")

        ttk.Label(page, text="目录：").grid(row=2, column=0, sticky="w", pady=10, padx=(0, 10))
        tk.Label(
            page,
            textvariable=self.off_dir_var,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["small"],
            anchor="w",
            padx=12,
            pady=10,
            relief="solid",
            bd=1,
            takefocus=0,
        ).grid(row=2, column=1, sticky="ew", pady=10)
        ttk.Button(
            page, text="选择目录", style="Nav.TButton", command=self._choose_offline_dir, takefocus=False
        ).grid(row=2, column=2, padx=(10, 0), pady=10)

        ttk.Button(
            page, text="开始离线计算", style="Primary.TButton", command=self._start_offline_compute, takefocus=False
        ).grid(row=3, column=0, columnspan=3, sticky="ew", pady=(20, 0))

    def _open_offline_numpad(self) -> None:
        """离线页面船号弹出内置大数字键盘（绝不调用系统虚拟键盘）。"""
        dlg = tk.Toplevel(self.root)
        dlg.title("输入船号")
        dlg.configure(background="#f1f5f8")
        dlg.transient(self.root)
        try:
            dlg.attributes("-topmost", True)
        except tk.TclError:
            pass
        w = max(460, int(self.root.winfo_width() * 0.65))
        h = max(420, int(self.root.winfo_height() * 0.78))
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        dlg.geometry(f"{w}x{h}+{x}+{y}")
        dlg.columnconfigure(0, weight=1)
        dlg.rowconfigure(1, weight=1)

        buf = tk.StringVar(value=self.off_ship_var.get().strip())
        tk.Label(
            dlg,
            textvariable=buf,
            bg="#ffffff",
            fg="#183042",
            font=self.fonts["title"],
            anchor="center",
            pady=12,
            relief="solid",
            bd=1,
        ).grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 8))

        pad = ttk.Frame(dlg, padding=(14, 0))
        pad.grid(row=1, column=0, sticky="nsew")
        for c in range(3):
            pad.columnconfigure(c, weight=1, uniform="off_c")
        for r in range(4):
            pad.rowconfigure(r, weight=1, uniform="off_r")

        def add(d: str) -> None:
            if len(buf.get()) < 16:
                buf.set(buf.get() + d)

        keys = [
            ("1", lambda: add("1"), "Touch.TButton"),
            ("2", lambda: add("2"), "Touch.TButton"),
            ("3", lambda: add("3"), "Touch.TButton"),
            ("4", lambda: add("4"), "Touch.TButton"),
            ("5", lambda: add("5"), "Touch.TButton"),
            ("6", lambda: add("6"), "Touch.TButton"),
            ("7", lambda: add("7"), "Touch.TButton"),
            ("8", lambda: add("8"), "Touch.TButton"),
            ("9", lambda: add("9"), "Touch.TButton"),
            ("清空", lambda: buf.set(""), "Nav.TButton"),
            ("0", lambda: add("0"), "Touch.TButton"),
            ("退格", lambda: buf.set(buf.get()[:-1]), "Warn.TButton"),
        ]
        for idx, (lbl, act, sty) in enumerate(keys):
            ttk.Button(pad, text=lbl, style=sty, command=act, takefocus=False).grid(
                row=idx // 3, column=idx % 3, sticky="nsew", padx=4, pady=4
            )

        def confirm() -> None:
            self.off_ship_var.set(buf.get().strip())
            dlg.destroy()

        ttk.Button(dlg, text="确定", style="Primary.TButton", command=confirm, takefocus=False).grid(
            row=2, column=0, sticky="ew", padx=14, pady=14
        )
        dlg.grab_set()

    def open_offline(self) -> None:
        if self.ship_var.get().strip():
            self.off_ship_var.set(self.ship_var.get().strip())
        self.show_page("offline", "离线计算")

    def _choose_offline_dir(self) -> None:
        selected = filedialog.askdirectory(parent=self.root, title="选择包含 PCD 的目录")
        if selected:
            self.off_dir_var.set(selected)

    def _start_offline_compute(self) -> None:
        ship = self.off_ship_var.get().strip()
        stage = self.off_stage_var.get()
        pcd_dir = self.off_dir_var.get().strip()
        if not ship or not pcd_dir:
            self.notify("信息不完整", "请填写船号并选择 PCD 目录。")
            return
        if stage == "after" and self.store.latest_successful(ship, "before") is None:
            self.notify("缺少空舱基准", f"船号 {ship} 还没有空舱记录。")
            return
        hole_scan_enabled: bool | None = None
        if stage == "before":
            hole_scan_enabled = self._ask_hole_scan()
            if hole_scan_enabled is None:
                return
        self.report.action(f"离线计算: ship={ship}, stage={stage}, dir={pcd_dir}")
        self._run_compute_pipeline(
            ship, stage, pcd_dir, existing_task_dir=None, hole_scan_enabled=hole_scan_enabled
        )

    # ====================================================================
    # 统一后台计算流水线（调用 v4.2 算法）
    # ====================================================================
    def _run_compute_pipeline(
        self,
        ship_id: str,
        stage: str,
        pcd_dir: str,
        existing_task_dir: Path | None,
        hole_scan_enabled: bool | None = None,
    ) -> None:
        self.comp_title_var.set("正在配准空舱点云…" if stage == "before" else "正在计算 TIN 体积…")
        self.comp_step_var.set("第 1 步：多站点云配准中，请稍候…")
        self.show_page("computing", "计算中")

        def on_log(text: str) -> None:
            self.report.raw_output("ALGO", text)
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith(("===", "[多点位配准]", "隔板洞口", "Estimated Volume")):
                    self._post("compute_progress", text=stripped[:110])

        def worker() -> None:
            try:
                rec = run_registration(
                    self.store,
                    ship_id,
                    stage,
                    pcd_dir,
                    "",
                    log=on_log,
                    existing_task_dir=existing_task_dir,
                    hole_scan_enabled=hole_scan_enabled,
                )
                vol = None
                if stage == "after":
                    self._post("compute_progress", text="第 2 步：前后配准、局部平面补洞与 TIN 体积计算中…")
                    vol = run_volume_calculation(self.store, rec, log=on_log)
                self._post("compute_done", ok=True, stage=stage, record=rec, volume=vol, error="")
            except Exception as exc:
                self.report.exception("后台计算异常", exc)
                self._post("compute_done", ok=False, stage=stage, record=None, volume=None, error=str(exc))

        threading.Thread(target=worker, name="compute_job", daemon=True).start()

    def _on_compute_done(self, data: dict[str, Any]) -> None:
        if not data.get("ok"):
            self.res_big_var.set("计算失败")
            self.res_big_label.configure(bg="#fde8e8", fg="#9b1c1c")
            self.res_detail_var.set(
                f"原因：{data.get('error', '')}\n\n详尽报告：{self.report.latest_path}"
            )
            self.show_page("result", "处理失败")
            return

        if data["stage"] == "before":
            rec = data["record"]
            hole = rec.get("hole_volume") or {}
            if hole.get("enabled") is False:
                hole_line = "\n隔板洞口：0 个（已跳过扫描，洞口体积 0.00 m³）"
            elif hole:
                hole_line = (
                    f"\n隔板洞口：{int(hole.get('kept_hole_count', 0))} 个"
                    f"（洞口体积 {float(hole.get('total_volume_m3', 0.0)):.2f} m³）"
                )
            else:
                hole_line = ""
            self.res_big_var.set("空舱建档完成")
            self.res_big_label.configure(bg="#dff3e8", fg="#14532d")
            self.res_detail_var.set(
                f"船号：{rec['ship_id']}\n采集时间：{rec['collection_time']}{hole_line}\n结果已存入本机 records/"
            )
            self.show_page("result", "空舱建档完成")
        else:
            vol = data["volume"]
            val = float(vol["volume_m3"])
            tin_val = float(vol.get("tin_volume_m3", val))
            hole_val = float(vol.get("hole_volume_m3", 0.0))
            self.report.log("RESULT", f"v4.2 体积计算完成: ship={vol['ship_id']} volume_m3={val:.4f}")
            self.res_big_var.set(f"总体积：{val:.2f} m³")
            self.res_big_label.configure(bg="#dff3e8", fg="#14532d")
            self.res_detail_var.set(
                f"船号：{vol['ship_id']}\n"
                f"TIN：{tin_val:.2f} m³  +  洞口：{hole_val:.2f} m³\n"
                f"采集时间：{vol['collection_time']}\n"
                f"记录已保存在本机 records/ 中"
            )
            self.show_page("result", "装砂测方完成")

    # ====================================================================
    # 事件队列、心跳监控、弹窗提示
    # ====================================================================
    def _post(self, event: str, **payload: Any) -> None:
        self._ui_queue.put((event, payload))

    def _poll_ui_queue(self) -> None:
        if not self._running:
            return
        try:
            while True:
                event, data = self._ui_queue.get_nowait()
                if event == "heartbeat":
                    self._apply_snapshot(data["snapshot"])
                elif event == "station_started":
                    self._on_station_started(data.get("project_path", ""), data.get("error", ""))
                elif event == "station_saved":
                    self._on_station_saved(data.get("pcd_path"), data.get("error", ""))
                elif event == "station_canceled":
                    self.cap_busy = False
                    self.cap_state_var.set(f"已取消本站（{data.get('message', '')}）")
                    self._refresh_capture_ui()
                elif event == "compute_progress":
                    self.comp_step_var.set(str(data.get("text", "")))
                elif event == "compute_done":
                    self._on_compute_done(data)
                elif event == "reset_done":
                    self.notify("复位完成", str(data.get("message", "")))
        except queue.Empty:
            pass
        if self._running and self.root.winfo_exists():
            self.root.after(80, self._poll_ui_queue)

    def _start_heartbeat_thread(self) -> None:
        def loop() -> None:
            while self._running:
                snap = self.bridge.heartbeat()
                self._last_snapshot = snap
                self._post("heartbeat", snapshot=snap)
                time.sleep(1.5)

        threading.Thread(target=loop, name="hb_poll", daemon=True).start()

    def _apply_snapshot(self, snap: DeviceSnapshot) -> None:
        if not snap.online:
            self.dot_label.configure(fg="#b83232")
            self.device_status_var.set("雷达离线")
            return
        disk = f" 余{snap.disk_free_gb:.0f}G" if snap.disk_free_gb is not None else ""
        if snap.needs_recovery:
            self.dot_label.configure(fg="#c85a17")
            self.device_status_var.set(f"需复位{disk}")
        elif snap.is_running:
            self.dot_label.configure(fg="#176b8a")
            self.device_status_var.set(f"扫描中 {snap.lidar_hz:.0f}Hz")
        elif snap.is_saving:
            self.dot_label.configure(fg="#b45309")
            self.device_status_var.set("保存点云中")
        else:
            self.dot_label.configure(fg="#1e7e4f")
            self.device_status_var.set(f"在线空闲{disk}")
            # 若扫描期间用户手动关闭了 RViz 窗口导致任务意外回退 idle，安全还原界面
            if self.cap_scanning and (time.monotonic() - self.cap_scan_started) > 3.0:
                self.report.log("WARN", "扫描期间 GeoScan 状态回退为 idle（可能手动关闭了 RViz）")
                self.cap_scanning = False
                self._close_scan_hud()
                self.cap_state_var.set("本站预览窗口已关闭，请重新点击【开始本站】")
                self._refresh_capture_ui()

    def reset_device(self) -> None:
        self.report.action("点击【复位雷达】")
        if not messagebox.askyesno("确认复位", "中止当前雷达任务并恢复空闲？", parent=self.root):
            return
        self.cap_scanning = False
        self.cap_busy = False
        self._close_scan_hud()

        def worker() -> None:
            msg = self.bridge.abort_and_clean()
            self._post("reset_done", message=msg)

        threading.Thread(target=worker, name="reset_dev", daemon=True).start()

    def back_to_home(self) -> None:
        if self.cap_scanning or self.cap_busy:
            if not messagebox.askyesno("确认返回", "正在采集中，返回将中止本次任务，确定吗？", parent=self.root):
                return
            self.cap_scanning = False
            self.cap_busy = False
            self._close_scan_hud()
            threading.Thread(target=self.bridge.abort_and_clean, daemon=True).start()
        self.show_page("home", self.app_title)

    def prompt_force_exit(self) -> None:
        """大按钮退出确认弹窗：支持正常退出或立即强制退出（回到 Ubuntu 桌面）。"""
        self.report.action("打开退出/强制退出确认弹窗")
        popup = tk.Toplevel(self.root)
        popup.title("退出系统")
        popup.configure(background="#f1f5f8")
        popup.transient(self.root)
        try:
            popup.attributes("-topmost", True)
        except tk.TclError:
            pass
        w = max(500, int(self.root.winfo_width() * 0.72))
        h = max(300, int(self.root.winfo_height() * 0.56))
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        popup.geometry(f"{w}x{h}+{x}+{y}")
        popup.columnconfigure(0, weight=1)
        popup.rowconfigure(1, weight=1)

        busy_now = COMPUTATION_LOCK.locked() or self.cap_scanning or self.cap_busy
        title_txt = "当前有任务正在运行" if busy_now else "确认退出系统"
        msg_txt = (
            "系统当前正在扫描或计算中。建议等待完成，如界面异常也可点击【强制退出】立即返回桌面。"
            if busy_now
            else "退出后将解除全屏锁定并返回 Ubuntu 桌面。"
        )
        ttk.Label(popup, text=title_txt, style="Title.TLabel", padding=16).grid(row=0, column=0, sticky="ew")
        WrapLabel(popup, text=msg_txt, style="Small.TLabel", padding=(16, 4)).grid(row=1, column=0, sticky="nsew")

        btn_row = ttk.Frame(popup, padding=16)
        btn_row.grid(row=2, column=0, sticky="ew")
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)
        ttk.Button(btn_row, text="取消", style="Touch.TButton", command=popup.destroy).grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        if busy_now:
            ttk.Button(
                btn_row, text="强制退出", style="Danger.TButton", command=self.force_exit_now
            ).grid(row=0, column=1, sticky="ew", padx=(8, 0))
        else:
            ttk.Button(
                btn_row, text="确认退出", style="Primary.TButton", command=self.force_exit_now
            ).grid(row=0, column=1, sticky="ew", padx=(8, 0))
        popup.grab_set()

    def force_exit_now(self) -> None:
        """强制退出：尽力通知雷达中止并立刻释放全屏退出进程。"""
        self.report.action("执行强制退出")
        self._running = False
        self.osk_guard.restore()
        try:
            self._close_scan_hud(restore_fullscreen=False)
        except Exception:
            pass
        if self.cap_scanning or self.cap_busy:
            try:
                threading.Thread(target=self.bridge.abort_and_clean, daemon=True).start()
                time.sleep(0.3)
            except Exception:
                pass
        try:
            self.root.attributes("-fullscreen", False)
            self.root.destroy()
        except Exception:
            pass
        self.report.close("用户退出/强制退出")
        os._exit(0)

    def notify(self, title: str, message: str) -> None:
        """参考 v4.2 touch_ui 的大按钮触屏提示弹窗（无小字确认框）。"""
        popup = tk.Toplevel(self.root)
        popup.title(title)
        popup.configure(background="#f1f5f8")
        popup.transient(self.root)
        try:
            popup.attributes("-topmost", True)
        except tk.TclError:
            pass
        w = max(460, int(self.root.winfo_width() * 0.78))
        h = max(280, int(self.root.winfo_height() * 0.72))
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        popup.geometry(f"{w}x{h}+{x}+{y}")
        popup.columnconfigure(0, weight=1)
        popup.rowconfigure(1, weight=1)
        ttk.Label(popup, text=title, style="Title.TLabel", padding=14).grid(row=0, column=0, sticky="ew")
        txt = tk.Text(
            popup,
            wrap="word",
            font=self.fonts["small"],
            background="#ffffff",
            foreground="#183042",
            relief="flat",
            padx=14,
            pady=12,
        )
        txt.insert("1.0", str(message))
        txt.configure(state="disabled")
        txt.grid(row=1, column=0, sticky="nsew", padx=14)
        ttk.Button(popup, text="关闭", style="Primary.TButton", command=popup.destroy).grid(
            row=2, column=0, sticky="ew", padx=14, pady=14
        )
        popup.grab_set()

    def close(self) -> None:
        self.prompt_force_exit()

    def run(self) -> None:
        self.root.mainloop()


def launch() -> None:
    report = RuntimeReport(PROJECT_ROOT)
    app: GeoScanAutoApp | None = None
    try:
        app = GeoScanAutoApp(report)
        app.run()
    except Exception as exc:
        report.exception("程序顶层未捕获异常", exc)
        raise
    finally:
        if app is not None:
            app.osk_guard.restore()
        report.close("程序退出")


if __name__ == "__main__":
    launch()

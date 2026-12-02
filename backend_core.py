"""任务索引与 v4.2 算法后端核心。

设计注意：
- RecordStore 与路径辅助仅依赖标准库 + PyYAML，供系统 Python (PyQt5 前端)
  和 conda Lidar Python (Open3D 算法子进程) 共同安全导入；
- Open3D 相关模块仅在调用 run_registration / run_volume_calculation 时延迟导入。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import yaml

from gui_records import natural_ship_key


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


def make_record_id(ship_id: str, stage: str) -> str:
    return f"{safe_name(ship_id)}_{stage}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


def read_geoscan_section() -> dict[str, Any]:
    """轻量读取 config.yaml 中的 geoscan 段（无需导入 Open3D）。"""
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.is_file():
        return {}
    with cfg_path.open("r", encoding="utf-8-sig") as fh:
        data = yaml.safe_load(fh) or {}
    return dict(data.get("geoscan") or {}) if isinstance(data, dict) else {}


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


_PCD_FILENAME_TIME_RE = re.compile(
    r"(?<!\d)(\d{4}-\d{2}-\d{2})[_T](\d{2}-\d{2}-\d{2})(?!\d)"
)


def parse_pcd_filename_time(path: Path) -> datetime | None:
    """从点云文件名（如 2026-12-02_19-30-15_PointCloud_s01.pcd）解析采集时间。"""
    match = _PCD_FILENAME_TIME_RE.search(path.stem)
    if match is None:
        return None
    try:
        return datetime.strptime(f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H-%M-%S")
    except ValueError:
        return None


def make_station_pcd_filename(
    station_index: int | None = None,
    when: datetime | None = None,
) -> str:
    """生成兼容 GeoScan 原生导出与 v4/v4.2 的点云文件名：YYYY-MM-DD_HH-MM-SS_PointCloud[_sXX].pcd。"""
    dt = (when or datetime.now()).replace(microsecond=0)
    stamp = dt.strftime("%Y-%m-%d_%H-%M-%S")
    if station_index is not None:
        return f"{stamp}_PointCloud_s{station_index:02d}.pcd"
    return f"{stamp}_PointCloud.pcd"


def infer_collection_time(files: list[Path]) -> str:
    """优先从文件名 YYYY-MM-DD_HH-MM-SS 提取最新采集时间；若无则回退至文件最后修改时间 st_mtime（与 v4.2 一致）。"""
    parsed_times = []
    for item in files:
        dt = parse_pcd_filename_time(item)
        if dt is not None:
            parsed_times.append((dt, item.name.lower()))
    if parsed_times:
        latest_dt, _ = max(parsed_times, key=lambda entry: (entry[0], entry[1]))
        return latest_dt.strftime("%Y-%m-%d %H:%M:%S")
    latest = max(files, key=lambda item: item.stat().st_mtime)
    return datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _normalized_stage_pcd_entry(src: Path, index_1based: int) -> tuple[str, float]:
    """为归档到 before/after 目录的 PCD 生成标准时间戳文件名与对齐的 mtime 秒级时间戳。"""
    parsed_dt = parse_pcd_filename_time(src)
    if parsed_dt is not None:
        return src.name, parsed_dt.timestamp()
    mtime = src.stat().st_mtime
    dt = datetime.fromtimestamp(mtime).replace(microsecond=0)
    name = make_station_pcd_filename(station_index=index_1based, when=dt)
    return name, dt.timestamp()


def sync_stage_pcd_dir(
    ship_id: str,
    stage: str,
    pcd_files: list[Path],
    allow_empty: bool = False,
) -> Path | None:
    """在船号目录 records/tasks/<ship_id>/<stage>/ 下仅保存当前阶段（before/after）所有原始 PCD。

    文件名统一规范为 YYYY-MM-DD_HH-MM-SS_PointCloud_sXX.pcd（若原文件已含 YYYY-MM-DD_HH-MM-SS 则保留原名），
    并同步文件的最后修改时间 st_mtime，确保 lidar_v-measure_v4.2（读取 st_mtime + 按文件名排序）与 v4（解析文件名时间）二次计算完全一致。
    """
    if stage not in {"before", "after"}:
        raise ValueError(f"不支持的阶段目录：{stage}")
    ship_clean = safe_name(str(ship_id))
    stage_dir = (TASKS_ROOT / ship_clean / stage).resolve()
    sources = [
        Path(p).resolve()
        for p in pcd_files
        if Path(p).is_file() and Path(p).suffix.lower() == ".pcd"
    ]
    if not sources:
        if allow_empty and stage_dir.is_dir():
            for item in list(stage_dir.iterdir()):
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(str(item), ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
        return stage_dir if stage_dir.is_dir() else None

    stage_dir.mkdir(parents=True, exist_ok=True)
    desired: dict[str, tuple[Path, float]] = {}
    for idx, src in enumerate(sources, start=1):
        target_name, target_ts = _normalized_stage_pcd_entry(src, idx)
        if target_name in desired and desired[target_name][0] != src:
            stem = Path(target_name).stem
            target_name = f"{stem}_{idx:02d}.pcd"
        desired[target_name] = (src, target_ts)

    for item in list(stage_dir.iterdir()):
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(str(item), ignore_errors=True)
        elif item.name not in desired:
            item.unlink(missing_ok=True)

    for name, (src, target_ts) in desired.items():
        dst = stage_dir / name
        if dst.is_file():
            if dst.resolve() == src:
                try:
                    if abs(dst.stat().st_mtime - target_ts) >= 1.0:
                        os.utime(str(dst), (target_ts, target_ts))
                except OSError:
                    pass
                continue
            try:
                src_stat = src.stat()
                dst_stat = dst.stat()
                if dst_stat.st_size == src_stat.st_size and abs(dst_stat.st_mtime - target_ts) < 1.0:
                    continue
            except OSError:
                pass
        tmp = stage_dir / f".{name}.sync_tmp"
        shutil.copy2(str(src), str(tmp))
        try:
            os.utime(str(tmp), (target_ts, target_ts))
        except OSError:
            pass
        tmp.replace(dst)

    return stage_dir


def _write_json_file(path: Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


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
        _write_json_file(destination / "measurement_report.json", record)
    _write_json_file(destination / "task_record.json", record)
    return destination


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
    """执行 v4.2 多视点配准与空舱隔板洞口识别（需在装有 Open3D 的 Python 环境中调用）。"""
    from config_loader import load_measurement_config
    from hole_volume import run_hole_volume
    from v_measure import register_and_merge_scans, write_json

    if stage not in {"before", "after"}:
        raise ValueError(f"不支持的配准阶段：{stage}")
    ship_id = ship_id.strip()
    if not ship_id:
        raise ValueError("船号不能为空")
    input_path, scan_paths = validate_pcd_directory(input_directory)
    stage_pcd_dir = sync_stage_pcd_dir(ship_id, stage, scan_paths)
    config = load_measurement_config(PROJECT_ROOT / "config.yaml")
    config.setdefault("visualization", {})["enabled"] = False

    if existing_task_dir is not None:
        task_dir = Path(existing_task_dir)
        record_id = task_dir.name
    else:
        record_id = make_record_id(ship_id, stage)
        task_dir = TASKS_ROOT / safe_name(ship_id) / "running" / record_id
    task_dir.mkdir(parents=True, exist_ok=True)
    task_dir = task_dir.resolve()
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
                def __init__(self) -> None:
                    self._emitting = False

                def write(self, value: str) -> int:
                    log_file.write(value)
                    log_file.flush()
                    if log and not self._emitting:
                        self._emitting = True
                        try:
                            log(value)
                        finally:
                            self._emitting = False
                    return len(value)

                def flush(self) -> None:
                    log_file.flush()

            stream = Tee()
            with redirect_stdout(stream), redirect_stderr(stream):
                print(f"=== 开始{'空舱' if stage == 'before' else '装砂后'}多点位配准（船号 {ship_id}）===")
                if stage_pcd_dir is not None:
                    print(f"已归档原始点云目录: {stage_pcd_dir}（共 {len(scan_paths)} 个 PCD）")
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
                    hole_cfg = dict(config.get("before_hole_volume", {}))
                    do_hole_scan = hole_cfg.get("enabled", True) if hole_scan_enabled is None else bool(hole_scan_enabled)
                    if do_hole_scan:
                        src_cfg = Path(str(hole_cfg.get("config_path", PROJECT_ROOT / "hole_volume_config.yaml")))
                        if not src_cfg.is_absolute():
                            src_cfg = PROJECT_ROOT / src_cfg
                        print("=== 装砂前隔板洞口识别与体积估计 ===")
                        summary = run_hole_volume(output_path, task_dir / "partition_hole_volume", src_cfg)
                        print(f"隔板洞口识别完成：保留 {summary['kept_hole_count']} 个")
                        record["hole_volume"] = summary
                    else:
                        skip_status = "skipped_by_user" if hole_scan_enabled is False else "disabled"
                        print("=== 装砂前跳过隔板洞口扫描（洞口数量与洞口体积记为 0）===")
                        record["hole_volume"] = {
                            "enabled": False,
                            "status": skip_status,
                            "hole_count": 0,
                            "kept_hole_count": 0,
                            "total_volume_m3": 0.0,
                        }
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
    """执行 v4.2 前后配准 + 裁剪 + 底面拟合 + 局部平面补洞 + 船底投影 TIN 体积计算。"""
    from auto_cut import crop_with_spec, derive_crop_spec, save_crop_spec
    from bottom_equation_fit import fit_bottom_plane_file
    from config_loader import load_measurement_config
    from registration_b_a import align_after_to_before
    from sand_pipeline import run_sand_pipeline
    from v_measure import read_point_cloud, save_matrix, write_json, write_point_cloud

    ship_id = str(after_record["ship_id"])
    before_record = store.latest_successful(ship_id, "before")
    if before_record is None:
        raise ValueError(f"船号 {ship_id} 没有空舱基准，请先完成空舱配准。")
    config = load_measurement_config(PROJECT_ROOT / "config.yaml")
    config.setdefault("visualization", {})["enabled"] = False
    before_path = Path(before_record["output_path"])
    after_path = Path(after_record["output_path"])
    if not before_path.exists() or not after_path.exists():
        raise FileNotFoundError("登记的配准结果文件不存在，请重新采集")

    run_id = f"volume_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    output_dir = TASKS_ROOT / safe_name(ship_id) / "running" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve()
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
            self._emitting = False

        def write(self, value: str) -> int:
            self.file_handle.write(value)
            self.file_handle.flush()
            if log and not self._emitting:
                self._emitting = True
                try:
                    log(value)
                finally:
                    self._emitting = False
            return len(value)

        def flush(self) -> None:
            self.file_handle.flush()

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
            stream = Tee(log_file)
            with redirect_stdout(stream), redirect_stderr(stream):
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
                print(
                    f"=== 体积汇总：TIN 体积 = {float(volume):.6f} m³，"
                    f"洞口体积 = {hole_volume_m3:.6f} m³，"
                    f"总体积 = {float(volume) + hole_volume_m3:.6f} m³ ==="
                )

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

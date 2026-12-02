"""触屏界面的记录排序和历史详情，只读取已有记录及日志。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


def summarize_merge_status(record: dict[str, Any] | None) -> tuple[int, int, list[str], bool]:
    """提取多站点云配准的合并统计：(已合并站数, 总站数, 未合并文件名列表, 是否仅部分合并)。"""
    if not isinstance(record, dict):
        return 0, 0, [], False

    rep = record.get("report")
    if not isinstance(rep, dict):
        rep_path_raw = record.get("report_path")
        if isinstance(rep_path_raw, (str, Path)) and str(rep_path_raw).strip():
            rp = Path(rep_path_raw).expanduser()
            if not rp.is_absolute():
                rp = PROJECT_ROOT / rp
            if rp.is_file():
                try:
                    loaded = json.loads(rp.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        rep = loaded
                except Exception:
                    rep = {}
        if not isinstance(rep, dict):
            rep = {}

    scans_list = rep.get("scans") if isinstance(rep.get("scans"), list) else []
    input_files = record.get("input_files") if isinstance(record.get("input_files"), list) else []
    total = len(scans_list) or len(input_files)

    raw_success = rep.get("success_count")
    if isinstance(raw_success, (int, float)):
        merged = int(raw_success)
    elif total > 0 and record.get("status") == "success" and not rep:
        merged = total
    else:
        merged = 0

    failed_raw = rep.get("failed_scans") if isinstance(rep.get("failed_scans"), list) else []
    failed_names = [Path(str(p)).name for p in failed_raw if str(p).strip()]
    is_partial = bool(
        (total > 0 and merged < total)
        or rep.get("registration_status") == "partial"
        or failed_names
    )
    return merged, total, failed_names, is_partial


def natural_ship_key(value: Any) -> tuple:
    """按数字片段比较船号，并为 001/1 等等值片段提供固定次序。"""

    text = str(value)
    parts = tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", text)
    )
    return parts, text.casefold(), text


def time_sort_key(value: Any) -> tuple[int, datetime]:
    """解析常见时间后比较；有效时间排在缺失或无效值之后。"""

    text = str(value or "").strip()
    normalized = re.sub(
        r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?=\s|T|$)",
        lambda match: f"{int(match[1]):04d}-{int(match[2]):02d}-{int(match[3]):02d}",
        text,
    )
    parsed = None
    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        for pattern in (
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S%z",
        ):
            try:
                parsed = datetime.strptime(normalized, pattern)
                break
            except ValueError:
                continue
    if parsed is None:
        return 0, datetime.min
    # 现有记录是不带时区的本地时间。带时区的记录先转换到运行机本地时间。
    if parsed.utcoffset() is not None:
        try:
            parsed = parsed.astimezone().replace(tzinfo=None)
        except (ValueError, OverflowError):
            return 0, datetime.min
    return 1, parsed


def volume_ship_records(store: Any) -> list[dict[str, Any]]:
    """每船选择最近采集的一次有效装砂配准，船号自然排序。"""

    latest: dict[str, dict[str, Any]] = {}
    for record in store.successful("after"):
        ship_id = str(record.get("ship_id", ""))
        if not ship_id.strip():
            continue
        previous = latest.get(ship_id)
        key = (time_sort_key(record.get("collection_time")), time_sort_key(record.get("completed_at")))
        if previous is None or key > (
            time_sort_key(previous.get("collection_time")),
            time_sort_key(previous.get("completed_at")),
        ):
            latest[ship_id] = record
    return [latest[ship_id] for ship_id in sorted(latest, key=natural_ship_key)]


def measurement_time(record: dict[str, Any]) -> str:
    """测量时间采用本次计算开始时间，兼容缺少该字段的历史记录。"""

    return str(
        record.get("started_at")
        or record.get("completed_at")
        or record.get("collection_time")
        or ""
    )


def history_records(store: Any) -> list[dict[str, Any]]:
    """体积计算记录按测量时间倒序，包括计算失败的记录。"""

    return sorted(
        (record for record in store.records if "run_id" in record or "volume_m3" in record),
        key=lambda record: (
            time_sort_key(measurement_time(record)),
            time_sort_key(record.get("completed_at")),
            str(record.get("run_id") or ""),
        ),
        reverse=True,
    )


def _record_logs(record: dict[str, Any], filename: str) -> list[Path]:
    outputs = record.get("outputs")
    raw_paths = [outputs.get("log") if isinstance(outputs, dict) else None, record.get("log_path")]
    if not any(raw_paths) and record.get("task_directory"):
        raw_paths.append(Path(str(record["task_directory"])) / filename)
    paths = []
    for raw in raw_paths:
        if not isinstance(raw, (str, Path)) or not str(raw).strip():
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        paths.append(path)
    return paths


def related_log_paths(store: Any, record: dict[str, Any]) -> list[tuple[str, Path]]:
    """列出当前任务和引用的配准日志；不扫描其他任务目录。"""

    own_title, own_filename = {
        "before": ("空舱配准日志", "registration.log"),
        "after": ("装砂配准日志", "registration.log"),
    }.get(record.get("stage"), ("体积计算日志", "volume.log"))
    candidates: list[tuple[str, Path]] = [
        (own_title, path) for path in _record_logs(record, own_filename)
    ]
    records_by_id = {
        str(item["record_id"]): item for item in store.records if item.get("record_id")
    }
    for key, title in (
        ("before_record_id", "空舱配准日志"),
        ("after_record_id", "装砂配准日志"),
    ):
        related = records_by_id.get(str(record.get(key) or ""))
        if related is not None:
            candidates.extend(
                (title, path) for path in _record_logs(related, "registration.log")
            )
    seen: set[Path] = set()
    result: list[tuple[str, Path]] = []
    for title, path in candidates:
        normalized = path.resolve()
        if normalized not in seen:
            seen.add(normalized)
            result.append((title, path))
    return result


def display_log_text(contents: str) -> str:
    # 日志中的绝对路径可能含空格和中文。保留该行从路径起的原文，避免显示出错误路径。
    parts = re.split(r"((?:[A-Za-z]:[\\/]|(?<!\w)/)[^\r\n]*)", contents)
    return "".join(part if index % 2 else part.replace("\u6c99", "砂") for index, part in enumerate(parts))


def load_history_details(store: Any, record: dict[str, Any]) -> str:
    """生成元信息和相关日志；缺失日志可阅读，历史文件保持原样。"""

    status = {
        "success": "完成",
        "failed": "失败",
        "running": "运行中",
        "stale": "已失效",
    }.get(str(record.get("status") or ""), str(record.get("status") or "未记录"))
    volume = record.get("volume_m3")
    try:
        volume_text = f"{float(volume):.6f} m³" if volume is not None else "未生成"
    except (TypeError, ValueError):
        volume_text = str(volume)
    stage_name = {"before": "空舱", "after": "装砂"}.get(record.get("stage"))
    records_by_id = {
        str(item["record_id"]): item for item in store.records if item.get("record_id")
    }
    if stage_name is not None:
        merged, total, failed_names, is_partial = summarize_merge_status(record)
        merge_line = (
            f"配准合并站数：已合并 {merged} / {total} 站"
            + (f"（部分合并，未拼上：{'、'.join(failed_names)}）" if is_partial and failed_names else ("（部分合并）" if is_partial else "（全部合并）"))
            if total > 0
            else "配准合并站数：未记录"
        )
        sections = [
            f"{stage_name}配准详细信息",
            f"船号：{record.get('ship_id', '')}",
            f"{stage_name}数据采集时间：{record.get('collection_time') or '未记录'}",
            f"任务开始时间：{record.get('started_at') or '未记录'}",
            f"完成时间：{record.get('completed_at') or '未记录'}",
            f"状态：{status}",
            merge_line,
            f"任务编号：{record.get('record_id') or '未记录'}",
        ]
        hole = record.get("hole_volume")
        if isinstance(hole, dict) and record.get("stage") == "before":
            if hole.get("enabled") is False:
                sections.append("隔板洞口扫描：已跳过（洞口 0 个，体积 0.000000 m³）")
            else:
                sections.append(
                    f"隔板洞口扫描：保留 {int(hole.get('kept_hole_count', 0))} 个，"
                    f"体积 {float(hole.get('total_volume_m3', 0.0)):.6f} m³"
                )
    else:
        sections = [
            "历史结果详细信息",
            f"船号：{record.get('ship_id', '')}",
            f"测量时间：{measurement_time(record) or '未记录'}",
            f"装砂总体积：{volume_text}",
        ]
        if record.get("tin_volume_m3") is not None:
            try:
                tin_v = float(record["tin_volume_m3"])
                hole_v = float(record.get("hole_volume_m3", 0.0) or 0.0)
                sections.append(f"TIN 泥砂体积：{tin_v:.6f} m³")
                sections.append(f"隔板洞口体积：{hole_v:.6f} m³")
            except (TypeError, ValueError):
                pass
        sections.extend(
            [
                f"状态：{status}",
                f"装砂数据采集时间：{record.get('collection_time') or '未记录'}",
                f"任务编号：{record.get('run_id') or record.get('record_id') or '未记录'}",
            ]
        )
        for ref_key, ref_label in (("before_record_id", "空舱基准合并站数"), ("after_record_id", "装砂点云合并站数")):
            ref_rec = records_by_id.get(str(record.get(ref_key) or ""))
            if ref_rec is not None:
                m_cnt, t_cnt, f_names, part = summarize_merge_status(ref_rec)
                if t_cnt > 0:
                    tail = f"（部分合并，未拼上：{'、'.join(f_names)}）" if part and f_names else ("（部分合并）" if part else "（全部合并）")
                    sections.append(f"{ref_label}：已合并 {m_cnt} / {t_cnt} 站{tail}")
    for key, title in (
        ("before_record_id", "空舱配准任务"),
        ("after_record_id", "装砂配准任务"),
        ("before_input_directory", "空舱数据目录"),
        ("after_input_directory", "装砂数据目录"),
        ("input_directory", "输入数据目录"),
        ("output_path", "配准结果路径"),
        ("task_directory", "任务目录"),
        ("report_path", "报告路径"),
        ("error", "错误信息"),
    ):
        if record.get(key):
            value = str(record[key])
            sections.append(f"{title}：{display_log_text(value) if key == 'error' else value}")
    for key, title in (("input_directories", "输入数据目录"), ("input_files", "输入文件")):
        values = record.get(key)
        if isinstance(values, (list, tuple)) and values:
            sections.append(f"{title}（{len(values)}项）：")
            sections.extend(str(value) for value in values)
        elif values:
            sections.append(f"{title}：{values}")
    ids = {str(item.get("record_id")) for item in store.records if item.get("record_id")}
    for key, title in (("before_record_id", "空舱"), ("after_record_id", "装砂")):
        if record.get(key) and str(record[key]) not in ids:
            sections.append(f"{title}配准记录未找到，无法关联其日志。")
    logs = related_log_paths(store, record)
    if not logs:
        sections.extend(["", "未登记日志路径。"])
    for title, path in logs:
        sections.extend(["", f"========== {title} ==========", f"日志路径：{path}"])
        try:
            contents = path.read_text(encoding="utf-8-sig", errors="replace")
            sections.append(display_log_text(contents) if contents else "（日志为空）")
        except FileNotFoundError:
            sections.append("日志文件不存在，可能已移动或清理。")
        except OSError as exc:
            sections.append(f"日志读取失败：{type(exc).__name__}: {exc}")
    return "\n".join(sections)

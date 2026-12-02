from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import yaml

from .detector import main as detector_main


def _ensure_binary_xyz(input_path: Path, task_dir: Path) -> Path:
    # 仅读头部；不要为检查1 KB的头把整份GB级点云读入内存。
    data_format = None
    with input_path.open('rb') as stream:
        for _ in range(128):
            line = stream.readline(4096).strip().lower()
            if line.startswith(b'data '):
                data_format = line.split()[1]
                break
            if not line and stream.peek(1) == b'':
                break
    # 隔板读取器只支持普通 binary；compressed 必须通过 Open3D 转换。
    if data_format == b'binary':
        return input_path
    cloud = o3d.io.read_point_cloud(str(input_path))
    if cloud.is_empty():
        raise ValueError(f"无法读取装砂前点云：{input_path}")
    binary_path = task_dir / "before_full_binary.pcd"
    if not o3d.io.write_point_cloud(str(binary_path), cloud, write_ascii=False):
        raise RuntimeError(f"无法生成洞口识别用二进制 PCD：{binary_path}")
    return binary_path


def run_hole_volume(input_pcd: str | Path, output_dir: str | Path, config_path: str | Path) -> dict[str, Any]:
    """Run the integrated detector in-process and return a compact report summary."""
    input_pcd = Path(input_pcd).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_dir = output_dir.parent
    hole_input = _ensure_binary_xyz(input_pcd, task_dir)
    with Path(config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    config.setdefault("paths", {})["input_pcd"] = str(hole_input)
    config["paths"]["output_dir"] = str(output_dir)
    runtime_config = task_dir / "hole_volume_config_runtime.yaml"
    runtime_config.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    previous_argv = sys.argv[:]
    try:
        sys.argv = ["hole_volume", "--config", str(runtime_config)]
        result_code = detector_main()
    finally:
        sys.argv = previous_argv
    if result_code not in (None, 0):
        raise RuntimeError(f"隔板洞口识别失败，退出码={result_code}")
    reports = sorted(output_dir.glob("*/hole_volume_report.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not reports:
        raise RuntimeError(f"隔板洞口模块完成，但没有生成报告：{output_dir}")
    report_path = reports[0]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    index = int(report.get("auto_selected_candidate_index", 0))
    candidates = report.get("selected_candidates", [])
    selected = candidates[index] if candidates else {}
    holes = selected.get("holes", [])
    return {
        "enabled": True,
        "status": "success",
        "output_dir": str(report_path.parent),
        "report_path": str(report_path),
        "run_log_path": str(report_path.parent / "run.log"),
        "input_pcd": str(hole_input),
        "hole_count": int(selected.get("hole_count", 0)),
        "kept_hole_count": sum(not bool(item.get("excluded_by_area", False)) for item in holes),
        "total_volume_m3": float(selected.get("total_volume_m3", 0.0)),
        "thickness_m": float(selected.get("thickness_m", 0.0)),
    }

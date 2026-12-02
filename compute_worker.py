"""独立算法计算子进程入口（在 conda Lidar Python 环境中运行）。

与 PyQt5 前端完全隔离，避免 ROS Python 与 conda Open3D 动态库冲突。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

# 剥离 ROS python_qt_binding 注入的 QT_API='pyqt'，并强制 Matplotlib 使用无头 Agg 后端
os.environ.pop("QT_API", None)
os.environ["MPLBACKEND"] = "Agg"

from backend_core import RecordStore, run_registration, run_volume_calculation


def main() -> int:
    parser = argparse.ArgumentParser(description="v4.2 采砂体积测量计算工作进程")
    parser.add_argument("--ship-id", required=True)
    parser.add_argument("--stage", choices=["before", "after"], required=True)
    parser.add_argument("--pcd-dir", required=True)
    parser.add_argument("--task-dir", default="")
    parser.add_argument("--result-json", required=True)
    parser.add_argument(
        "--hole-scan-enabled",
        choices=["auto", "yes", "no"],
        default="auto",
        help="空舱阶段是否执行洞口扫描（auto 跟随 config.yaml）；装砂后阶段忽略",
    )
    args = parser.parse_args()

    result_path = Path(args.result_json)
    store = RecordStore()
    existing_dir = Path(args.task_dir) if args.task_dir else None
    hole_scan_arg: bool | None = (
        None if args.hole_scan_enabled == "auto" else (args.hole_scan_enabled == "yes")
    )

    # 预先绑定重定向前的原始标准输出/错误句柄，避免与 backend_core 的 redirect_stdout(Tee) 产生递归死循环
    raw_stdout = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    raw_stderr = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr

    def emit(text: str) -> None:
        raw_stdout.write(text)
        raw_stdout.flush()

    try:
        reg_record = run_registration(
            store=store,
            ship_id=args.ship_id,
            stage=args.stage,
            input_directory=args.pcd_dir,
            collection_time="",
            log=emit,
            existing_task_dir=existing_dir,
            hole_scan_enabled=hole_scan_arg,
        )
        vol_record = None
        if args.stage == "after":
            vol_record = run_volume_calculation(store=store, after_record=reg_record, log=emit)
        payload = {
            "ok": True,
            "stage": args.stage,
            "record": reg_record,
            "volume": vol_record,
            "error": "",
        }
        result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        raw_stderr.write(tb)
        raw_stderr.flush()
        payload = {
            "ok": False,
            "stage": args.stage,
            "record": None,
            "volume": None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        }
        result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

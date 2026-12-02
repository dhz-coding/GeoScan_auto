"""全生命周期运行调试报告记录器。

程序启动即创建报告文件并实时落盘（每条记录立即 flush），程序退出时写入完整汇总。
报告路径固定保存在：
  <项目目录>/logs/run_YYYYMMDD_HHMMSS.log
  <项目目录>/logs/latest_run.log  (始终与本次运行同步，方便一键查看)
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any


class RuntimeReport:
    """线程安全、实时落盘的程序全生命周期调试报告。"""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self.logs_dir = self.project_root / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.report_path = self.logs_dir / f"run_{stamp}.log"
        self.latest_path = self.logs_dir / "latest_run.log"
        self._lock = threading.RLock()
        self._started_at = datetime.now()
        self._closed = False
        self._stats: dict[str, int] = {
            "ui_actions": 0,
            "http_calls": 0,
            "http_errors": 0,
            "stations_saved": 0,
            "exceptions": 0,
        }

        self._fh_run = self.report_path.open("w", encoding="utf-8", buffering=1)
        self._fh_latest = self.latest_path.open("w", encoding="utf-8", buffering=1)

        self._write_header()
        self._install_global_hooks()

    def _write_raw(self, text: str) -> None:
        with self._lock:
            if self._closed:
                return
            for fh in (self._fh_run, self._fh_latest):
                try:
                    fh.write(text)
                    fh.flush()
                except OSError:
                    pass

    def _write_header(self) -> None:
        lines = [
            "=" * 78,
            "采砂船采砂体积测量系统 (GeoScan_auto) 运行调试报告 (START)",
            "=" * 78,
            f"启动时间      : {self._started_at.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}",
            f"报告文件路径  : {self.report_path}",
            f"最新报告副本  : {self.latest_path}",
            f"进程 PID      : {os.getpid()}",
            f"操作系统      : {platform.platform()} ({platform.machine()})",
            f"Python 路径   : {sys.executable}",
            f"Python 版本   : {sys.version.splitlines()[0]}",
            f"工作目录      : {os.getcwd()}",
            f"项目目录      : {self.project_root}",
            f"LANG/LC_ALL   : LANG={os.environ.get('LANG', '')!r} LC_ALL={os.environ.get('LC_ALL', '')!r} LC_CTYPE={os.environ.get('LC_CTYPE', '')!r}",
            f"DISPLAY       : {os.environ.get('DISPLAY', '')!r}",
            f"FONTCONFIG    : PATH={os.environ.get('FONTCONFIG_PATH', '')!r} FILE={os.environ.get('FONTCONFIG_FILE', '')!r}",
            "=" * 78,
            "",
        ]
        self._write_raw("\n".join(lines))

    def _install_global_hooks(self) -> None:
        orig_sys = sys.excepthook

        def _sys_hook(exc_type, exc_value, exc_tb):
            self.exception("未捕获主线程异常", (exc_type, exc_value, exc_tb))
            orig_sys(exc_type, exc_value, exc_tb)

        sys.excepthook = _sys_hook

        if hasattr(threading, "excepthook"):
            orig_th = threading.excepthook

            def _thread_hook(args):
                self.exception(
                    f"未捕获后台线程异常 ({getattr(args.thread, 'name', 'unknown')})",
                    (args.exc_type, args.exc_value, args.exc_traceback),
                )
                orig_th(args)

            threading.excepthook = _thread_hook

    def log(self, category: str, message: str, detail: Any = None) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        thread_name = threading.current_thread().name
        line = f"[{ts}] [{category:<10}] [{thread_name}] {message}\n"
        if detail is not None:
            if isinstance(detail, (dict, list)):
                try:
                    formatted = json.dumps(detail, ensure_ascii=False, indent=2)
                except TypeError:
                    formatted = repr(detail)
            else:
                formatted = str(detail)
            indented = "\n".join(f"    {row}" for row in formatted.splitlines())
            line += indented + "\n"
        self._write_raw(line)

    def action(self, message: str, detail: Any = None) -> None:
        with self._lock:
            self._stats["ui_actions"] += 1
        self.log("UI_ACTION", message, detail)

    def http(self, message: str, detail: Any = None, is_error: bool = False) -> None:
        with self._lock:
            self._stats["http_calls"] += 1
            if is_error:
                self._stats["http_errors"] += 1
        self.log("HTTP_ERR" if is_error else "HTTP", message, detail)

    def station_saved(self, message: str, detail: Any = None) -> None:
        with self._lock:
            self._stats["stations_saved"] += 1
        self.log("STATION", message, detail)

    def raw_output(self, category: str, text: str) -> None:
        if not text:
            return
        for row in text.splitlines():
            if row.strip():
                self.log(category, row)

    def exception(self, context: str, exc_info: Any = None) -> None:
        with self._lock:
            self._stats["exceptions"] += 1
        if exc_info is None:
            tb = traceback.format_exc()
        elif isinstance(exc_info, BaseException):
            tb = "".join(traceback.format_exception(type(exc_info), exc_info, exc_info.__traceback__))
        else:
            tb = "".join(traceback.format_exception(*exc_info))
        self.log("EXCEPTION", context, tb)

    def close(self, reason: str = "正常退出") -> None:
        with self._lock:
            if self._closed:
                return
            ended = datetime.now()
            elapsed = (ended - self._started_at).total_seconds()
            footer = [
                "",
                "=" * 78,
                f"采砂船采砂体积测量系统 (GeoScan_auto) 运行调试报告 (END - {reason})",
                "=" * 78,
                f"结束时间      : {ended.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}",
                f"总运行时长    : {elapsed:.2f} 秒",
                f"统计摘要      : {json.dumps(self._stats, ensure_ascii=False)}",
                f"报告文件路径  : {self.report_path}",
                "=" * 78,
                "",
            ]
            self._write_raw("\n".join(footer))
            self._closed = True
            for fh in (self._fh_run, self._fh_latest):
                try:
                    fh.close()
                except OSError:
                    pass

"""采砂船采砂体积测量系统 — PyQt5 全屏触控前端（彻底根治字体乱码与系统 26 键小键盘）。

设计亮点：
1. 与 GeoScan 原生客户端同构（系统 Python + PyQt5 + FreeType/HarfBuzz 矢量字体引擎），
   100% 杜绝 conda noxft Tkinter 导致的简体中文方块乱码。
2. 全局设置 QT_IM_MODULE=compose + NoFocus + WA_InputMethodEnabled=False，
   100% 根治切换页面或点击屏幕时 Ubuntu GNOME 弹出 26 键系统虚拟键盘。
3. 视觉与交互深度参照 lidar_v-measure_v4.2 (touch_ui.py)：#f1f5f8 / #183042 / #176b8a 海洋蓝灰触屏风、
   2×2 首页巨型入口、大按钮分页列表、内置 3×4 大数字键盘、船号实时匹配预选已有空舱记录。
4. 采集页右侧直接内嵌 GeoScan 原生 C++ RViz 实时 3D 点云画布 (rviz.VisualizationFrame)，
   无需弹出外部窗口、无需最小化、采集结束绝不退回桌面；启动即全屏锁定，并提供强制退出保底。
5. 点击【全部完成，开始计算】时通过独立纯净子进程调用 conda Lidar 环境执行 v4.2 算法。
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# 必须在导入 PyQt5 之前设置：禁止连接系统 IBus，且与 ROS rviz 绑定共用 pyqt
os.environ["QT_IM_MODULE"] = "compose"
sys.SELECT_QT_BINDING = "pyqt"

from PyQt5 import QtCore, QtGui, QtWidgets

from backend_core import (
    PROJECT_ROOT,
    TASKS_ROOT,
    RecordStore,
    make_record_id,
    make_station_pcd_filename,
    parse_pcd_filename_time,
    read_geoscan_section,
    safe_name,
    sync_stage_pcd_dir,
)
from geoscan_bridge import DeviceSnapshot, GeoScanBridge
from gui_records import (
    display_log_text,
    history_records,
    load_history_details,
    measurement_time,
    natural_ship_key,
    summarize_merge_status,
)
from runtime_report import RuntimeReport


APP_TITLE = "采砂船采砂体积测量系统"
DEFAULT_CONDA_PYTHON = "/home/handsfree/miniconda3/envs/Lidar/bin/python"


def disable_ime_recursive(widget: QtWidgets.QWidget) -> None:
    """递归禁用输入法与焦点，彻底阻止 GNOME 触摸屏弹出系统 26 键键盘。"""
    widget.setFocusPolicy(QtCore.Qt.NoFocus)
    widget.setAttribute(QtCore.Qt.WA_InputMethodEnabled, False)
    for child in widget.findChildren(QtWidgets.QWidget):
        child.setFocusPolicy(QtCore.Qt.NoFocus)
        child.setAttribute(QtCore.Qt.WA_InputMethodEnabled, False)


def select_qt_chinese_font(app: QtWidgets.QApplication, report: RuntimeReport) -> str:
    db = QtGui.QFontDatabase()
    families = list(db.families())
    lower_map = {f.lower(): f for f in families}
    preferred = [
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Source Han Sans CN",
        "Droid Sans Fallback",
        "Microsoft YaHei UI",
        "Microsoft YaHei",
        "SimHei",
    ]
    chosen = ""
    for cand in preferred:
        if cand.lower() in lower_map:
            chosen = lower_map[cand.lower()]
            break
    if not chosen:
        for fam in families:
            up = f" {fam.upper()} "
            if any(k in up for k in (" SC", "HANS", "MICRO HEI", "ZEN HEI", "YAHEI")):
                chosen = fam
                break
    if not chosen:
        chosen = app.font().family()

    font = QtGui.QFont(chosen)
    font.setPixelSize(22)
    app.setFont(font)
    resolved = QtGui.QFontInfo(font).family()
    report.log(
        "FONT",
        f"Qt 矢量字体引擎已启用: requested={chosen!r}, resolved={resolved!r}",
        {"qt_cjk_families": [f for f in families if "cjk" in f.lower() or "hei" in f.lower()][:15]},
    )
    return chosen


def build_stylesheet(font_family: str) -> str:
    """严格参照 lidar_v-measure_v4.2 touch_ui.py 的海洋蓝灰工业触屏配色。"""
    return f"""
    QWidget {{
        font-family: "{font_family}";
        color: #183042;
        background-color: #f1f5f8;
    }}
    QFrame#Card {{
        background-color: #ffffff;
        border: 1px solid #d2dfe7;
        border-radius: 8px;
    }}
    QLabel {{
        background: transparent;
        color: #183042;
    }}
    QLabel#TitleLabel {{
        font-size: 28px;
        font-weight: 600;
        color: #183042;
    }}
    QLabel#SubLabel {{
        font-size: 19px;
        color: #405c70;
    }}
    QLabel#ShipBox {{
        background-color: #ffffff;
        border: 2px solid #b8ccd8;
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 28px;
        font-weight: 600;
        color: #183042;
    }}
    QLabel#BigResultOk {{
        background-color: #dff3e8;
        border: 2px solid #9ad3b5;
        border-radius: 10px;
        padding: 26px;
        font-size: 44px;
        font-weight: 700;
        color: #14532d;
    }}
    QLabel#BigResultErr {{
        background-color: #fde8e8;
        border: 2px solid #f5b5b5;
        border-radius: 10px;
        padding: 24px;
        font-size: 36px;
        font-weight: 700;
        color: #9b1c1c;
    }}
    QLabel#BigResultWarn {{
        background-color: #fef3c7;
        border: 2px solid #f59e0b;
        border-radius: 10px;
        padding: 22px;
        font-size: 36px;
        font-weight: 700;
        color: #92400e;
    }}
    QPushButton {{
        background-color: #e0e9ef;
        color: #183042;
        border: 1px solid #c5d5df;
        border-radius: 8px;
        padding: 14px 18px;
        font-size: 22px;
    }}
    QPushButton:hover {{
        background-color: #cddfea;
    }}
    QPushButton:pressed {{
        background-color: #bdd7e5;
    }}
    QPushButton:disabled {{
        background-color: #e6ebef;
        color: #8799a6;
        border-color: #d8e1e6;
    }}
    QPushButton#HomeTile {{
        font-size: 36px;
        font-weight: 600;
        border-radius: 12px;
        background-color: #e0e9ef;
        border: 2px solid #c2d3de;
    }}
    QPushButton#HomeTile:pressed {{
        background-color: #bdd7e5;
    }}
    QPushButton#PrimaryBtn {{
        background-color: #176b8a;
        color: #ffffff;
        border: none;
        font-size: 24px;
        font-weight: 600;
        padding: 16px 20px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: #205e7b;
    }}
    QPushButton#PrimaryBtn:pressed {{
        background-color: #104c64;
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: #9cb0bc;
        color: #eef4f7;
    }}
    QPushButton#SuccessBtn {{
        background-color: #1e7e4f;
        color: #ffffff;
        border: none;
        font-size: 24px;
        font-weight: 600;
        padding: 16px 20px;
    }}
    QPushButton#SuccessBtn:pressed {{
        background-color: #145a38;
    }}
    QPushButton#SuccessBtn:disabled {{
        background-color: #a8bab2;
        color: #eef4f1;
    }}
    QPushButton#WarnBtn {{
        background-color: #c85a17;
        color: #ffffff;
        border: none;
        font-size: 24px;
        font-weight: 600;
        padding: 16px 20px;
    }}
    QPushButton#WarnBtn:pressed {{
        background-color: #9a4410;
    }}
    QPushButton#WarnBtn:disabled {{
        background-color: #bfa89a;
        color: #f5efec;
    }}
    QPushButton#DangerBtn {{
        background-color: #b83232;
        color: #ffffff;
        border: none;
        font-size: 19px;
        font-weight: 600;
        padding: 10px 18px;
    }}
    QPushButton#DangerBtn:pressed {{
        background-color: #8b2323;
    }}
    QPushButton#NavBtn {{
        font-size: 19px;
        padding: 10px 18px;
    }}
    QPushButton#ListBtn {{
        text-align: left;
        font-size: 20px;
        padding: 14px 16px;
        background-color: #ffffff;
        border: 1px solid #cfdce4;
    }}
    QPushButton#ListBtnSelected {{
        text-align: left;
        font-size: 20px;
        font-weight: 600;
        padding: 14px 16px;
        background-color: #176b8a;
        color: #ffffff;
        border: 2px solid #0f4e66;
    }}
    QPushButton#NumKey {{
        font-size: 28px;
        font-weight: 600;
        background-color: #ffffff;
        border: 1px solid #c5d5df;
        border-radius: 8px;
    }}
    QPushButton#NumKey:pressed {{
        background-color: #bdd7e5;
    }}
    QPlainTextEdit {{
        background-color: #ffffff;
        color: #183042;
        border: 1px solid #d2dfe7;
        border-radius: 8px;
        font-size: 18px;
        padding: 10px;
    }}
    """


class PagedTouchList(QtWidgets.QWidget):
    """参照 v4.2 PagedList 的大按钮分页列表，支持按条件自动翻页并高亮预选。"""

    def __init__(
        self,
        describe: Callable[[Any], str],
        on_choose: Callable[[Any], None],
        page_size: int = 4,
        empty_text: str = "暂无记录",
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.describe = describe
        self.on_choose = on_choose
        self.page_size = page_size
        self.empty_text = empty_text
        self.items: list[Any] = []
        self.selected: Any = None
        self.page = 0

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.rows_box = QtWidgets.QVBoxLayout()
        self.rows_box.setSpacing(8)
        layout.addLayout(self.rows_box, 1)

        pager = QtWidgets.QHBoxLayout()
        pager.setSpacing(10)
        self.btn_prev = QtWidgets.QPushButton("上一页")
        self.btn_prev.setObjectName("NavBtn")
        self.btn_prev.clicked.connect(lambda: self.move_page(-1))
        self.lbl_page = QtWidgets.QLabel("0 / 0")
        self.lbl_page.setObjectName("SubLabel")
        self.lbl_page.setAlignment(QtCore.Qt.AlignCenter)
        self.btn_next = QtWidgets.QPushButton("下一页")
        self.btn_next.setObjectName("NavBtn")
        self.btn_next.clicked.connect(lambda: self.move_page(1))
        pager.addWidget(self.btn_prev)
        pager.addWidget(self.lbl_page, 1)
        pager.addWidget(self.btn_next)
        layout.addLayout(pager)

    def set_items(
        self,
        items: list[Any],
        selected: Any = None,
        reset: bool = False,
        reveal_selected: bool = False,
    ) -> None:
        self.items = list(items)
        self.selected = selected
        if reset:
            self.page = 0
        if reveal_selected and selected is not None and selected in self.items:
            idx = self.items.index(selected)
            self.page = idx // max(1, self.page_size)
        self.render()

    def move_page(self, delta: int) -> None:
        pages = math.ceil(len(self.items) / self.page_size) if self.items else 0
        self.page = max(0, min(max(0, pages - 1), self.page + delta))
        self.render()

    def render(self) -> None:
        while self.rows_box.count():
            item = self.rows_box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        pages = math.ceil(len(self.items) / self.page_size) if self.items else 0
        self.page = max(0, min(self.page, max(0, pages - 1)))
        self.lbl_page.setText(f"{self.page + 1 if pages else 0} / {pages}")
        self.btn_prev.setEnabled(self.page > 0)
        self.btn_next.setEnabled(self.page + 1 < pages)

        if not self.items:
            empty = QtWidgets.QLabel(self.empty_text)
            empty.setObjectName("SubLabel")
            empty.setAlignment(QtCore.Qt.AlignCenter)
            self.rows_box.addWidget(empty, 1)
            return

        start = self.page * self.page_size
        chunk = self.items[start : start + self.page_size]
        for entry in chunk:
            btn = QtWidgets.QPushButton(self.describe(entry))
            btn.setObjectName("ListBtnSelected" if entry == self.selected else "ListBtn")
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            btn.clicked.connect(lambda _checked=False, val=entry: self.on_choose(val))
            disable_ime_recursive(btn)
            self.rows_box.addWidget(btn, 1)
        for _ in range(self.page_size - len(chunk)):
            spacer = QtWidgets.QWidget()
            spacer.setStyleSheet("background: transparent;")
            self.rows_box.addWidget(spacer, 1)


class EmbeddedRvizView(QtWidgets.QFrame):
    """直接内嵌 GeoScan 原生 C++ RViz 实时 3D 点云画布（与 GeoScan 工作台完全同源）。"""

    def __init__(self, rviz_config_path: Path, report: RuntimeReport, parent=None):
        super().__init__(parent)
        self.rviz_config_path = rviz_config_path
        self.report = report
        self.rviz_frame = None
        self.rviz_manager = None
        self._initialized = False

        self.setStyleSheet("background-color: #121c26; border-radius: 8px;")
        self.layout_box = QtWidgets.QVBoxLayout(self)
        self.layout_box.setContentsMargins(0, 0, 0, 0)
        self.layout_box.setSpacing(0)

        self.placeholder = QtWidgets.QLabel("实时 3D 点云预览区\n点击【开始第 1 站】后实时显示扫描画面")
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.placeholder.setStyleSheet("color: #9cb3c4; font-size: 22px; padding: 24px;")
        self.layout_box.addWidget(self.placeholder)

    def ensure_initialized(self) -> bool:
        if self._initialized:
            return self.rviz_frame is not None
        self._initialized = True
        try:
            from rviz import bindings as rviz

            frame = rviz.VisualizationFrame()
            frame.setParent(self)
            frame.setSplashPath("")
            frame.initialize(str(self.rviz_config_path))
            frame.setMenuBar(None)
            if frame.statusBar() is not None:
                frame.statusBar().setSizeGripEnabled(False)
                frame.statusBar().hide()
            frame.setHideButtonVisibility(False)
            for dock in frame.findChildren(QtWidgets.QDockWidget):
                dock.hide()
            for toolbar in frame.findChildren(QtWidgets.QToolBar):
                toolbar.hide()

            manager = frame.getManager()
            tools = manager.getToolManager()
            for idx in range(tools.numTools()):
                tool = tools.getTool(idx)
                if tool.getClassId() == "rviz/MoveCamera":
                    tools.setDefaultTool(tool)
                    tools.setCurrentTool(tool)
                    break

            self.placeholder.hide()
            self.layout_box.addWidget(frame, 1)
            self.rviz_frame = frame
            self.rviz_manager = manager
            self.report.log("RVIZ", f"内嵌 3D RViz 初始化成功: {self.rviz_config_path}")
            return True
        except Exception as exc:
            self.placeholder.setText(f"实时 3D 画布未加载（{type(exc).__name__}）\n扫描采集功能仍可正常使用")
            self.report.exception("初始化内嵌 RViz 失败（降级为状态显示）", exc)
            return False

    def reset_for_new_station(self) -> None:
        if not self.ensure_initialized():
            return
        try:
            if self.rviz_manager is not None:
                self.rviz_manager.resetTime()
                self.report.log("RVIZ", "已重置 RViz 时间与点云缓存（准备显示新站点）")
        except Exception as exc:
            self.report.log("RVIZ", f"resetTime 警告: {exc}")

    def shutdown(self) -> None:
        try:
            if self.rviz_manager is not None:
                self.rviz_manager.stopUpdate()
        except Exception:
            pass


class TouchDialog(QtWidgets.QDialog):
    """大字号无输入法触屏对话框（用于提示、确认与强制退出）。"""

    def __init__(
        self,
        parent: QtWidgets.QWidget,
        title: str,
        message: str,
        buttons: list[tuple[str, str, int]],
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setWindowFlags(QtCore.Qt.Dialog | QtCore.Qt.FramelessWindowHint)
        self.setMinimumSize(580, 320)
        self.result_code = 0

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        card.setStyleSheet(
            "QFrame#Card { background-color: #f1f5f8; border: 3px solid #176b8a; border-radius: 12px; }"
        )
        outer.addWidget(card)

        vbox = QtWidgets.QVBoxLayout(card)
        vbox.setContentsMargins(24, 20, 24, 20)
        vbox.setSpacing(16)

        lbl_title = QtWidgets.QLabel(title)
        lbl_title.setObjectName("TitleLabel")
        vbox.addWidget(lbl_title)

        lbl_msg = QtWidgets.QLabel(message)
        lbl_msg.setWordWrap(True)
        lbl_msg.setStyleSheet(
            "background-color: #ffffff; border: 1px solid #d2dfe7; border-radius: 8px; padding: 16px; font-size: 21px;"
        )
        vbox.addWidget(lbl_msg, 1)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(14)
        for text, obj_name, code in buttons:
            btn = QtWidgets.QPushButton(text)
            btn.setObjectName(obj_name)
            btn.clicked.connect(lambda _c=False, rc=code: self._finish(rc))
            row.addWidget(btn, 1)
        vbox.addLayout(row)
        disable_ime_recursive(self)

    def _finish(self, code: int) -> None:
        self.result_code = code
        self.accept()


class NumericKeypadDialog(QtWidgets.QDialog):
    """离线页面船号输入用大数字键盘弹窗。"""

    def __init__(self, parent: QtWidgets.QWidget, initial: str = ""):
        super().__init__(parent)
        self.setModal(True)
        self.setWindowFlags(QtCore.Qt.Dialog | QtCore.Qt.FramelessWindowHint)
        self.setMinimumSize(520, 480)
        self.value = initial

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card = QtWidgets.QFrame()
        card.setStyleSheet(
            "background-color: #f1f5f8; border: 3px solid #176b8a; border-radius: 12px;"
        )
        outer.addWidget(card)

        vbox = QtWidgets.QVBoxLayout(card)
        vbox.setContentsMargins(20, 18, 20, 18)
        vbox.setSpacing(12)

        self.display = QtWidgets.QLabel(self.value or "请点击数字输入船号")
        self.display.setObjectName("ShipBox")
        self.display.setAlignment(QtCore.Qt.AlignCenter)
        vbox.addWidget(self.display)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(8)
        keys = [
            ("1", "1"), ("2", "2"), ("3", "3"),
            ("4", "4"), ("5", "5"), ("6", "6"),
            ("7", "7"), ("8", "8"), ("9", "9"),
            ("清空", "CLR"), ("0", "0"), ("退格", "BS"),
        ]
        for idx, (label, token) in enumerate(keys):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("WarnBtn" if token == "BS" else "NavBtn" if token == "CLR" else "NumKey")
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            btn.clicked.connect(lambda _c=False, tk_val=token: self._press(tk_val))
            grid.addWidget(btn, idx // 3, idx % 3)
        vbox.addLayout(grid, 1)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(12)
        btn_cancel = QtWidgets.QPushButton("取消")
        btn_cancel.setObjectName("NavBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QtWidgets.QPushButton("确定")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self.accept)
        row.addWidget(btn_cancel, 1)
        row.addWidget(btn_ok, 1)
        vbox.addLayout(row)
        disable_ime_recursive(self)

    def _press(self, token: str) -> None:
        if token == "CLR":
            self.value = ""
        elif token == "BS":
            self.value = self.value[:-1]
        elif len(self.value) < 16:
            self.value += token
        self.display.setText(self.value or "请点击数字输入船号")


class _WorkerSignals(QtCore.QObject):
    heartbeat = QtCore.pyqtSignal(object)
    station_started = QtCore.pyqtSignal(str, str)
    station_saved = QtCore.pyqtSignal(str, str)
    reset_done = QtCore.pyqtSignal(str)
    compute_progress = QtCore.pyqtSignal(str)
    compute_done = QtCore.pyqtSignal(dict)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, report: RuntimeReport):
        super().__init__()
        self.report = report
        self.geoscan_cfg = read_geoscan_section()
        # 内嵌 RViz 由本窗口自行渲染，因此通知 GeoScan 后台无需再弹独立外部 RViz 窗口
        bridge_cfg = dict(self.geoscan_cfg)
        bridge_cfg["open_rviz"] = False
        self.bridge = GeoScanBridge(bridge_cfg, report=self.report)
        self.store = RecordStore()
        self.signals = _WorkerSignals()
        self._last_snapshot = DeviceSnapshot(online=False)
        self._running = True
        self._computing = False
        self._title_taps: list[float] = []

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

        self.setWindowTitle(APP_TITLE)
        self._build_ui()
        self._connect_signals()
        disable_ime_recursive(self)

        # 快捷键保底：Ctrl+Shift+Q 呼出退出/强制退出，F11 切换全屏
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Shift+Q"), self, activated=self.prompt_exit)
        QtWidgets.QShortcut(QtGui.QKeySequence("F11"), self, activated=self.toggle_fullscreen)

        self.show_page("home", APP_TITLE)
        self._start_heartbeat_thread()

        self.scan_timer = QtCore.QTimer(self)
        self.scan_timer.setInterval(200)
        self.scan_timer.timeout.connect(self._tick_scan_timer)
        self.scan_timer.start()

    def _connect_signals(self) -> None:
        self.signals.heartbeat.connect(self._apply_snapshot)
        self.signals.station_started.connect(self._on_station_started)
        self.signals.station_saved.connect(self._on_station_saved)
        self.signals.reset_done.connect(lambda msg: self.show_notice("复位完成", msg))
        self.signals.compute_progress.connect(lambda txt: self.lbl_comp_step.setText(txt))
        self.signals.compute_done.connect(self._on_compute_done)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def _on_title_clicked(self) -> None:
        now = time.monotonic()
        self._title_taps = [t for t in self._title_taps if now - t <= 2.5]
        self._title_taps.append(now)
        if len(self._title_taps) >= 5:
            self._title_taps.clear()
            self.prompt_exit()

    # ====================================================================
    # 顶栏与页面栈搭建
    # ====================================================================
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(18, 12, 18, 10)
        root.setSpacing(10)

        # 顶栏
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(12)
        self.btn_title = QtWidgets.QPushButton(APP_TITLE)
        self.btn_title.setFlat(True)
        self.btn_title.setStyleSheet(
            "background: transparent; border: none; font-size: 28px; font-weight: 700; color: #183042; text-align: left; padding: 4px;"
        )
        self.btn_title.clicked.connect(self._on_title_clicked)
        header.addWidget(self.btn_title)
        header.addStretch(1)

        self.lbl_dot = QtWidgets.QLabel("●")
        self.lbl_dot.setStyleSheet("color: #b83232; font-size: 22px;")
        header.addWidget(self.lbl_dot)

        self.lbl_dev_status = QtWidgets.QLabel("检测雷达中")
        self.lbl_dev_status.setObjectName("SubLabel")
        header.addWidget(self.lbl_dev_status)

        self.btn_reset = QtWidgets.QPushButton("复位雷达")
        self.btn_reset.setObjectName("DangerBtn")
        self.btn_reset.clicked.connect(self.reset_device)
        header.addWidget(self.btn_reset)

        self.btn_home = QtWidgets.QPushButton("返回首页")
        self.btn_home.setObjectName("NavBtn")
        self.btn_home.clicked.connect(self.back_to_home)
        header.addWidget(self.btn_home)

        self.btn_exit = QtWidgets.QPushButton("退出")
        self.btn_exit.setObjectName("NavBtn")
        self.btn_exit.clicked.connect(self.prompt_exit)
        header.addWidget(self.btn_exit)
        root.addLayout(header)

        # 页面栈
        self.stack = QtWidgets.QStackedWidget()
        root.addWidget(self.stack, 1)

        # 底栏统计
        self.lbl_footer = QtWidgets.QLabel("")
        self.lbl_footer.setObjectName("SubLabel")
        root.addWidget(self.lbl_footer)

        self.pages: dict[str, QtWidgets.QWidget] = {}
        self._build_home_page()
        self._build_ship_page()
        self._build_capture_page()
        self._build_computing_page()
        self._build_result_page()
        self._build_history_page()
        self._build_details_page()
        self._build_offline_page()

    def _add_page(self, name: str, widget: QtWidgets.QWidget) -> None:
        self.pages[name] = widget
        self.stack.addWidget(widget)

    def show_page(self, name: str, title: str = "") -> None:
        self.report.action(f"切换页面 -> {name}")
        self.stack.setCurrentWidget(self.pages[name])
        if title:
            self.btn_title.setText(title)
        is_home = name == "home"
        self.btn_home.setVisible(not is_home)
        self.btn_exit.setVisible(is_home)
        self._update_footer(name)

    def _update_footer(self, page_name: str) -> None:
        self.store.load()
        before_cnt = len(self.store.successful("before"))
        after_cnt = len(self.store.successful("after"))
        vol_cnt = sum(r.get("status") == "success" for r in history_records(self.store))
        if page_name == "history":
            self.lbl_footer.setText(
                f"历史统计：已完成空舱配准 {before_cnt} 条，装砂配准 {after_cnt} 条，体积计算 {vol_cnt} 条"
            )
            self.lbl_footer.setVisible(True)
        elif page_name == "home":
            self.lbl_footer.setText(
                f"本机记录：空舱 {before_cnt} 条 | 测方 {vol_cnt} 条 | 报告：logs/latest_run.log"
            )
            self.lbl_footer.setVisible(True)
        else:
            self.lbl_footer.setVisible(False)

    # ====================================================================
    # 页面 1：首页（v4.2 风格 2×2 巨型触控入口）
    # ====================================================================
    def _build_home_page(self) -> None:
        page = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(page)
        grid.setContentsMargins(4, 6, 4, 6)
        grid.setSpacing(18)

        entries = [
            ("空舱配准", lambda: self.open_ship_page("before")),
            ("装砂后配准", lambda: self.open_ship_page("after")),
            ("历史结果", self.open_history_page),
            ("离线计算", self.open_offline_page),
        ]
        for idx, (label, handler) in enumerate(entries):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("HomeTile")
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            btn.clicked.connect(handler)
            grid.addWidget(btn, idx // 2, idx % 2)
        self._add_page("home", page)

    # ====================================================================
    # 页面 2：输入船号 + 右侧自动预选空舱记录 + 双按钮联动
    # ====================================================================
    def _build_ship_page(self) -> None:
        page = QtWidgets.QWidget()
        hbox = QtWidgets.QHBoxLayout(page)
        hbox.setContentsMargins(0, 4, 0, 4)
        hbox.setSpacing(18)

        # 左侧：船号显示框 + 内置 3×4 超大触控数字键盘
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(10)

        self.ship_value = ""
        self.lbl_ship_box = QtWidgets.QLabel("请点击下方数字输入船号")
        self.lbl_ship_box.setObjectName("ShipBox")
        left.addWidget(self.lbl_ship_box)

        self.lbl_ship_hint = QtWidgets.QLabel("输入船号自动匹配右侧空舱记录")
        self.lbl_ship_hint.setObjectName("SubLabel")
        self.lbl_ship_hint.setWordWrap(True)
        left.addWidget(self.lbl_ship_hint)

        pad = QtWidgets.QGridLayout()
        pad.setSpacing(8)
        keys = [
            ("1", "1"), ("2", "2"), ("3", "3"),
            ("4", "4"), ("5", "5"), ("6", "6"),
            ("7", "7"), ("8", "8"), ("9", "9"),
            ("清空", "CLR"), ("0", "0"), ("退格", "BS"),
        ]
        for idx, (label, token) in enumerate(keys):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("WarnBtn" if token == "BS" else "NavBtn" if token == "CLR" else "NumKey")
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            btn.clicked.connect(lambda _c=False, tk_val=token: self._on_numpad(tk_val))
            pad.addWidget(btn, idx // 3, idx % 3)
        left.addLayout(pad, 1)
        hbox.addLayout(left, 52)

        # 右侧：已配准空舱记录列表（自动预选）+ 装砂后配准（未预选灰显）+ 进入空舱配准
        right_card = QtWidgets.QFrame()
        right_card.setObjectName("Card")
        right = QtWidgets.QVBoxLayout(right_card)
        right.setContentsMargins(14, 14, 14, 14)
        right.setSpacing(10)

        lbl_right = QtWidgets.QLabel("已配准空舱记录（输入船号自动预选）")
        lbl_right.setObjectName("SubLabel")
        right.addWidget(lbl_right)

        self.ship_record_list = PagedTouchList(
            describe=self._describe_before_record,
            on_choose=self._on_pick_before_record,
            page_size=3,
            empty_text="暂无已配准空舱记录",
        )
        right.addWidget(self.ship_record_list, 1)

        self.btn_go_after = QtWidgets.QPushButton("装砂后配准（采集测方）")
        self.btn_go_after.setObjectName("SuccessBtn")
        self.btn_go_after.setEnabled(False)
        self.btn_go_after.clicked.connect(lambda: self.enter_capture_page("after"))
        right.addWidget(self.btn_go_after)

        self.btn_go_before = QtWidgets.QPushButton("进入空舱配准（采集空舱）")
        self.btn_go_before.setObjectName("PrimaryBtn")
        self.btn_go_before.setEnabled(False)
        self.btn_go_before.clicked.connect(lambda: self.enter_capture_page("before"))
        right.addWidget(self.btn_go_before)

        hbox.addWidget(right_card, 48)
        self._add_page("ship", page)

    def _before_records_by_ship(self) -> list[dict[str, Any]]:
        self.store.load()
        latest: dict[str, dict[str, Any]] = {}
        for rec in self.store.successful("before"):
            ship = str(rec.get("ship_id", "")).strip()
            if not ship:
                continue
            prev = latest.get(ship)
            if prev is None or str(rec.get("completed_at", "")) > str(prev.get("completed_at", "")):
                latest[ship] = rec
        return [latest[s] for s in sorted(latest, key=natural_ship_key)]

    @staticmethod
    def _describe_before_record(rec: dict[str, Any]) -> str:
        ship = str(rec.get("ship_id", ""))
        ts = str(rec.get("collection_time") or rec.get("completed_at") or "")
        short_ts = ts[5:16] if len(ts) >= 16 else ts
        merged, total, _, is_partial = summarize_merge_status(rec)
        if total > 0:
            tag = f"空舱仅{merged}/{total}站" if is_partial else f"空舱 {merged}/{total}站"
            return f"船号 {ship}  |  {tag} ({short_ts})"
        return f"船号 {ship}  |  空舱已配 ({short_ts})"

    def open_ship_page(self, preferred_stage: str) -> None:
        self.cap_stage = preferred_stage
        self._set_ship_value(self.ship_value)
        title = "空舱配准 · 输入船号" if preferred_stage == "before" else "装砂后配准 · 输入船号"
        self.show_page("ship", title)

    def _on_numpad(self, token: str) -> None:
        if token == "CLR":
            self._set_ship_value("")
        elif token == "BS":
            self._set_ship_value(self.ship_value[:-1])
        elif len(self.ship_value) < 16:
            self._set_ship_value(self.ship_value + token)

    def _on_pick_before_record(self, rec: dict[str, Any]) -> None:
        self._set_ship_value(str(rec.get("ship_id", "")).strip())

    def _set_ship_value(self, val: str) -> None:
        self.ship_value = val.strip()[:16]
        if self.ship_value:
            self.lbl_ship_box.setText(f"船号：{self.ship_value}")
            self.lbl_ship_box.setStyleSheet("")
        else:
            self.lbl_ship_box.setText("请点击下方数字输入船号")
            self.lbl_ship_box.setStyleSheet("color: #7d92a1;")

        records = self._before_records_by_ship()
        matched = (
            next((r for r in records if str(r.get("ship_id", "")).strip() == self.ship_value), None)
            if self.ship_value
            else None
        )
        self.ship_record_list.set_items(
            records, selected=matched, reveal_selected=matched is not None
        )
        self.btn_go_before.setEnabled(bool(self.ship_value))
        self.btn_go_after.setEnabled(matched is not None)
        self.btn_go_before.setText(
            "重新采集空舱配准" if matched is not None else "进入空舱配准（采集空舱）"
        )

        if not self.ship_value:
            self.lbl_ship_hint.setText("点击数字输入船号，或直接点选右侧已配准记录")
        elif matched is not None:
            ts = str(matched.get("collection_time") or matched.get("completed_at") or "")
            merged, total, _, is_partial = summarize_merge_status(matched)
            if total > 0 and is_partial:
                self.lbl_ship_hint.setText(
                    f"已预选船号 {self.ship_value} 空舱记录（注意：仅合并 {merged}/{total} 站，若缺角建议点【重新采集空舱配准】）"
                )
            elif total > 0:
                self.lbl_ship_hint.setText(
                    f"已自动预选船号 {self.ship_value} 空舱记录（已合并 {merged}/{total} 站，{ts}），可直接点【装砂后配准】或【重新采集空舱配准】"
                )
            else:
                self.lbl_ship_hint.setText(
                    f"已自动预选船号 {self.ship_value} 空舱记录（{ts}），可直接点【装砂后配准】或【重新采集空舱配准】"
                )
        else:
            self.lbl_ship_hint.setText(f"船号 {self.ship_value} 尚未配准空舱，请点击右下角【进入空舱配准】")

    # ====================================================================
    # 页面 3：分站采集 + 右侧内嵌 GeoScan 实时 3D 点云预览（不退桌面）
    # ====================================================================
    def _build_capture_page(self) -> None:
        page = QtWidgets.QWidget()
        hbox = QtWidgets.QHBoxLayout(page)
        hbox.setContentsMargins(0, 4, 0, 4)
        hbox.setSpacing(14)

        # 左侧控制与站点清单（38%）
        left_card = QtWidgets.QFrame()
        left_card.setObjectName("Card")
        left = QtWidgets.QVBoxLayout(left_card)
        left.setContentsMargins(14, 14, 14, 14)
        left.setSpacing(10)

        self.lbl_cap_state = QtWidgets.QLabel("第 1 站：待机")
        self.lbl_cap_state.setWordWrap(True)
        self.lbl_cap_state.setStyleSheet(
            "background-color: #eef4f8; border-radius: 6px; padding: 12px; font-size: 20px; font-weight: 600;"
        )
        left.addWidget(self.lbl_cap_state)

        self.btn_start_station = QtWidgets.QPushButton("开始第 1 站")
        self.btn_start_station.setObjectName("SuccessBtn")
        self.btn_start_station.clicked.connect(self.start_station)
        left.addWidget(self.btn_start_station)

        self.btn_end_station = QtWidgets.QPushButton("结束本站")
        self.btn_end_station.setObjectName("WarnBtn")
        self.btn_end_station.setEnabled(False)
        self.btn_end_station.clicked.connect(self.end_station)
        left.addWidget(self.btn_end_station)

        self.btn_finish_capture = QtWidgets.QPushButton("全部完成，开始计算")
        self.btn_finish_capture.setObjectName("PrimaryBtn")
        self.btn_finish_capture.setEnabled(False)
        self.btn_finish_capture.clicked.connect(self.finish_capture_and_compute)
        left.addWidget(self.btn_finish_capture)

        lbl_list = QtWidgets.QLabel("已采集站点")
        lbl_list.setObjectName("SubLabel")
        left.addWidget(lbl_list)

        self.cap_station_list = PagedTouchList(
            describe=lambda s: f"第 {s['index']} 站  {s['time']}  ({s['size_mb']:.1f}MB)",
            on_choose=lambda _s: None,
            page_size=2,
            empty_text="尚未采集站点",
        )
        left.addWidget(self.cap_station_list, 1)

        self.btn_del_station = QtWidgets.QPushButton("删除上一站")
        self.btn_del_station.setObjectName("NavBtn")
        self.btn_del_station.setEnabled(False)
        self.btn_del_station.clicked.connect(self.delete_last_station)
        left.addWidget(self.btn_del_station)

        hbox.addWidget(left_card, 38)

        # 右侧：内嵌 GeoScan 实时 3D 点云预览画布（62%）
        self.rviz_view = EmbeddedRvizView(PROJECT_ROOT / "embedded_slam.rviz", self.report)
        hbox.addWidget(self.rviz_view, 62)

        self._add_page("capture", page)

    def enter_capture_page(self, stage: str) -> None:
        ship = self.ship_value.strip()
        if not ship:
            self.show_notice("请输入船号", "请先输入或选择船号。")
            return
        if stage == "after" and self.store.latest_successful(ship, "before") is None:
            self.show_notice("缺少空舱基准", f"船号 {ship} 尚未完成空舱配准，请先点击【进入空舱配准】。")
            return
        if not self._last_snapshot.online:
            self.show_notice("雷达未连接", f"未检测到 GeoScan 任务中心 ({self.bridge.base_url})。")
            return
        if not self._last_snapshot.is_idle:
            self.show_notice("雷达正忙", f"当前状态为 {self._last_snapshot.statuses}，请先点击右上角【复位雷达】。")
            return

        self.cap_ship_id = ship
        self.cap_stage = stage
        rec_id = make_record_id(ship, stage)
        self.cap_task_dir = TASKS_ROOT / safe_name(ship) / "running" / rec_id
        self.cap_raw_dir = self.cap_task_dir / "raw_stations"
        self.cap_raw_dir.mkdir(parents=True, exist_ok=True)
        self.cap_stations = []
        self.cap_scanning = False
        self.cap_busy = False
        self.cap_active_project = ""
        self.cap_stage_synced = False

        stage_name = "空舱配准采集" if stage == "before" else "装砂后采集"
        self.lbl_cap_state.setText("第 1 站：请站稳后点击【开始第 1 站】")
        self._refresh_capture_controls()
        self.show_page("capture", f"{stage_name} · 船号 {ship}")
        QtCore.QTimer.singleShot(150, self.rviz_view.ensure_initialized)

    def _refresh_capture_controls(self) -> None:
        self.cap_station_list.set_items(self.cap_stations)
        can_op = not self.cap_scanning and not self.cap_busy
        next_idx = len(self.cap_stations) + 1
        self.btn_start_station.setText(f"开始第 {next_idx} 站")
        self.btn_start_station.setEnabled(can_op)
        if not self.cap_scanning:
            self.btn_end_station.setEnabled(False)
        self.btn_finish_capture.setEnabled(can_op and len(self.cap_stations) >= 1)
        self.btn_del_station.setEnabled(can_op and len(self.cap_stations) >= 1)

    def _tick_scan_timer(self) -> None:
        if not self.cap_scanning:
            return
        elapsed = time.monotonic() - self.cap_scan_started
        min_s = self.bridge.min_scan_seconds
        if elapsed < min_s:
            remain = max(1, int(min_s - elapsed + 0.99))
            self.lbl_cap_state.setText(f"第 {self.cap_active_index} 站扫描中：{elapsed:.1f} 秒（还需 {remain} 秒）")
            self.btn_end_station.setEnabled(False)
        else:
            self.lbl_cap_state.setText(f"第 {self.cap_active_index} 站扫描中：{elapsed:.1f} 秒（可结束本站）")
            self.btn_end_station.setEnabled(True)

    def start_station(self) -> None:
        if self.cap_scanning or self.cap_busy:
            return
        self.cap_busy = True
        self.cap_active_index = len(self.cap_stations) + 1
        proj = self.bridge.make_station_project_name(
            self.cap_ship_id, self.cap_stage, self.cap_active_index
        )
        self.report.action(f"开始第 {self.cap_active_index} 站: {proj}")
        self.lbl_cap_state.setText(f"第 {self.cap_active_index} 站：正在启动雷达…")
        self._refresh_capture_controls()
        self.rviz_view.reset_for_new_station()

        def worker() -> None:
            try:
                path = self.bridge.start_station(proj)
                self.signals.station_started.emit(path, "")
            except Exception as exc:
                self.report.exception("start_station 异常", exc)
                self.signals.station_started.emit("", str(exc))

        threading.Thread(target=worker, name="start_station", daemon=True).start()

    def _on_station_started(self, project_path: str, error: str) -> None:
        self.cap_busy = False
        if error:
            self.lbl_cap_state.setText("启动失败，请重试或点击【复位雷达】")
            self._refresh_capture_controls()
            self.show_notice("启动失败", error)
            return
        self.cap_active_project = project_path
        self.cap_scanning = True
        self.cap_scan_started = time.monotonic()
        self.rviz_view.reset_for_new_station()
        self._refresh_capture_controls()

    def end_station(self) -> None:
        if not self.cap_scanning or self.cap_busy or self.cap_raw_dir is None:
            return
        self.cap_scanning = False
        self.cap_busy = True
        self.btn_end_station.setEnabled(False)
        self.lbl_cap_state.setText(f"第 {self.cap_active_index} 站：正在保存点云…")
        end_dt = datetime.now().replace(microsecond=0)
        dest_pcd = self.cap_raw_dir / make_station_pcd_filename(self.cap_active_index, when=end_dt)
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
                self.signals.station_saved.emit(str(saved), "")
            except Exception as exc:
                self.report.exception("end_station 异常", exc)
                self.signals.station_saved.emit("", str(exc))

        threading.Thread(target=worker, name="end_station", daemon=True).start()

    def _on_station_saved(self, pcd_path_str: str, error: str) -> None:
        self.cap_busy = False
        if error or not pcd_path_str:
            self.lbl_cap_state.setText("保存失败，请重试")
            self._refresh_capture_controls()
            self.show_notice("保存失败", error or "未生成单站点云")
            return
        pcd_path = Path(pcd_path_str)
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
            stage_dir = sync_stage_pcd_dir(
                self.cap_ship_id,
                self.cap_stage,
                [Path(s["path"]) for s in self.cap_stations],
            )
            self.cap_stage_synced = True
            if stage_dir is not None:
                self.report.log(
                    "STATION",
                    f"已同步船号阶段点云目录: {stage_dir} (共 {len(self.cap_stations)} 站)",
                )
        except Exception as exc:
            self.report.exception("同步阶段点云目录失败", exc)
        self.lbl_cap_state.setText(f"第 {self.cap_active_index} 站已保存 ({size_mb:.1f} MB)，可换下一站")
        self._refresh_capture_controls()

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
                sync_stage_pcd_dir(
                    self.cap_ship_id,
                    self.cap_stage,
                    [Path(s["path"]) for s in self.cap_stations],
                    allow_empty=True,
                )
            except Exception as exc:
                self.report.exception("删除站点后同步阶段点云目录失败", exc)
        self.report.action(f"删除第 {removed['index']} 站")
        self.lbl_cap_state.setText(f"已删除第 {removed['index']} 站")
        self._refresh_capture_controls()

    def _ask_hole_scan(self) -> bool | None:
        dlg = TouchDialog(
            self,
            "是否进行洞口扫描",
            "空舱配准完成后，是否识别隔板洞口并计算洞口体积？\n选择【跳过扫描】将按 0 个洞口（洞口体积 0 m³）继续。",
            [
                ("进行洞口扫描", "PrimaryBtn", 1),
                ("跳过扫描（洞口为0）", "WarnBtn", 2),
                ("取消", "NavBtn", 0),
            ],
        )
        dlg.exec_()
        if dlg.result_code not in (1, 2):
            self.report.action("空舱洞口扫描弹窗：取消返回")
            return None
        enabled = dlg.result_code == 1
        self.report.action(f"空舱洞口扫描选择：{'执行' if enabled else '跳过（0个洞口）'}")
        return enabled

    def finish_capture_and_compute(self) -> None:
        if not self.cap_stations or self.cap_raw_dir is None or self.cap_task_dir is None:
            return
        hole_scan_enabled: bool | None = None
        if self.cap_stage == "before":
            hole_scan_enabled = self._ask_hole_scan()
            if hole_scan_enabled is None:
                return
        self._start_compute_worker(
            ship_id=self.cap_ship_id,
            stage=self.cap_stage,
            pcd_dir=str(self.cap_raw_dir),
            task_dir=str(self.cap_task_dir),
            hole_scan_enabled=hole_scan_enabled,
        )

    # ====================================================================
    # 页面 4：计算进度页 & 页面 5：超大字 TIN 体积结果页
    # ====================================================================
    def _build_computing_page(self) -> None:
        page = QtWidgets.QFrame()
        page.setObjectName("Card")
        vbox = QtWidgets.QVBoxLayout(page)
        vbox.setContentsMargins(28, 28, 28, 24)
        vbox.setSpacing(18)

        self.lbl_comp_title = QtWidgets.QLabel("正在执行 v4.2 配准与体积计算…")
        self.lbl_comp_title.setObjectName("TitleLabel")
        vbox.addWidget(self.lbl_comp_title)

        self.lbl_comp_step = QtWidgets.QLabel("正在启动计算进程，请稍候…")
        self.lbl_comp_step.setWordWrap(True)
        self.lbl_comp_step.setStyleSheet(
            "background-color: #f1f5f8; border-radius: 8px; padding: 20px; font-size: 22px;"
        )
        vbox.addWidget(self.lbl_comp_step, 1)

        lbl_tip = QtWidgets.QLabel(f"详尽调试报告实时写入：{self.report.latest_path}")
        lbl_tip.setObjectName("SubLabel")
        vbox.addWidget(lbl_tip)
        self._add_page("computing", page)

    def _build_result_page(self) -> None:
        page = QtWidgets.QFrame()
        page.setObjectName("Card")
        vbox = QtWidgets.QVBoxLayout(page)
        vbox.setContentsMargins(26, 24, 26, 24)
        vbox.setSpacing(18)

        self.lbl_res_big = QtWidgets.QLabel("")
        self.lbl_res_big.setObjectName("BigResultOk")
        self.lbl_res_big.setAlignment(QtCore.Qt.AlignCenter)
        vbox.addWidget(self.lbl_res_big)

        self.lbl_res_detail = QtWidgets.QLabel("")
        self.lbl_res_detail.setWordWrap(True)
        self.lbl_res_detail.setStyleSheet("font-size: 22px; padding: 12px;")
        vbox.addWidget(self.lbl_res_detail, 1)

        btn_back = QtWidgets.QPushButton("返回首页")
        btn_back.setObjectName("PrimaryBtn")
        btn_back.clicked.connect(self.back_to_home)
        vbox.addWidget(btn_back)
        self._add_page("result", page)

    # ====================================================================
    # 页面 6：历史结果页 & 页面 7：详情日志页
    # ====================================================================
    def _build_history_page(self) -> None:
        page = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(page)
        vbox.setContentsMargins(0, 4, 0, 4)
        self.history_list = PagedTouchList(
            describe=self._describe_history_item,
            on_choose=self._open_history_detail,
            page_size=5,
            empty_text="暂无历史体积测量记录",
        )
        vbox.addWidget(self.history_list, 1)
        self._add_page("history", page)

    @staticmethod
    def _describe_history_item(rec: dict[str, Any]) -> str:
        ship = rec.get("ship_id", "未知")
        when = measurement_time(rec)
        if rec.get("status") == "success" and rec.get("volume_m3") is not None:
            vol_val = float(rec["volume_m3"])
            if "tin_volume_m3" in rec:
                tin_val = float(rec.get("tin_volume_m3", vol_val))
                hole_val = float(rec.get("hole_volume_m3", 0.0))
                vol_str = f"总体积：{vol_val:.2f} m³（TIN {tin_val:.2f} + 洞口 {hole_val:.2f}）"
            else:
                vol_str = f"TIN 体积：{vol_val:.2f} m³"
        else:
            vol_str = "计算失败"
        return f"船号 {ship}   |   {vol_str}   |   {when}"

    def open_history_page(self) -> None:
        self.store.load()
        self.history_list.set_items(history_records(self.store), reset=True)
        self.show_page("history", "历史结果")

    def _build_details_page(self) -> None:
        page = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(page)
        vbox.setContentsMargins(0, 4, 0, 4)
        vbox.setSpacing(10)

        self.txt_details = QtWidgets.QPlainTextEdit()
        self.txt_details.setReadOnly(True)
        vbox.addWidget(self.txt_details, 1)

        nav = QtWidgets.QHBoxLayout()
        nav.setSpacing(12)
        btn_up = QtWidgets.QPushButton("向上翻页")
        btn_up.setObjectName("NavBtn")
        btn_up.clicked.connect(
            lambda: self.txt_details.verticalScrollBar().triggerAction(
                QtWidgets.QAbstractSlider.SliderPageStepSub
            )
        )
        btn_down = QtWidgets.QPushButton("向下翻页")
        btn_down.setObjectName("NavBtn")
        btn_down.clicked.connect(
            lambda: self.txt_details.verticalScrollBar().triggerAction(
                QtWidgets.QAbstractSlider.SliderPageStepAdd
            )
        )
        btn_ret = QtWidgets.QPushButton("返回历史列表")
        btn_ret.setObjectName("PrimaryBtn")
        btn_ret.clicked.connect(self.open_history_page)
        nav.addWidget(btn_up, 1)
        nav.addWidget(btn_down, 1)
        nav.addWidget(btn_ret, 1)
        vbox.addLayout(nav)
        self._add_page("details", page)

    def _open_history_detail(self, rec: dict[str, Any]) -> None:
        self.store.load()
        text = load_history_details(self.store, rec)
        self.txt_details.setPlainText(display_log_text(text))
        self.show_page("details", f"船号 {rec.get('ship_id', '')} · 详情与日志")

    # ====================================================================
    # 页面 8：离线计算页（内置大数字键盘，绝不唤起系统键盘）
    # ====================================================================
    def _build_offline_page(self) -> None:
        page = QtWidgets.QFrame()
        page.setObjectName("Card")
        vbox = QtWidgets.QVBoxLayout(page)
        vbox.setContentsMargins(24, 20, 24, 20)
        vbox.setSpacing(16)

        self.off_ship = ""
        self.off_stage = "before"
        self.off_dir = ""

        row_ship = QtWidgets.QHBoxLayout()
        row_ship.addWidget(QtWidgets.QLabel("船号："))
        self.lbl_off_ship = QtWidgets.QLabel("点击右侧输入船号")
        self.lbl_off_ship.setObjectName("ShipBox")
        row_ship.addWidget(self.lbl_off_ship, 1)
        btn_pad = QtWidgets.QPushButton("数字键盘")
        btn_pad.setObjectName("NavBtn")
        btn_pad.clicked.connect(self._open_off_numpad)
        row_ship.addWidget(btn_pad)
        vbox.addLayout(row_ship)

        row_stage = QtWidgets.QHBoxLayout()
        row_stage.addWidget(QtWidgets.QLabel("阶段："))
        self.btn_off_before = QtWidgets.QPushButton("空舱配准")
        self.btn_off_after = QtWidgets.QPushButton("装砂并算 TIN 体积")
        self.btn_off_before.clicked.connect(lambda: self._set_off_stage("before"))
        self.btn_off_after.clicked.connect(lambda: self._set_off_stage("after"))
        row_stage.addWidget(self.btn_off_before, 1)
        row_stage.addWidget(self.btn_off_after, 1)
        vbox.addLayout(row_stage)
        self._set_off_stage("before")

        row_dir = QtWidgets.QHBoxLayout()
        row_dir.addWidget(QtWidgets.QLabel("目录："))
        self.lbl_off_dir = QtWidgets.QLabel("未选择 PCD 目录")
        self.lbl_off_dir.setStyleSheet(
            "background-color: #f1f5f8; border: 1px solid #c5d5df; border-radius: 6px; padding: 12px; font-size: 18px;"
        )
        row_dir.addWidget(self.lbl_off_dir, 1)
        btn_dir = QtWidgets.QPushButton("选择目录")
        btn_dir.setObjectName("NavBtn")
        btn_dir.clicked.connect(self._choose_off_dir)
        row_dir.addWidget(btn_dir)
        vbox.addLayout(row_dir)

        vbox.addStretch(1)
        btn_run = QtWidgets.QPushButton("开始离线计算")
        btn_run.setObjectName("PrimaryBtn")
        btn_run.clicked.connect(self._run_offline)
        vbox.addWidget(btn_run)
        self._add_page("offline", page)

    def _set_off_stage(self, stage: str) -> None:
        self.off_stage = stage
        self.btn_off_before.setObjectName("PrimaryBtn" if stage == "before" else "NavBtn")
        self.btn_off_after.setObjectName("PrimaryBtn" if stage == "after" else "NavBtn")
        self.btn_off_before.style().unpolish(self.btn_off_before)
        self.btn_off_before.style().polish(self.btn_off_before)
        self.btn_off_after.style().unpolish(self.btn_off_after)
        self.btn_off_after.style().polish(self.btn_off_after)

    def open_offline_page(self) -> None:
        if self.ship_value:
            self.off_ship = self.ship_value
            self.lbl_off_ship.setText(f"船号：{self.off_ship}")
        self.show_page("offline", "离线计算")

    def _open_off_numpad(self) -> None:
        dlg = NumericKeypadDialog(self, self.off_ship)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self.off_ship = dlg.value.strip()
            self.lbl_off_ship.setText(f"船号：{self.off_ship}" if self.off_ship else "点击右侧输入船号")

    def _choose_off_dir(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择包含 PCD 的目录", str(PROJECT_ROOT), QtWidgets.QFileDialog.DontUseNativeDialog
        )
        if chosen:
            self.off_dir = chosen
            self.lbl_off_dir.setText(chosen)

    def _run_offline(self) -> None:
        if not self.off_ship or not self.off_dir:
            self.show_notice("信息不完整", "请先输入船号并选择 PCD 目录。")
            return
        self.store.load()
        if self.off_stage == "after" and self.store.latest_successful(self.off_ship, "before") is None:
            self.show_notice("缺少空舱基准", f"船号 {self.off_ship} 尚未建立空舱配准基准。")
            return
        hole_scan_enabled: bool | None = None
        if self.off_stage == "before":
            hole_scan_enabled = self._ask_hole_scan()
            if hole_scan_enabled is None:
                return
        self._start_compute_worker(
            self.off_ship, self.off_stage, self.off_dir, "", hole_scan_enabled=hole_scan_enabled
        )

    # ====================================================================
    # 独立纯净子进程调用 conda Lidar 执行 v4.2 算法
    # ====================================================================
    def _resolve_conda_python(self) -> str:
        env_py = os.environ.get("GEOSCAN_CONDA_PYTHON", "").strip()
        if env_py and Path(env_py).is_file():
            return env_py
        if Path(DEFAULT_CONDA_PYTHON).is_file():
            return DEFAULT_CONDA_PYTHON
        return sys.executable

    def _start_compute_worker(
        self,
        ship_id: str,
        stage: str,
        pcd_dir: str,
        task_dir: str,
        hole_scan_enabled: bool | None = None,
    ) -> None:
        if self._computing:
            self.show_notice("正在计算", "已有计算任务正在运行，请等待完成。")
            return
        self._computing = True
        conda_py = self._resolve_conda_python()
        self.report.action(
            f"启动 v4.2 算法子进程: py={conda_py}, ship={ship_id}, stage={stage}, dir={pcd_dir}"
        )
        self.lbl_comp_title.setText("正在执行空舱配准…" if stage == "before" else "正在计算 TIN 体积…")
        self.lbl_comp_step.setText("第 1 步：多站点云配准与校验中…")
        self.show_page("computing", "计算中")

        def worker() -> None:
            tmp_fd, tmp_json = tempfile.mkstemp(prefix="vmeasure_res_", suffix=".json")
            os.close(tmp_fd)
            res_path = Path(tmp_json)
            cmd = [
                conda_py,
                "-u",
                str(PROJECT_ROOT / "compute_worker.py"),
                "--ship-id", ship_id,
                "--stage", stage,
                "--pcd-dir", pcd_dir,
                "--task-dir", task_dir,
                "--result-json", str(res_path),
            ]
            if stage == "before" and hole_scan_enabled is not None:
                cmd.extend(["--hole-scan-enabled", "yes" if hole_scan_enabled else "no"])
            # 剥离 ROS 的 PYTHONPATH / LD_LIBRARY_PATH / QT_API，并强制无头绘图后端，保证 conda Open3D 与 Matplotlib 纯净运行
            clean_env = dict(os.environ)
            clean_env.pop("PYTHONPATH", None)
            clean_env.pop("LD_LIBRARY_PATH", None)
            clean_env.pop("QT_API", None)
            clean_env["MPLBACKEND"] = "Agg"
            clean_env["PYTHONIOENCODING"] = "utf-8"
            clean_env["OMP_NUM_THREADS"] = clean_env.get("OMP_NUM_THREADS", "4")

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    env=clean_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.report.raw_output("ALGO", line)
                    stripped = line.strip()
                    if stripped.startswith(("===", "[多点位配准]", "隔板洞口", "Estimated Volume")):
                        self.signals.compute_progress.emit(stripped[:120])
                proc.wait()
                if res_path.is_file() and res_path.stat().st_size > 0:
                    payload = json.loads(res_path.read_text(encoding="utf-8"))
                else:
                    payload = {"ok": False, "stage": stage, "error": f"计算进程退出码 {proc.returncode}"}
            except Exception as exc:
                self.report.exception("调用 compute_worker 失败", exc)
                payload = {"ok": False, "stage": stage, "error": str(exc)}
            finally:
                try:
                    res_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self.signals.compute_done.emit(payload)

        threading.Thread(target=worker, name="v42_compute", daemon=True).start()

    def _on_compute_done(self, data: dict[str, Any]) -> None:
        self._computing = False
        self.store.load()
        if not data.get("ok"):
            self.lbl_res_big.setObjectName("BigResultErr")
            self.lbl_res_big.setText("计算失败")
            self.lbl_res_detail.setText(
                f"原因：{data.get('error', '')}\n\n详尽报告：{self.report.latest_path}"
            )
            self.lbl_res_big.style().unpolish(self.lbl_res_big)
            self.lbl_res_big.style().polish(self.lbl_res_big)
            self.show_page("result", "处理失败")
            return

        if data.get("stage") == "before":
            rec = data.get("record") or {}
            merged, total, failed_names, is_partial = summarize_merge_status(rec)
            hole = rec.get("hole_volume") or {}
            if hole.get("enabled") is False:
                hole_line = "隔板洞口：0 个（已跳过扫描，洞口体积 0.00 m³）\n"
            elif hole:
                hole_line = (
                    f"隔板洞口：{int(hole.get('kept_hole_count', 0))} 个"
                    f"（洞口体积 {float(hole.get('total_volume_m3', 0.0)):.2f} m³）\n"
                )
            else:
                hole_line = ""
            self.report.log(
                "RESULT",
                f"空舱配准结束: ship={rec.get('ship_id')} merged={merged}/{total} "
                f"partial={is_partial} failed={failed_names} hole_status={hole.get('status')}",
            )
            if is_partial and total > 0:
                failed_str = "、".join(failed_names) if failed_names else "部分站点"
                self.lbl_res_big.setObjectName("BigResultWarn")
                self.lbl_res_big.setText(f"部分配准：已合并 {merged} / {total} 站")
                self.lbl_res_detail.setText(
                    f"船号：{rec.get('ship_id', '')}   |   采集时间：{rec.get('collection_time', '')}\n"
                    f"{hole_line}"
                    f"未拼上站点：{failed_str}（未通过几何验证，当前基准仅含已合并站点）\n"
                    f"建议：若船舱存在缺角，请返回重采（单站原地缓转，保持各站重叠且避免扫入大量岸边远景）"
                )
                page_title = "部分配准提示"
            else:
                merge_tag = f"（已合并 {merged} / {total} 站）" if total > 0 else ""
                merge_line = f"合并站点：已全部合并 {merged} / {total} 站\n" if total > 0 else ""
                self.lbl_res_big.setObjectName("BigResultOk")
                self.lbl_res_big.setText(f"空舱配准完成 ✓{merge_tag}")
                self.lbl_res_detail.setText(
                    f"船号：{rec.get('ship_id', '')}\n"
                    f"{merge_line}"
                    f"{hole_line}"
                    f"采集时间：{rec.get('collection_time', '')}\n"
                    f"结果已保存至本机 records/ 目录"
                )
                page_title = "测量完成"
        else:
            after_rec = data.get("record") or {}
            vol = data.get("volume") or {}
            ship_id = str(vol.get("ship_id") or after_rec.get("ship_id") or "")
            val = float(vol.get("volume_m3", 0.0))
            tin_val = float(vol.get("tin_volume_m3", val))
            hole_val = float(vol.get("hole_volume_m3", 0.0))
            a_merged, a_total, a_failed, a_partial = summarize_merge_status(after_rec)
            before_rec = self.store.latest_successful(ship_id, "before") if ship_id else None
            b_merged, b_total, b_failed, b_partial = summarize_merge_status(before_rec)
            self.report.log(
                "RESULT",
                f"TIN 体积完成: ship={ship_id} volume={val:.4f} m³ "
                f"after_merged={a_merged}/{a_total} before_merged={b_merged}/{b_total}",
            )
            b_desc = f"{b_merged}/{b_total} 站" if b_total > 0 else "已关联"
            a_desc = f"{a_merged}/{a_total} 站" if a_total > 0 else "已完成"
            if a_partial or b_partial:
                warn_parts: list[str] = []
                if a_partial:
                    af = "、".join(a_failed) if a_failed else "部分站点"
                    warn_parts.append(f"装砂未拼上：{af}")
                if b_partial:
                    bf = "、".join(b_failed) if b_failed else "部分站点"
                    warn_parts.append(f"空舱未拼上：{bf}")
                self.lbl_res_big.setObjectName("BigResultWarn")
                self.lbl_res_big.setText(f"总体积：{val:.2f} m³")
                self.lbl_res_detail.setText(
                    f"船号：{ship_id}   |   采集时间：{vol.get('collection_time', '')}\n"
                    f"站点合并：装砂 {a_desc}  |  空舱基准 {b_desc}\n"
                    f"TIN：{tin_val:.2f} m³  +  洞口：{hole_val:.2f} m³\n"
                    f"注意：{'；'.join(warn_parts)}（请核查点云是否覆盖全舱）"
                )
                page_title = "测量完成（部分站合并）"
            else:
                self.lbl_res_big.setObjectName("BigResultOk")
                self.lbl_res_big.setText(f"总体积：{val:.2f} m³")
                self.lbl_res_detail.setText(
                    f"船号：{ship_id}\n"
                    f"站点合并：装砂 {a_desc}  |  空舱基准 {b_desc}\n"
                    f"TIN：{tin_val:.2f} m³  +  洞口：{hole_val:.2f} m³\n"
                    f"采集时间：{vol.get('collection_time', '')}\n"
                    f"记录已保存至本机 records/ 目录"
                )
                page_title = "测量完成"
        self.lbl_res_big.style().unpolish(self.lbl_res_big)
        self.lbl_res_big.style().polish(self.lbl_res_big)
        self.show_page("result", page_title)

    # ====================================================================
    # 心跳监控、返回与强制退出
    # ====================================================================
    def _start_heartbeat_thread(self) -> None:
        def loop() -> None:
            while self._running:
                snap = self.bridge.heartbeat()
                self._last_snapshot = snap
                self.signals.heartbeat.emit(snap)
                time.sleep(1.5)

        threading.Thread(target=loop, name="hb_poll", daemon=True).start()

    def _apply_snapshot(self, snap: DeviceSnapshot) -> None:
        if not snap.online:
            self.lbl_dot.setStyleSheet("color: #b83232; font-size: 22px;")
            self.lbl_dev_status.setText("雷达离线")
            return
        disk = f" 余{snap.disk_free_gb:.0f}G" if snap.disk_free_gb is not None else ""
        if snap.needs_recovery:
            self.lbl_dot.setStyleSheet("color: #c85a17; font-size: 22px;")
            self.lbl_dev_status.setText(f"需复位{disk}")
        elif snap.is_running:
            self.lbl_dot.setStyleSheet("color: #176b8a; font-size: 22px;")
            self.lbl_dev_status.setText(f"扫描中 {snap.lidar_hz:.0f}Hz")
        elif snap.is_saving:
            self.lbl_dot.setStyleSheet("color: #b45309; font-size: 22px;")
            self.lbl_dev_status.setText("保存点云中")
        else:
            self.lbl_dot.setStyleSheet("color: #1e7e4f; font-size: 22px;")
            self.lbl_dev_status.setText(f"在线空闲{disk}")

    def reset_device(self) -> None:
        self.report.action("点击【复位雷达】")
        dlg = TouchDialog(
            self,
            "确认复位雷达",
            "将中止当前未完成的雷达扫描任务并清理运行缓存，恢复空闲状态。",
            [("取消", "NavBtn", 0), ("确认复位", "DangerBtn", 1)],
        )
        if dlg.exec_() != QtWidgets.QDialog.Accepted or dlg.result_code != 1:
            return
        self.cap_scanning = False
        self.cap_busy = False

        def worker() -> None:
            msg = self.bridge.abort_and_clean()
            self.signals.reset_done.emit(msg)

        threading.Thread(target=worker, name="reset_dev", daemon=True).start()

    def back_to_home(self) -> None:
        if self.cap_scanning or self.cap_busy:
            dlg = TouchDialog(
                self,
                "确认返回首页",
                "当前正在扫描中，返回首页将中止本站扫描，确定返回吗？",
                [("继续扫描", "NavBtn", 0), ("中止并返回", "DangerBtn", 1)],
            )
            if dlg.exec_() != QtWidgets.QDialog.Accepted or dlg.result_code != 1:
                return
            self.cap_scanning = False
            self.cap_busy = False
            threading.Thread(target=self.bridge.abort_and_clean, daemon=True).start()
        self.show_page("home", APP_TITLE)

    def show_notice(self, title: str, message: str) -> None:
        dlg = TouchDialog(self, title, message, [("关闭", "PrimaryBtn", 1)])
        dlg.exec_()

    def prompt_exit(self) -> None:
        self.report.action("打开退出/强制退出弹窗")
        busy = self._computing or self.cap_scanning or self.cap_busy
        if busy:
            dlg = TouchDialog(
                self,
                "当前有任务正在运行",
                "系统正在扫描或计算中。建议等待完成；若遇到异常可点击【强制退出】立即返回桌面。",
                [("继续运行", "NavBtn", 0), ("强制退出", "DangerBtn", 2)],
            )
        else:
            dlg = TouchDialog(
                self,
                "退出系统",
                "退出后将解除全屏锁定并返回 Ubuntu 桌面。",
                [("取消", "NavBtn", 0), ("确认退出", "PrimaryBtn", 1)],
            )
        if dlg.exec_() == QtWidgets.QDialog.Accepted and dlg.result_code in (1, 2):
            self.force_exit_now()

    def force_exit_now(self) -> None:
        self.report.action("执行退出/强制退出")
        self._running = False
        try:
            self.rviz_view.shutdown()
        except Exception:
            pass
        if self.cap_scanning or self.cap_busy:
            try:
                threading.Thread(target=self.bridge.abort_and_clean, daemon=True).start()
                time.sleep(0.25)
            except Exception:
                pass
        self.report.close("用户退出")
        QtWidgets.QApplication.quit()
        os._exit(0)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        event.ignore()
        self.prompt_exit()


def launch() -> None:
    report = RuntimeReport(PROJECT_ROOT)
    try:
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
        app = QtWidgets.QApplication(sys.argv)
        font_family = select_qt_chinese_font(app, report)
        app.setStyleSheet(build_stylesheet(font_family))

        win = MainWindow(report)
        if platform.system() == "Windows":
            win.showMaximized()
        else:
            win.showFullScreen()
        rc = app.exec_()
        report.close(f"正常退出 ({rc})")
    except Exception as exc:
        report.exception("PyQt5 主程序未捕获异常", exc)
        report.close("异常退出")
        raise


if __name__ == "__main__":
    launch()

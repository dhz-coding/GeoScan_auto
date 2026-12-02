"""采砂船采砂体积测量系统桌面入口（优先使用 PyQt5 矢量字体触控前端）。"""

from __future__ import annotations


def main() -> None:
    try:
        from qt_app import launch as launch_qt
    except ImportError:
        from gui_app import launch as launch_tk
        launch_tk()
        return
    launch_qt()


if __name__ == "__main__":
    main()

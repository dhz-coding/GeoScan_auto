# GeoScan_auto 采砂船激光雷达体积测量系统

本项目基于 `lidar_v-measure_v4` 重构，面向 **GeoScan x86 机载触控屏**，**零修改 GeoScan 底层库与 `v4` 核心算法**，实现「手持定点左右上下扫描 → 边采集边配准 → 一键直出 TIN 泥沙体积」的傻瓜式作业流程。

## 核心特点

- **零底层改动**：GeoScan 侧仅通过本机 HTTP 任务中心（`http://127.0.0.1:9017/api`）调用 `Start_Task(quick)` / `End_Task` / `Task_Manager_Heartbeat` / `Abort_Task`；`v4` 所有配准、洞口识别、裁剪、补洞与 TIN 算法文件原封不动。
- **边采集边配准**：每站手持摆动扫 8~15 秒，点「结束本站」落盘 `station_XX.pcd` 后立即进入后台单线程增量配准；工人走去下一站的同时后台完成拼合，重叠不足当场弹窗提醒重采，绝不返工。
- **大字体触控界面**：专为机载屏幕放大字体和按钮，实时显示 GeoScan 在线状态、雷达频率、剩余磁盘、站点配准表和 2D 俯视拼图预览。
- **直接显示 TIN 体积**：装沙后采完点「完成采集并计算 TIN 体积」，自动匹配该船最新空舱基准，大字报出 `TIN 体积 (m³)`，结果保存在本机 `records/` 目录随时查看。

## 新增与改造文件

| 文件 | 职责 |
| :--- | :--- |
| `geoscan_bridge.py` | 封装 GeoScan 本机 `9017` HTTP 接口、心跳检测、单站启停与临时工程清理 |
| `incremental_session.py` | 复用 `registration_multiview.attempt_pair_registration` 实现边采边配准、失败不污染、支持重采/撤销 |
| `gui_app.py` | 大字体触控主界面（空船建档、满载测方、实时俯视拼图、历史记录、离线目录导入） |
| `gui_config.yaml` | 新增 `geoscan:` 配置段，原有配准与体积参数保持不变 |
| `start_geoscan_auto.sh` / `install_desktop_icon.sh` | GeoScan Ubuntu 桌面大图标一键安装与启动脚本 |

## 在 GeoScan x86 设备上部署

1. 将整个 `GeoScan_auto` 目录拷贝到 GeoScan 设备（例如 `/home/handsfree/GeoScan_auto`）。
2. 确保 Python 依赖已安装（`open3d`、`numpy`、`scipy`、`pyyaml`、`python3-tk`）。
3. 安装桌面图标：
   ```bash
   cd /home/handsfree/GeoScan_auto
   bash install_desktop_icon.sh
   ```
4. 如希望开机直接进入 Ubuntu 桌面点图标，在 `geoscan_client/geoscan_desktop_ui.yaml` 中将 `boot_into_app` 改为 `false`。
5. 双击桌面 **「采砂船体积测量」** 图标即可开始作业。

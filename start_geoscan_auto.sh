#!/usr/bin/env bash
# 采砂船采砂体积测量系统启动脚本（PyQt5 全屏触控前端 + conda Lidar 算法后端）
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 1. 加载 GeoScan ROS 环境（供系统 /usr/bin/python3 直接使用 PyQt5 与内嵌 3D RViz）
if [[ -f "/home/handsfree/GeoScan/run_command/env.sh" ]]; then
  # shellcheck disable=SC1091
  source "/home/handsfree/GeoScan/run_command/env.sh" >/dev/null 2>&1 || true
fi

# 2. 指定算法计算子进程使用的 conda Lidar Python（含 Open3D / SciPy）
export GEOSCAN_CONDA_PYTHON="${GEOSCAN_CONDA_PYTHON:-/home/handsfree/miniconda3/envs/Lidar/bin/python}"

# 3. 简体中文环境 + 彻底禁止连接系统 IBus（根治系统 26 键小键盘弹出）
export LANG=zh_CN.UTF-8
export LC_ALL=zh_CN.UTF-8
export LC_CTYPE=zh_CN.UTF-8
export QT_IM_MODULE="compose"
export XMODIFIERS="@im=none"
export GTK_IM_MODULE="none"

# 4. 限制算法子进程 OpenMP 线程数
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

# 5. 使用系统 /usr/bin/python3 启动 PyQt5 前端（自带 FreeType 矢量中文字体与 ROS RViz 绑定）
if /usr/bin/python3 -c "import PyQt5" >/dev/null 2>&1; then
  exec /usr/bin/python3 -B "${SCRIPT_DIR}/main.py"
elif [[ -x "${GEOSCAN_CONDA_PYTHON}" ]]; then
  exec "${GEOSCAN_CONDA_PYTHON}" -B "${SCRIPT_DIR}/main.py"
else
  exec python3 -B "${SCRIPT_DIR}/main.py"
fi

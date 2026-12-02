#!/usr/bin/env bash
# 在 GeoScan Ubuntu 桌面上安装“采砂船采砂体积测量系统”桌面大图标
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="${HOME}/Desktop"
DESKTOP_FILE="${DESKTOP_DIR}/GeoScan_Auto_Measure.desktop"

chmod +x "${SCRIPT_DIR}/start_geoscan_auto.sh"
mkdir -p "${DESKTOP_DIR}"

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Type=Application
Name=采砂船采砂体积测量系统
Comment=GeoScan 采砂船采砂体积测量系统（实时3D预览与TIN体积测量）
Exec=${SCRIPT_DIR}/start_geoscan_auto.sh
Icon=utilities-system-monitor
Terminal=false
Categories=Utility;Science;
StartupNotify=true
EOF

chmod +x "${DESKTOP_FILE}"
if command -v gio >/dev/null 2>&1; then
  gio set "${DESKTOP_FILE}" metadata::trusted true 2>/dev/null || true
fi

echo "桌面图标已更新：${DESKTOP_FILE}"

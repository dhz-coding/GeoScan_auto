#!/usr/bin/env bash
# GeoScan_auto 一键环境修复脚本（自动安装简体中文字体 + wmctrl 窗口管理 + 更新桌面图标）
# 用法：bash /home/handsfree/GeoScan_auto/setup_geoscan_auto.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/4 安装简体中文字体 (fonts-wqy-microhei) 与窗口管理工具 (wmctrl) ==="
sudo apt-get update
sudo apt-get install -y fonts-wqy-microhei fonts-wqy-zenhei wmctrl

echo "=== 2/4 写入简体中文 fontconfig 优先规则（彻底解决 conda Tk 方块乱码） ==="
mkdir -p "${HOME}/.config/fontconfig/conf.d"
cat > "${HOME}/.config/fontconfig/conf.d/99-geoscan-auto-zh.conf" <<'EOF'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <alias>
    <family>sans-serif</family>
    <prefer>
      <family>WenQuanYi Micro Hei</family>
      <family>WenQuanYi Zen Hei</family>
      <family>Noto Sans CJK SC</family>
    </prefer>
  </alias>
  <alias>
    <family>Noto Sans CJK SC</family>
    <prefer>
      <family>WenQuanYi Micro Hei</family>
    </prefer>
  </alias>
</fontconfig>
EOF
fc-cache -fv >/dev/null 2>&1 || true

echo "=== 3/4 验证简体中文字体是否已就绪 ==="
fc-list :lang=zh-cn family | grep -i "WenQuanYi" | head -n 5 || true

echo "=== 4/4 设置执行权限并更新桌面图标 ==="
chmod +x "${SCRIPT_DIR}/start_geoscan_auto.sh" "${SCRIPT_DIR}/install_desktop_icon.sh" "${SCRIPT_DIR}/setup_geoscan_auto.sh"
bash "${SCRIPT_DIR}/install_desktop_icon.sh"

echo ""
echo "全部完成！请直接双击桌面【采砂船采砂体积测量系统】图标启动。"

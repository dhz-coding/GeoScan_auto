"""GeoScan 本机 HTTP 任务中心桥接层（零底层修改，带详尽调试日志）。

通过 GeoScan 3.0 task_manager_node (默认 http://127.0.0.1:9017/api)
控制单站手持扫描的启停、状态查询、异常复位，并将落盘的 geoscan_map.pcd
自动归档到当前采砂船任务目录，不修改 GeoScan 任何源码或驱动。
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


class GeoScanBridgeError(RuntimeError):
    """GeoScan 控制接口或落盘校验失败异常。"""


@dataclass
class DeviceSnapshot:
    online: bool = False
    statuses: list[str] = field(default_factory=list)
    save_phase: str = ""
    project_active: bool = False
    current_project_path: str = ""
    lidar_online: bool = False
    lidar_hz: float = 0.0
    disk_free_gb: float | None = None
    message: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_idle(self) -> bool:
        return self.online and "idle" in self.statuses and not self.project_active

    @property
    def is_running(self) -> bool:
        return self.online and "task_running" in self.statuses

    @property
    def is_saving(self) -> bool:
        return self.online and ("map_saving" in self.statuses or "task_ending" in self.statuses)

    @property
    def needs_recovery(self) -> bool:
        return self.online and (
            "recovery_required" in self.statuses
            or "error" in self.statuses
            or "failed" in self.statuses
        )


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if result == result else default
    except (TypeError, ValueError):
        return default


def _extract_disk_free_gb(system_status: dict[str, Any]) -> float | None:
    disk = system_status.get("disk")
    if not isinstance(disk, dict):
        return None
    for key in ("free_gb", "available_gb", "avail_gb"):
        if key in disk and disk[key] is not None:
            return _safe_float(disk[key], 0.0)
    return None


def _extract_lidar_state(sensors: Any) -> tuple[bool, float]:
    if not isinstance(sensors, list):
        return False, 0.0
    for sensor in sensors:
        if not isinstance(sensor, dict):
            continue
        name = str(sensor.get("name", "")).lower()
        if "lidar" not in name and "livox" not in name:
            continue
        online = bool(sensor.get("online", False))
        max_hz = 0.0
        for topic in sensor.get("topics") or []:
            if isinstance(topic, dict):
                max_hz = max(max_hz, _safe_float(topic.get("current_hz"), 0.0))
        return online, max_hz
    return False, 0.0


class GeoScanBridge:
    """GeoScan 9017 REST API 客户端（仅使用 Python 标准库）。"""

    def __init__(self, config: dict[str, Any] | None = None, report: Any = None):
        cfg = dict(config or {})
        self.report = report
        self.host = str(cfg.get("host", "127.0.0.1")).strip() or "127.0.0.1"
        self.port = int(cfg.get("port", 9017))
        self.api_prefix = str(cfg.get("api_prefix", "/api")).rstrip("/") or "/api"
        self.slam_mode = str(cfg.get("slam_mode", "quick"))
        self.slam_scene = str(cfg.get("slam_scene", "outdoor"))
        self.use_loop = bool(cfg.get("use_loop", False))
        self.record_data = bool(cfg.get("record_data", False))
        self.open_rviz = bool(cfg.get("open_rviz", True))
        self.open_video_stream_server = bool(cfg.get("open_video_stream_server", False))
        self.min_scan_seconds = max(1, int(cfg.get("min_scan_seconds", 8)))
        self.station_cooldown_sec = max(0.0, float(cfg.get("station_cooldown_sec", 3.0)))
        self.heartbeat_timeout_sec = float(cfg.get("heartbeat_timeout_sec", 3.0))
        self.start_timeout_sec = float(cfg.get("start_timeout_sec", 120.0))
        self.end_timeout_sec = float(cfg.get("end_timeout_sec", 150.0))
        self.cleanup_temp_project = bool(cfg.get("cleanup_temp_project", True))
        self.user_data_root = str(
            cfg.get("user_data_root", "/home/handsfree/GeoScan_Data/user_data")
        )
        self._active_project_path: str = ""
        self._last_hb_signature: tuple[Any, ...] | None = None
        self._last_task_end_mono: float = 0.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}{self.api_prefix}"

    def _log_http(self, message: str, detail: Any = None, is_error: bool = False) -> None:
        if self.report is not None:
            self.report.http(message, detail, is_error=is_error)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 15.0,
        quiet: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if not quiet:
            self._log_http(f"--> {method} {url} (timeout={timeout}s)", payload)

        started = time.perf_counter()
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        # 本机 127.0.0.1 禁用代理，避免环境变量 http_proxy 导致连接失败
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        status_code = 0
        try:
            with opener.open(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            body = exc.read().decode("utf-8", errors="replace")
            if not quiet:
                self._log_http(
                    f"<-- HTTP {exc.code} {url} ({elapsed_ms:.0f}ms)",
                    body[:1000],
                    is_error=True,
                )
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
            raise GeoScanBridgeError(f"GeoScan HTTP {exc.code}: {body or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if not quiet:
                self._log_http(
                    f"<-- 连接失败 {url} ({elapsed_ms:.0f}ms): {exc}",
                    is_error=True,
                )
            raise GeoScanBridgeError(f"无法连接 GeoScan 任务中心 ({self.base_url}): {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            self._log_http(
                f"<-- 非 JSON 响应 {url} ({elapsed_ms:.0f}ms)",
                raw_text[:500],
                is_error=True,
            )
            raise GeoScanBridgeError(f"GeoScan 返回非 JSON 数据: {raw_text[:200]}") from exc
        if not isinstance(parsed, dict):
            raise GeoScanBridgeError("GeoScan 返回格式异常")
        if not quiet:
            self._log_http(f"<-- HTTP {status_code} {url} ({elapsed_ms:.0f}ms)", parsed)
        return parsed

    @staticmethod
    def _extract_feedback(response: dict[str, Any]) -> tuple[bool, str]:
        candidates = [
            response.get("command_feedback"),
            (response.get("task_manager_status") or {}).get("command_feedback")
            if isinstance(response.get("task_manager_status"), dict)
            else None,
            response.get("data"),
        ]
        for fb in candidates:
            if isinstance(fb, dict) and "success" in fb:
                return bool(fb.get("success", False)), str(fb.get("message", ""))
        if "success" in response:
            return bool(response.get("success", False)), str(response.get("message", ""))
        return False, f"未收到有效指令反馈: {json.dumps(response, ensure_ascii=False)[:200]}"

    def heartbeat(self) -> DeviceSnapshot:
        """查询 GeoScan 心跳与硬件状态（仅状态变化或出错时写入调试报告）。"""
        try:
            body = self._request_json(
                "GET",
                "commands/Task_Manager_Heartbeat",
                timeout=self.heartbeat_timeout_sec,
                quiet=True,
            )
        except GeoScanBridgeError as exc:
            snap = DeviceSnapshot(online=False, message=str(exc))
            sig = ("offline", str(exc))
            if sig != self._last_hb_signature:
                self._last_hb_signature = sig
                self._log_http(f"心跳离线: {exc}", is_error=True)
            return snap

        tm_status = body.get("task_manager_status")
        if not isinstance(tm_status, dict):
            tm_status = body
        alive = bool(body.get("task_manager_alive") or tm_status.get("task_manager_alive"))
        statuses = [str(s) for s in (tm_status.get("current_status") or [])]
        project = tm_status.get("current_project_info") or {}
        save_op = tm_status.get("save_operation") or {}
        hw = body.get("hardware_status") or {}
        system_status = hw.get("system_status") or {}
        lidar_online, lidar_hz = _extract_lidar_state(hw.get("sensors"))
        disk_free_gb = _extract_disk_free_gb(system_status)

        snap = DeviceSnapshot(
            online=alive,
            statuses=statuses,
            save_phase=str(save_op.get("phase", "")),
            project_active=bool(project.get("active", False)),
            current_project_path=str(project.get("current_project_path", "")),
            lidar_online=lidar_online,
            lidar_hz=lidar_hz,
            disk_free_gb=disk_free_gb,
            message="在线" if alive else "任务中心未就绪",
            raw=body,
        )
        sig = (snap.online, tuple(snap.statuses), snap.save_phase, snap.project_active, snap.lidar_online)
        if sig != self._last_hb_signature:
            self._last_hb_signature = sig
            self._log_http(
                f"心跳状态变化: online={snap.online} statuses={snap.statuses} "
                f"phase={snap.save_phase!r} lidar_hz={snap.lidar_hz:.1f} disk_gb={snap.disk_free_gb}"
            )
        return snap

    @staticmethod
    def make_station_project_name(ship_id: str, stage: str, station_index: int) -> str:
        safe_ship = "".join(
            ch if (ch.isalnum() or ch in "-_") else "_" for ch in ship_id.strip()
        ) or "ship"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"vmeasure_{safe_ship}_{stage}_s{station_index:02d}_{stamp}"

    def _build_start_payload(self, project_name: str) -> dict[str, str]:
        return {
            "project_name": project_name,
            "project_description": "GeoScan_auto handheld station capture",
            "slam_scene": self.slam_scene,
            "slam_mode": self.slam_mode,
            "use_loop": "true" if self.use_loop else "false",
            "record_data": "true" if self.record_data else "false",
            "open_rviz": "true" if self.open_rviz else "false",
            "open_video_stream_server": "true" if self.open_video_stream_server else "false",
        }

    def start_station(self, project_name: str) -> str:
        """启动单站 Fast_LIO2 (quick) 扫描，返回 GeoScan 工程目录路径。"""
        if self._last_task_end_mono > 0 and self.station_cooldown_sec > 0:
            elapsed = time.monotonic() - self._last_task_end_mono
            if elapsed < self.station_cooldown_sec:
                wait_s = self.station_cooldown_sec - elapsed
                if self.report is not None:
                    self.report.log("STATION", f"等待上一站驱动释放冷却 {wait_s:.2f}s 后再启动新站点")
                time.sleep(wait_s)

        hb_pre = self.heartbeat()
        if hb_pre.online and hb_pre.needs_recovery:
            if self.report is not None:
                self.report.log(
                    "STATION",
                    f"启动前检测到 GeoScan 处于异常状态 {hb_pre.statuses}，自动执行复位清理",
                )
            self.abort_and_clean()
            time.sleep(max(2.0, self.station_cooldown_sec))

        active_name = project_name
        response = self._request_json(
            "POST",
            "commands/Start_Task",
            payload=self._build_start_payload(active_name),
            timeout=self.start_timeout_sec,
        )
        ok, message = self._extract_feedback(response)
        if not ok:
            if self.report is not None:
                self.report.log(
                    "STATION",
                    f"首次 Start_Task 失败（{message}），自动复位清理后重试一次",
                )
            self.abort_and_clean()
            time.sleep(max(2.5, self.station_cooldown_sec))
            active_name = f"{project_name}_r1"
            response = self._request_json(
                "POST",
                "commands/Start_Task",
                payload=self._build_start_payload(active_name),
                timeout=self.start_timeout_sec,
            )
            ok, message = self._extract_feedback(response)
            if not ok:
                raise GeoScanBridgeError(f"启动本站扫描失败：{message}")

        project_info = response.get("current_project_info") or {}
        if not project_info and isinstance(response.get("task_manager_status"), dict):
            project_info = response["task_manager_status"].get("current_project_info") or {}
        project_path = str(project_info.get("current_project_path", "")).strip()
        if not project_path:
            hb = self.heartbeat()
            project_path = hb.current_project_path.strip()
        if not project_path:
            project_path = os.path.join(self.user_data_root, active_name)
        self._active_project_path = project_path
        if self.report is not None:
            self.report.log("STATION", f"Start_Task 成功，工程目录: {project_path}")
        return project_path

    def end_station(self, dest_pcd_path: Path, project_path: str = "") -> Path:
        """同步结束本站扫描，将落盘的 geoscan_map.pcd 复制到 dest_pcd_path。"""
        target_project = project_path or self._active_project_path
        response = self._request_json(
            "POST",
            "commands/End_Task",
            payload={},
            timeout=self.end_timeout_sec,
        )
        self._last_task_end_mono = time.monotonic()
        ok, message = self._extract_feedback(response)
        if not ok:
            raise GeoScanBridgeError(f"结束本站保存失败：{message}")

        if not target_project:
            fb = response.get("command_feedback") or {}
            data = response.get("data") or {}
            target_project = str(
                data.get("project_path")
                or fb.get("project_path")
                or self._active_project_path
                or ""
            ).strip()
        if not target_project:
            raise GeoScanBridgeError("End_Task 成功但无法确定 GeoScan 工程路径")

        src_pcd = Path(target_project) / "geoscan_map.pcd"
        if not src_pcd.is_file() or src_pcd.stat().st_size <= 0:
            raise GeoScanBridgeError(f"未找到有效的单站点云文件：{src_pcd}")

        dest_pcd_path = Path(dest_pcd_path)
        dest_pcd_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_pcd_path.with_suffix(".pcd.tmp")
        shutil.copy2(str(src_pcd), str(tmp_path))
        tmp_path.replace(dest_pcd_path)
        size_mb = dest_pcd_path.stat().st_size / (1024 * 1024)
        self._active_project_path = ""

        if self.report is not None:
            self.report.station_saved(
                f"单站点云已归档: {dest_pcd_path} ({size_mb:.2f} MB)",
                {"src_pcd": str(src_pcd), "dest_pcd": str(dest_pcd_path), "size_mb": round(size_mb, 3)},
            )

        if self.cleanup_temp_project:
            self._safe_remove_temp_project(Path(target_project))

        return dest_pcd_path

    def _safe_remove_temp_project(self, project_dir: Path) -> None:
        """只清理本程序生成的 vmeasure_* 临时单站工程，绝不误删用户其他工程。"""
        try:
            if not project_dir.is_dir() or project_dir.is_symlink():
                return
            if not project_dir.name.startswith("vmeasure_"):
                return
            shutil.rmtree(str(project_dir), ignore_errors=True)
            if self.report is not None:
                self.report.log("CLEANUP", f"已清理 GeoScan 临时工程目录: {project_dir}")
        except OSError as exc:
            if self.report is not None:
                self.report.log("CLEANUP", f"清理临时目录失败: {project_dir} ({exc})")

    def abort_and_clean(self) -> str:
        """一键中止当前异常/未完成任务并清理运行缓存，回到 idle。"""
        messages: list[str] = []
        try:
            resp = self._request_json("POST", "commands/Abort_Task", payload={}, timeout=60.0)
            _, msg = self._extract_feedback(resp)
            if msg:
                messages.append(msg)
        except GeoScanBridgeError as exc:
            messages.append(str(exc))
        self._active_project_path = ""
        try:
            resp = self._request_json("POST", "commands/Clean_Runtime", payload={}, timeout=60.0)
            _, msg = self._extract_feedback(resp)
            if msg:
                messages.append(msg)
        except GeoScanBridgeError as exc:
            messages.append(str(exc))
        self._last_task_end_mono = time.monotonic()
        return "；".join(messages) or "已发送复位指令"

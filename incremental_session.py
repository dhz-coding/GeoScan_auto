"""在线边采集边配准会话管理器（零修改底层算法）。

直接复用 registration_multiview.attempt_pair_registration 完成每站增量配准：
- 第 1 站直接作为全局基准站；
- 第 2..N 站采完落盘后立即投入后台单线程队列异步配准；
- 配准通过则拼入 global_cloud 并刷新 2D 俯视预览点；
- 配准失败则不污染 global_cloud，界面当场告警并允许重采或撤销；
- 最终输出与 v4 完全一致的 before_full.pcd / after_full.pcd 和 registration_report.json。
"""

from __future__ import annotations

import copy
import queue
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from registration_multiview import attempt_pair_registration
from v_measure import (
    maybe_downsample,
    point_cloud_copy,
    read_point_cloud,
    save_matrix,
    write_json,
    write_point_cloud,
)


def _sample_xy(pcd: Any, max_points: int = 3500) -> np.ndarray:
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    xy = pts[:, :2]
    if len(xy) > max_points:
        step = max(1, len(xy) // max_points)
        xy = xy[::step][:max_points]
    return np.asarray(xy, dtype=np.float32)


@dataclass
class StationItem:
    index: int
    pcd_path: Path
    captured_at: str
    status: str = "queued"  # queued | registering | reference | passed | failed
    fitness: float | None = None
    rmse: float | None = None
    point_count: int = 0
    transform_to_global: list[list[float]] | None = None
    preview_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    message: str = "等待后台配准"
    report: dict[str, Any] = field(default_factory=dict)


class IncrementalRegistrationSession:
    """管理单次装沙前/装沙后任务的在线边采边配准会话。"""

    def __init__(
        self,
        ship_id: str,
        stage: str,
        task_dir: Path,
        config: dict[str, Any],
        on_update: Callable[[], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ):
        if stage not in {"before", "after"}:
            raise ValueError(f"不支持的阶段：{stage}")
        self.ship_id = ship_id.strip()
        self.stage = stage
        self.task_dir = Path(task_dir)
        self.raw_dir = self.task_dir / "raw_stations"
        self.transform_dir = self.task_dir / "transforms"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.transform_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.task_dir / f"{stage}_full.pcd"
        self.log_path = self.task_dir / "registration.log"

        self.config = config
        self.params = dict(config["multi_view_registration"])
        self.merge_voxel_size = float(self.params.get("merge_voxel_size", 0.0) or 0.0)
        self.on_update = on_update
        self.on_log = on_log

        self._lock = threading.RLock()
        self.stations: list[StationItem] = []
        self._clouds_by_index: dict[int, Any] = {}
        self._global_cloud: Any = None
        self._queue: queue.Queue[int | None] = queue.Queue()
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f"inc_reg_{stage}",
            daemon=True,
        )
        self._worker.start()

    def _emit_log(self, text: str) -> None:
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(text)
        except OSError:
            pass
        if self.on_log:
            self.on_log(text)

    def _notify(self) -> None:
        if self.on_update:
            self.on_update()

    def next_station_index(self) -> int:
        with self._lock:
            return len(self.stations) + 1

    def next_station_pcd_path(self, index: int | None = None) -> Path:
        idx = index if index is not None else self.next_station_index()
        return self.raw_dir / f"station_{idx:02d}.pcd"

    def has_pending_work(self) -> bool:
        with self._lock:
            return any(s.status in {"queued", "registering"} for s in self.stations)

    def passed_stations(self) -> list[StationItem]:
        with self._lock:
            return [s for s in self.stations if s.status in {"reference", "passed"}]

    def last_station(self) -> StationItem | None:
        with self._lock:
            return self.stations[-1] if self.stations else None

    def snapshot_stations(self) -> list[StationItem]:
        with self._lock:
            return [copy.copy(s) for s in self.stations]

    def add_station(self, pcd_path: Path, replace_last: bool = False) -> StationItem:
        """提交一个刚采集完成的单站 PCD 进入后台配准队列。"""
        pcd_path = Path(pcd_path)
        with self._lock:
            if replace_last and self.stations:
                last = self.stations[-1]
                if last.status in {"queued", "registering"}:
                    raise RuntimeError("上一站正在配准中，请稍候完成后再重采")
                if last.status in {"reference", "passed"}:
                    self._remove_last_locked()
                else:
                    self.stations.pop()
                    self._clouds_by_index.pop(last.index, None)

            index = len(self.stations) + 1
            item = StationItem(
                index=index,
                pcd_path=pcd_path,
                captured_at=datetime.now().strftime("%H:%M:%S"),
                status="queued",
                message="已入队，等待后台配准…",
            )
            self.stations.append(item)
            self._queue.put(index)
        self._emit_log(f"\n[第 {index} 站] 已保存 {pcd_path.name}，进入后台增量配准队列\n")
        self._notify()
        return item

    def undo_last_station(self) -> bool:
        """撤销最后一站（若正在配准则拒绝）。"""
        with self._lock:
            if not self.stations:
                return False
            last = self.stations[-1]
            if last.status in {"queued", "registering"}:
                raise RuntimeError("最后一站正在配准中，请等待完成后再撤销")
            self._remove_last_locked()
        self._emit_log(f"\n[撤销] 已移除第 {last.index} 站\n")
        self._notify()
        return True

    def _remove_last_locked(self) -> None:
        last = self.stations.pop()
        self._clouds_by_index.pop(last.index, None)
        self._rebuild_global_cloud_locked()

    def _rebuild_global_cloud_locked(self) -> None:
        merged = None
        for item in self.stations:
            if item.status not in {"reference", "passed"}:
                continue
            cloud = self._clouds_by_index.get(item.index)
            if cloud is None:
                continue
            transformed = point_cloud_copy(cloud)
            if item.transform_to_global is not None:
                transformed.transform(np.array(item.transform_to_global, dtype=float))
            if merged is None:
                merged = transformed
            else:
                merged += transformed
        if merged is not None and self.merge_voxel_size > 0:
            merged = maybe_downsample(merged, self.merge_voxel_size)
        self._global_cloud = merged

    def _worker_loop(self) -> None:
        while True:
            station_index = self._queue.get()
            if station_index is None:
                self._queue.task_done()
                break
            try:
                self._process_station(station_index)
            finally:
                self._queue.task_done()

    def _process_station(self, station_index: int) -> None:
        with self._lock:
            item = next((s for s in self.stations if s.index == station_index), None)
            if item is None:
                return
            item.status = "registering"
            item.message = "正在配准…"
            pcd_path = item.pcd_path
            target_snapshot = (
                point_cloud_copy(self._global_cloud) if self._global_cloud is not None else None
            )
        self._notify()

        class _LogTee:
            def __init__(self, emit: Callable[[str], None]):
                self._emit = emit

            def write(self, value: str) -> int:
                self._emit(value)
                return len(value)

            def flush(self) -> None:
                pass

        started = time.perf_counter()
        tee = _LogTee(self._emit_log)
        try:
            with redirect_stdout(tee), redirect_stderr(tee):
                cloud = read_point_cloud(pcd_path)
                point_count = len(cloud.points)
                if target_snapshot is None:
                    identity = np.eye(4)
                    save_matrix(
                        identity,
                        self.transform_dir / f"{self.stage}_station_{station_index:02d}_to_global",
                    )
                    preview = _sample_xy(cloud)
                    with self._lock:
                        self._clouds_by_index[station_index] = cloud
                        self._global_cloud = point_cloud_copy(cloud)
                        item.status = "reference"
                        item.point_count = point_count
                        item.fitness = 1.0
                        item.rmse = 0.0
                        item.transform_to_global = identity.tolist()
                        item.preview_xy = preview
                        item.message = f"基准站 ({point_count:,} 点)"
                        item.report = {
                            "path": str(pcd_path),
                            "transform_to_global": identity.tolist(),
                            "role": "reference",
                        }
                else:
                    pair_name = f"{self.stage}_station_{station_index:02d}_to_global"
                    ok, total, coarse, delta, pair_report = attempt_pair_registration(
                        cloud, target_snapshot, pair_name, self.params
                    )
                    elapsed = time.perf_counter() - started
                    if ok and total is not None:
                        prefix = f"{self.stage}_station_{station_index:02d}"
                        save_matrix(coarse, self.transform_dir / f"{prefix}_fpfh_to_global")
                        save_matrix(delta, self.transform_dir / f"{prefix}_icp_delta")
                        save_matrix(total, self.transform_dir / f"{prefix}_to_global")
                        transformed = point_cloud_copy(cloud)
                        transformed.transform(total)
                        preview = _sample_xy(transformed)

                        selected = next(
                            (
                                a
                                for a in pair_report.get("attempts", [])
                                if a.get("attempt_index") == pair_report.get("selected_attempt")
                            ),
                            {},
                        )
                        final_eval = (selected.get("fixed_evaluation") or {}).get("final") or {}
                        fwd = (final_eval.get("forward") or {}).get("fitness")
                        rev = (final_eval.get("reverse") or {}).get("fitness")
                        fitness = min(v for v in (fwd, rev) if v is not None) if (fwd is not None or rev is not None) else None
                        rmse = final_eval.get("symmetric_truncated_rmse")

                        with self._lock:
                            self._clouds_by_index[station_index] = cloud
                            if self._global_cloud is None:
                                self._global_cloud = transformed
                            else:
                                self._global_cloud += transformed
                                if self.merge_voxel_size > 0:
                                    self._global_cloud = maybe_downsample(
                                        self._global_cloud, self.merge_voxel_size
                                    )
                            item.status = "passed"
                            item.point_count = point_count
                            item.fitness = float(fitness) if fitness is not None else None
                            item.rmse = float(rmse) if rmse is not None else None
                            item.transform_to_global = total.tolist()
                            item.preview_xy = preview
                            fit_text = f"重叠={fitness:.2f}" if fitness is not None else "已对齐"
                            rmse_text = f"误差={rmse:.3f}m" if rmse is not None else ""
                            item.message = f"通过 ({fit_text} {rmse_text}, {elapsed:.1f}s)".strip()
                            item.report = pair_report
                    else:
                        with self._lock:
                            item.status = "failed"
                            item.point_count = point_count
                            item.message = f"配准未通过（重叠不足，{elapsed:.1f}s），请靠近上一站重采"
                            item.report = pair_report
        except Exception as exc:
            with self._lock:
                item.status = "failed"
                item.message = f"配准出错：{type(exc).__name__}: {exc}"
        finally:
            self._notify()

    def wait_idle(self) -> None:
        self._queue.join()

    def finalize(self) -> tuple[Path, dict[str, Any]]:
        """等待所有站配准完成，输出合并点云与报告。"""
        self.wait_idle()
        with self._lock:
            passed = [s for s in self.stations if s.status in {"reference", "passed"}]
            failed = [s for s in self.stations if s.status == "failed"]
            if not passed or self._global_cloud is None:
                raise RuntimeError("没有配准成功的站点，无法生成合并点云")
            merged = point_cloud_copy(self._global_cloud)
            write_point_cloud(self.output_path, merged)
            report = {
                "mode": "online_incremental",
                "ship_id": self.ship_id,
                "stage": self.stage,
                "reference": str(passed[0].pcd_path),
                "registration_status": "complete" if not failed else "partial",
                "pipeline_success": True,
                "all_scans_registered": len(failed) == 0,
                "success_count": len(passed),
                "failed_scans": [str(s.pcd_path) for s in failed],
                "scans": [
                    {
                        "index": s.index,
                        "path": str(s.pcd_path),
                        "status": s.status,
                        "fitness": s.fitness,
                        "rmse": s.rmse,
                        "point_count": s.point_count,
                        "transform_to_global": s.transform_to_global,
                    }
                    for s in self.stations
                ],
            }
            write_json(self.task_dir / "registration_report.json", report)
        return self.output_path, report

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)

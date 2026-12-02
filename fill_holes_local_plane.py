"""船底坐标下的分级加权局部平面补洞；所有面积/半径使用物理单位。

只用输入观测点拟合，不将新补点递归加入邻域。输出点仍使用输入世界坐标。
允许边缘连通域不代表识别到了真实船舱边界；本模块没有舱界外推保证。
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree


def bottom_frame(plane_model, points):
    plane = np.asarray(plane_model, dtype=np.float64)
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError('plane_model 必须是有限的 [a, b, c, d]。')
    length = np.linalg.norm(plane[:3])
    if not np.isfinite(length) or length <= 0:
        raise ValueError('船底平面法向量不能为零。')
    normal = plane[:3] / length
    offset = plane[3] / length
    # 与现有 TIN 函数统一方向约定；法向翻转不会改变输入世界坐标。
    flipped = bool(np.mean(points @ normal + offset) < 0)
    if flipped:
        normal = -normal
        offset = -offset
    reference = np.eye(3)[np.argmin(np.abs(normal))]
    u = reference - np.dot(reference, normal) * normal
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u), normal))
    return -offset * normal, basis, flipped


def _positive(name, value, allow_zero=False):
    if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f'{name} 必须是有限的' + ('非负数。' if allow_zero else '正数。'))


def _queries_for_cells(cells, grid_size, fill_spacing, lower):
    """全局均匀补点格，按半开区间落入空格；两种间距无需整倍数关系。"""
    pieces = []
    for cell in cells:
        start = np.ceil(cell * grid_size / fill_spacing - .5 - 1e-10).astype(int)
        stop = np.ceil((cell + 1) * grid_size / fill_spacing - .5 - 1e-10).astype(int)
        if np.any(stop <= start):
            continue
        xx, yy = np.meshgrid(np.arange(start[0], stop[0]), np.arange(start[1], stop[1]), indexing='ij')
        pieces.append(lower + (np.column_stack((xx.ravel(), yy.ravel())) + .5) * fill_spacing)
    return np.concatenate(pieces) if pieces else np.empty((0, 2))


def fill_holes_local_plane(
    pcd,
    plane_model,
    grid_size=.05,
    fill_spacing=.05,
    n_min=1,
    small_hole_max_area=.2,
    medium_hole_max_area=.5,
    weight_power_small=2.,
    neighbor_radius_small=.3,
    weight_power_medium=2.,
    neighbor_radius_medium=.5,
    weight_power_large=2.,
    neighbor_radius_large=.9,
    min_component_area=.01,
    max_component_area=3.,
    min_boundary_support_ratio=.2,
    min_boundary_support_cells=5,
    reject_touching_grid_edge=False,
    min_neighbors=3,
    max_condition_number=1e5,
    clip_to_neighbor_height_range=True,
):
    """m：网格、间距、邻域半径；m²：分级和连通域面积阈值。

    分级按整个空洞的面积，沿用严格小于阈值的规则。候选格必须先通过
    面积及边界支持筛选。允许触边只取消该项拒绝，不绕过其他筛选。
    """
    for name, value in [('grid_size', grid_size), ('fill_spacing', fill_spacing),
                        ('small_hole_max_area', small_hole_max_area),
                        ('medium_hole_max_area', medium_hole_max_area),
                        ('max_component_area', max_component_area),
                        ('max_condition_number', max_condition_number)]:
        _positive(name, value)
    _positive('min_component_area', min_component_area, allow_zero=True)
    if medium_hole_max_area <= small_hole_max_area or max_component_area < min_component_area:
        raise ValueError('面积阈值顺序非法。')
    if max_condition_number <= 1:
        raise ValueError('max_condition_number 必须大于 1。')
    for name, value, minimum in [('n_min', n_min, 1), ('min_neighbors', min_neighbors, 3),
                                  ('min_boundary_support_cells', min_boundary_support_cells, 0)]:
        if not np.isfinite(value) or int(value) != value or value < minimum:
            raise ValueError(f'{name} 必须是 >= {minimum} 的整数。')
    if not np.isfinite(min_boundary_support_ratio) or not 0 <= min_boundary_support_ratio <= 1:
        raise ValueError('min_boundary_support_ratio 必须在 [0, 1] 内。')
    for name, value in [('reject_touching_grid_edge', reject_touching_grid_edge),
                        ('clip_to_neighbor_height_range', clip_to_neighbor_height_range)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} 必须是布尔值。')
    tier_parameters = {
        'small': (neighbor_radius_small, weight_power_small),
        'medium': (neighbor_radius_medium, weight_power_medium),
        'large': (neighbor_radius_large, weight_power_large),
    }
    for tier, (radius, power) in tier_parameters.items():
        _positive(f'neighbor_radius_{tier}', radius)
        _positive(f'weight_power_{tier}', power)

    raw = np.asarray(pcd.points, dtype=np.float64)
    points = raw[np.isfinite(raw).all(axis=1)]
    if len(points) < 3:
        raise ValueError('补洞至少需要 3 个有限观测点。')
    origin, basis, flipped = bottom_frame(plane_model, points)
    local = (points - origin) @ basis
    xy, heights = local[:, :2], local[:, 2]
    lower = xy.min(axis=0)
    shape = np.maximum(np.ceil(np.ptp(xy, axis=0) / grid_size).astype(int), 1)
    ij = np.clip(((xy - lower) / grid_size).astype(int), 0, shape - 1)
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, (ij[:, 0], ij[:, 1]), 1)
    occupied = counts >= n_min
    labels, total = ndimage.label(~occupied, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    objects = ndimage.find_objects(labels)
    edges = set(np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    tree = cKDTree(xy)
    additions = []
    component_reports = []
    rejected = {'area': 0, 'grid_edge': 0, 'boundary_support': 0}
    skipped = {'insufficient_neighbors': 0, 'ill_conditioned': 0, 'nonfinite_fit': 0}
    by_tier = {key: 0 for key in tier_parameters}
    candidates = clipped = hole_grids = filled_grids = 0
    for label in range(1, total + 1):
        area = float(sizes[label] * grid_size ** 2)
        if area < min_component_area - 1e-12 or area > max_component_area + 1e-12:
            rejected['area'] += 1
            continue
        touching = label in edges
        if touching and reject_touching_grid_edge:
            rejected['grid_edge'] += 1
            continue
        box = objects[label - 1]
        padded = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, int(shape[i]))) for i, s in enumerate(box))
        mask = labels[padded] == label
        boundary = ndimage.binary_dilation(mask, structure=np.ones((3, 3))) & ~mask
        support = int(np.sum(boundary & occupied[padded]))
        boundary_count = int(boundary.sum())
        ratio = support / boundary_count if boundary_count else 0.
        if boundary_count == 0 or support < min_boundary_support_cells or ratio < min_boundary_support_ratio:
            rejected['boundary_support'] += 1
            continue
        cells = np.argwhere(mask) + [s.start for s in padded]
        # Physical thresholds retain the original 20/50-cell split at 0.1 m.
        tier = 'small' if area < small_hole_max_area - 1e-12 else ('medium' if area < medium_hole_max_area - 1e-12 else 'large')
        radius, power = tier_parameters[tier]
        queries = _queries_for_cells(cells, grid_size, fill_spacing, lower)
        candidates += len(queries)
        hole_grids += len(cells)
        filled_cells = set()
        added_before = len(additions)
        for query in queries:
            ids = tree.query_ball_point(query, radius)
            if len(ids) < min_neighbors:
                skipped['insufficient_neighbors'] += 1
                continue
            delta = xy[ids] - query
            distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-6)
            weights = (distance.min() / distance) ** power
            weights /= weights.sum()
            X = np.column_stack((delta, np.ones(len(ids))))
            Xw = X * np.sqrt(weights)[:, None]
            try:
                if np.linalg.cond(Xw) > max_condition_number:
                    skipped['ill_conditioned'] += 1
                    continue
                fitted = np.linalg.lstsq(Xw, heights[ids] * np.sqrt(weights), rcond=None)[0][2]
            except np.linalg.LinAlgError:
                skipped['ill_conditioned'] += 1
                continue
            if not np.isfinite(fitted):
                skipped['nonfinite_fit'] += 1
                continue
            if clip_to_neighbor_height_range:
                limited = np.clip(fitted, heights[ids].min(), heights[ids].max())
                clipped += int(limited != fitted)
                fitted = limited
            additions.append([*query, fitted])
            filled_cells.add(tuple(np.clip(((query - lower) / grid_size).astype(int), 0, shape - 1)))
            by_tier[tier] += 1
        filled_grids += len(filled_cells)
        component_reports.append({
            'label': label, 'area_m2': area, 'cells': len(cells), 'touches_grid_edge': touching,
            'tier': tier, 'radius_m': radius, 'weight_power': power,
            'boundary_support_cells': support, 'boundary_support_ratio': ratio,
            'candidate_points': len(queries), 'filled_points': len(additions) - added_before,
            'filled_grids': len(filled_cells),
        })
    added_local = np.asarray(additions, dtype=np.float64).reshape(-1, 3)
    added_world = added_local @ basis.T + origin
    result = np.vstack((points, added_world))
    pcd_out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(result))
    report = {
        'method': 'weighted_local_plane', 'coordinate_system': 'fitted_bottom_plane',
        'plane_model': np.asarray(plane_model, dtype=float).tolist(), 'normal_flipped': flipped,
        'grid_size_m': grid_size, 'fill_spacing_m': fill_spacing,
        'small_hole_max_area_m2': small_hole_max_area, 'medium_hole_max_area_m2': medium_hole_max_area,
        'min_component_area_m2': min_component_area, 'max_component_area_m2': max_component_area,
        'reject_touching_grid_edge': reject_touching_grid_edge,
        'tier_parameters': {k: {'radius_m': v[0], 'weight_power': v[1]} for k, v in tier_parameters.items()},
        'min_neighbors': min_neighbors, 'max_condition_number': max_condition_number,
        'clip_to_neighbor_height_range': clip_to_neighbor_height_range,
        'n_min': n_min, 'min_boundary_support_ratio': min_boundary_support_ratio,
        'min_boundary_support_cells': min_boundary_support_cells,
        'input_points': len(raw), 'nonfinite_points_removed': len(raw) - len(points),
        'original_points': len(points), 'final_points': len(result), 'interpolated_points': len(additions),
        'empty_components': total, 'accepted_components': len(component_reports),
        'accepted_edge_components': sum(c['touches_grid_edge'] for c in component_reports),
        'hole_grids': hole_grids, 'filled_grids': filled_grids,
        'accepted_area_m2': hole_grids * grid_size ** 2,
        'filled_grid_support_area_m2': filled_grids * grid_size ** 2,
        'candidate_points': candidates, 'clipped_predictions': clipped,
        'filled_small': by_tier['small'], 'filled_medium': by_tier['medium'], 'filled_large': by_tier['large'],
        'rejected_components': rejected, 'skipped_predictions': skipped, 'components': component_reports,
    }
    print(f'Local-plane fill: {len(points)} -> {len(result)} points; '
          f'components={len(component_reports)}, added={len(additions)}, grid={grid_size} m, spacing={fill_spacing} m')
    return pcd_out, report


def fill_holes_file(input_path, plane_model, output_path=None, **kwargs):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    output_path = Path(output_path) if output_path else input_path.with_name(input_path.stem + '_local_plane_filled.pcd')
    pcd = o3d.io.read_point_cloud(str(input_path))
    filled, report = fill_holes_local_plane(pcd, plane_model, **kwargs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_path), filled):
        raise RuntimeError(f'点云保存失败: {output_path}')
    return filled, report, output_path


def main():
    parser = argparse.ArgumentParser(description='船底坐标下分级加权局部平面补洞')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output')
    parser.add_argument('--plane', nargs=4, type=float, required=True, metavar=('A', 'B', 'C', 'D'))
    parser.add_argument('--grid_size', type=float, default=.05)
    parser.add_argument('--fill_spacing', type=float, default=.05)
    args = parser.parse_args()
    fill_holes_file(args.input, args.plane, output_path=args.output, grid_size=args.grid_size, fill_spacing=args.fill_spacing)


if __name__ == '__main__':
    main()

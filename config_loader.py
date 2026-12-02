"""GUI/CLI 共用测量配置入口；默认只读本目录 config.yaml。"""
from copy import deepcopy
import inspect
from pathlib import Path
import warnings

import yaml
from fill_holes_local_plane import fill_holes_local_plane
from registration_b_a import align_after_to_before

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name('config.yaml')
DEFAULT_SAND_PROCESSING = {
    'denoise': {'enabled': True, 'nb_neighbors': 60, 'std_ratio': 3.5},
    'voxel': {'enabled': True, 'voxel_size': .02},
    'fill_holes': {'enabled': True, **{
        name: p.default for name, p in inspect.signature(fill_holes_local_plane).parameters.items()
        if p.default is not inspect.Parameter.empty
    }},
}
DEFAULT_VOLUME = {'max_edge': .1}


def resolve_config_path(path, config):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (Path(config['_config_dir']) / path).resolve()


def normalize_config(config, config_path=DEFAULT_CONFIG_PATH):
    """填充命令行后处理默认值，拒绝已淘汰字段，防止两套算法参数混用。"""
    if not isinstance(config, dict):
        raise ValueError('测量配置必须是 YAML 字典。')
    result = deepcopy(config)
    result['_config_dir'] = str(Path(config_path).resolve().parent)
    result['_config_path'] = str(Path(config_path).resolve())
    for name in ('multi_view_registration', 'before_after_registration', 'auto_cut', 'bottom_plane'):
        if not isinstance(result.get(name), dict):
            raise ValueError(f'缺少测量配置节或类型不正确: {name}')
    supplied = result.get('sand_processing', {})
    if not isinstance(supplied, dict):
        raise ValueError('sand_processing 必须是字典。')
    unknown = set(supplied) - set(DEFAULT_SAND_PROCESSING)
    if unknown:
        raise ValueError(f'未知 sand_processing 配置: {sorted(unknown)}')
    result['sand_processing'] = deepcopy(DEFAULT_SAND_PROCESSING)
    for section, defaults in DEFAULT_SAND_PROCESSING.items():
        values = supplied.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f'sand_processing.{section} 必须是字典。')
        unknown = set(values) - set(defaults)
        if unknown:
            raise ValueError(f'未知或旧版 sand_processing.{section} 参数: {sorted(unknown)}；请使用物理面积/半径及局部平面配置。')
        result['sand_processing'][section].update(values)
    volume = result.get('volume', {})
    if not isinstance(volume, dict) or set(volume) - set(DEFAULT_VOLUME):
        raise ValueError('volume 仅支持 max_edge。')
    result['volume'] = {**DEFAULT_VOLUME, **volume}
    ba = result['before_after_registration']
    if 'use_curvature_filter' in ba:
        warnings.warn('旧字段 use_curvature_filter 不被配准接口支持，已移除；本版本使用 v4 配准实现。', UserWarning)
        ba.pop('use_curvature_filter')
    allowed = set(inspect.signature(align_after_to_before).parameters) - {'source_after', 'target_before'}
    if set(ba) - allowed:
        raise ValueError(f'未知 before_after_registration 参数: {sorted(set(ba)-allowed)}')
    for name in ('pre_registration_crop', 'direction_guard', 'estimation', 'export_views', 'stability'):
        if name in result:
            raise ValueError(f'{name} 在本次 v4 源码中没有接入，请移除该无效配置节。')
    result.setdefault('sand_surface_input', '')
    result.setdefault('logging', {})
    result['logging'].setdefault('console_level', 'detailed')
    result['logging'].setdefault('file_name', 'v_measure_full.txt')
    result.setdefault('visualization', {})
    return result


def load_measurement_config(path=None):
    config_path = Path(path).expanduser().resolve() if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open(encoding='utf-8-sig') as stream:
        config = yaml.safe_load(stream)
    return normalize_config(config, config_path)

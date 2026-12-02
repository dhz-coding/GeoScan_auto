"""GUI 和命令行共用的泥砂处理/TIN计算，默认参数沿用命令行。"""
from contextlib import nullcontext
from pathlib import Path
import json

from config_loader import DEFAULT_CONFIG_PATH, normalize_config, resolve_config_path
from denoise_statistical import statistical_denoise_file
from voxel_downsample_centroid import voxel_downsample_file
from fill_holes_local_plane import fill_holes_file
from tin_volume_calculate import calculate_tin_volume_file


def run_sand_pipeline(sand_input, output_dir, bottom_plane, config, *, stage_context=None, on_cloud=None):
    config = normalize_config(config, config.get('_config_path', DEFAULT_CONFIG_PATH))
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    override = config.get('sand_surface_input')
    current = resolve_config_path(override, config) if override else Path(sand_input).resolve()
    if not current.is_file():
        raise FileNotFoundError(f'泥砂点云不存在: {current}')
    outputs = {}
    processing = config['sand_processing']
    fill_report = None
    def stage(key, label):
        return stage_context(key, label) if stage_context else nullcontext()
    def show(path, label):
        if on_cloud:
            on_cloud(path, label)
    with stage('05_sand_processing', '纯泥砂点云处理'):
        denoise = dict(processing['denoise'])
        if denoise.pop('enabled'):
            with stage('05_01_sand_denoise', '纯泥砂点云去噪'):
                _, _, current = statistical_denoise_file(current, output_path=output_dir/'06_sand_denoised.pcd', **denoise)
            outputs['sand_denoised'] = str(current)
            show(current, 'Step 5 - sand_denoised')
        voxel = dict(processing['voxel'])
        if voxel.pop('enabled'):
            with stage('05_02_sand_voxel', '纯泥砂点云体素下采样'):
                _, current = voxel_downsample_file(current, output_path=output_dir/'06_sand_voxel.pcd', **voxel)
            outputs['sand_voxel'] = str(current)
            show(current, 'Step 5 - sand_voxel')
        fill = dict(processing['fill_holes'])
        if fill.pop('enabled'):
            with stage('05_03_fill_holes', '泥砂表面孔洞填补'):
                _, fill_report, current = fill_holes_file(current, plane_model=bottom_plane,
                    output_path=output_dir/'06_sand_surface_final.pcd', **fill)
        outputs['sand_surface_final'] = str(current)
        show(current, 'Step 5 - sand_surface_final')
    with stage('06_tin_volume', 'TIN 体积计算'):
        mesh_path = output_dir/'07_tin_mesh.ply'
        report_path = output_dir/'07_volume_report.json'
        volume, mesh, volume_report = calculate_tin_volume_file(current, plane_model=bottom_plane,
            max_edge=config['volume']['max_edge'], mesh_output=mesh_path, report_output=report_path)
    outputs.update(tin_mesh=str(mesh_path), volume_report=str(report_path))
    parameters = {'config_path': config['_config_path'], 'sand_surface_input': str(resolve_config_path(override, config)) if override else '',
                  'bottom_plane': list(bottom_plane), 'sand_processing': processing, 'volume': config['volume']}
    (output_dir/'06_sand_parameters.json').write_text(json.dumps(parameters,ensure_ascii=False,indent=2), encoding='utf-8')
    outputs['sand_parameters'] = str(output_dir/'06_sand_parameters.json')
    return {'volume_m3': volume, 'mesh': mesh, 'volume_report': volume_report, 'fill_report': fill_report, 'outputs': outputs}

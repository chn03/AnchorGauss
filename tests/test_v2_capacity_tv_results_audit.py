"""A completed control pair must agree before a post-5000 intervention can act."""
import hashlib
import json

import yaml

from tools.audit_v2_capacity_tv_results import audit


def fixture_suite(tmp_path, c1_early_psnr=23.5):
    source, suite = tmp_path/'source', tmp_path/'suite'
    source.mkdir(); suite.mkdir()
    control_dir, c1_dir = source/'completed_V0', suite/'completed_C1'
    control_dir.mkdir(); c1_dir.mkdir()
    def log(directory, values):
        records = [dict(event='test', global_step=step, **{
            'test/psnr_3d': psnr, 'test/ssim_3d': .6, 'test/vol_mse': .004,
            'test/gaussian_count': 50000}) for step,psnr in values]
        path = directory/'train_log.jsonl'
        path.write_text('\n'.join(json.dumps(row) for row in records)+'\n', encoding='utf-8')
        return path
    source_log = log(control_dir, [(100,24.),(4800,24.15),(5200,24.1),(6400,23.8)])
    log(c1_dir, [(100,c1_early_psnr),(4800,c1_early_psnr-.01)])
    (source/'manifest.json').write_text(json.dumps(dict(experiments=[dict(
        id='source_V0',condition='V0_3dgr',scene='abdomen',views=6,seed=2027,repeat=1)])),encoding='utf-8')
    def receipt(root, ident, gpu):
        path=root/'runs'/f'{ident}_s2027'/'attempt_001/result.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(status='complete',physical_gpu=gpu)),encoding='utf-8')
    receipt(source,'source_V0','1'); receipt(suite,'C1_freeze','0')
    configs=suite/'configs'; configs.mkdir()
    for name, frozen in [('C0_native',False),('C1_freeze',True)]:
        (configs/f'{name}.yaml').write_text(yaml.safe_dump(dict(freeze_densify_after_low_res=frozen)),
                                          encoding='utf-8')
    (source/'control.yaml').write_text('seed: 2027\n',encoding='utf-8')
    experiments=[dict(condition=name,id=name,seed=2027,config=f'configs/{name}.yaml')
                 for name in ('C0_native','C1_freeze')]
    for name in ('C3_growth_full','T4_growth_edge','T5_growth_structure',
                 'C4_fixed_full','T1_fixed_uniform','T2_fixed_edge','T3_fixed_structure'):
        growth=name in ('C3_growth_full','T4_growth_edge','T5_growth_structure')
        prior='edge' if 'edge' in name else 'structure' if 'structure' in name else 'base'
        experiments.append(dict(condition=name,resume_sha256='growth' if growth else 'fixed',
                                frozen_volume_prior_sha256=prior))
    pins={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
          for path in (source/'manifest.json',source/'control.yaml',source_log)}
    (suite/'manifest.json').write_text(json.dumps(dict(kind='v2_capacity_tv',source_suite=str(source),
        seeds=[2027],fork_step=5000,external_sha256=pins,experiments=experiments)),encoding='utf-8')
    runs=[dict(condition='C0_native',status='complete',directory=str(control_dir),
               stopped_iteration=6400,initial_parameter_sha256='same'),
          dict(condition='C1_freeze',status='complete',directory=str(c1_dir),
               stopped_iteration=4800,initial_parameter_sha256='same')]
    (suite/'capacity_tv_report.json').write_text(json.dumps(dict(runs=runs)),encoding='utf-8')
    return suite,source_log,c1_dir


def test_pre_boundary_difference_blocks_density_freeze_attribution(tmp_path):
    suite,source_log,_=fixture_suite(tmp_path)
    before=hashlib.sha256(source_log.read_bytes()).hexdigest()
    result=audit(suite)
    assert result['config_differences']==['freeze_densify_after_low_res']
    assert result['same_initial_parameters'] is True
    assert result['V0']['gpu']=='1' and result['C1']['gpu']=='0'
    assert result['source_control_pins_valid'] is True
    assert result['first_through_5000_difference']['step']==100
    assert result['first_through_5000_difference']['delta_psnr_db']==-.5
    assert result['max_through_5000_absolute_psnr_gap_db']>.6
    assert result['post_5000_common_evaluations']==0
    assert result['C1_freeze_effect_identifiable'] is False
    assert all(result['fork_checks'].values())
    assert hashlib.sha256(source_log.read_bytes()).hexdigest()==before


def test_valid_pin_and_matching_prefix_still_require_post_boundary_evidence(tmp_path):
    suite,_,c1_dir=fixture_suite(tmp_path,24.)
    c1_log=c1_dir/'train_log.jsonl'
    records=[json.loads(line) for line in c1_log.read_text(encoding='utf-8').splitlines()]
    records[1]['test/psnr_3d']=24.15
    c1_log.write_text('\n'.join(json.dumps(row) for row in records)+'\n',encoding='utf-8')
    result=audit(suite)
    assert result['first_through_5000_difference'] is None
    assert result['C1_freeze_effect_identifiable'] is False
    records.append(dict(records[-1],global_step=5200))
    c1_log.write_text('\n'.join(json.dumps(row) for row in records)+'\n',encoding='utf-8')
    report_path=suite/'capacity_tv_report.json'
    report=json.loads(report_path.read_text(encoding='utf-8'))
    report['runs'][1]['stopped_iteration']=5200
    report_path.write_text(json.dumps(report),encoding='utf-8')
    assert audit(suite)['C1_freeze_effect_identifiable'] is True
    control_yaml=suite.parent/'source'/'control.yaml'
    control_yaml.write_text('seed: 123\n',encoding='utf-8')
    assert audit(suite)['source_control_pins_valid'] is False
    assert audit(suite)['C1_freeze_effect_identifiable'] is False

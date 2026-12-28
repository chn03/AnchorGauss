"""A new anatomical scene shares each fork and never silently repeats a run."""
import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import yaml

from med_guidance.frozen_volume_regularizer import validate_fixed_config
from med_guidance.growth_comparison import CONFIG_KEYS, validate_config
from tools import ablate_architecture as arch
from tools import ablate_v2 as v2
from tools import ablate_v2_transfer as transfer
from tools import ablate_v2_capacity_tv as capacity
from test_frozen_regularization import build_bundle


def chest_native():
    root=v2.resolve_baseline_root(scenes=('chest',),views=(6,))
    source=yaml.safe_load((root/'configs/chest_6.yaml').read_text(encoding='utf-8-sig'))
    return v2.make_configs(source,2027,save_images=False)['V0_3dgr']


def test_transfer_configs_preserve_v2_and_exact_shared_forks():
    native=chest_native()
    before=copy.deepcopy(native)
    configs=transfer.make_configs(native)
    assert native==before and set(configs)==set(transfer.MEASURED+transfer.WARMUPS)
    assert configs['C0_native']==native
    assert configs['C3_growth_full']['frozen_regularization_mode']=='none'
    assert configs['T4_growth_edge']['frozen_regularization_mode']=='structure'
    assert {key for key in configs['C3_growth_full'] if configs['C3_growth_full'][key]
            !=configs['T4_growth_edge'][key]}=={'frozen_regularization_mode'}
    assert all(configs['W_growth_full'].get(key)==configs['T4_growth_edge'].get(key)
               for key in CONFIG_KEYS)
    for name in ('W_growth_full','C3_growth_full','T4_growth_edge'):
        validate_config(configs[name])
    assert validate_fixed_config(configs['W_fixed'])==300000
    assert configs['W_fixed']['stop_after_step']==configs['W_growth_full']['stop_after_step']==5000
    for name,config in configs.items():
        assert config['data']=='chest' and config['num_proj']==6
        assert config['acquisition_protocol']==native['acquisition_protocol']
        assert config['projection_loss_normalization']=='voxel'
        assert config['max_iter']==15000 and not config['med_guidance']['enabled']
        assert config['early_stop_patience']==(native['early_stop_patience'] if name=='C0_native' else 0)


def test_prepare_report_and_dry_run_are_training_free(tmp_path,capsys):
    suite=tmp_path/'chest6'
    transfer.prepare(SimpleNamespace(suite=suite,scene='chest',seed=2027,
        baseline_root=None,gradient_fraction=.1))
    manifest=transfer.verify(suite)
    assert manifest['scene']=='chest' and len(manifest['experiments'])==5
    assert not any(exp.get('resume_checkpoint') or exp.get('reused_directory')
                   for exp in manifest['experiments'])
    pending=transfer.report(suite)
    assert not pending['comparisons'] and all(row['status']=='not_run' for row in pending['rows'])
    args=SimpleNamespace(suite=suite,phase='all',dry_run=True,gpus=['0','1'],
        workers_per_gpu=1,cpu_threads_per_worker=1,wandb_mode='offline',
        wandb_project='test',wandb_entity='test',retry=False)
    capsys.readouterr()
    transfer.run(args)
    output=capsys.readouterr().out
    assert 'W_growth_full' in output and 'W_fixed' in output and 'C0_native' in output
    assert 'C3/T4 continuations need both completed warmups' in output
    assert not (suite/'runs').exists()


def test_complete_growth_is_detected_even_after_its_fork_digest_is_bound(tmp_path,monkeypatch):
    native=chest_native()
    configs=transfer.make_configs(native)
    fake_root=tmp_path/'project'
    existing=fake_root/'results/earlier';(existing/'configs').mkdir(parents=True)
    old=copy.deepcopy(configs['T4_growth_edge'])
    old['shared_prior_checkpoint_sha256']='completed-fixed-checkpoint'
    (existing/'configs/T4.yaml').write_text(yaml.safe_dump(old),encoding='utf-8')
    exp=dict(id='chest_v6_T4_growth_edge',condition='T4_growth_edge',scene='chest',
             views=6,seed=2027,repeat=1,config='configs/T4.yaml')
    (existing/'manifest.json').write_text(json.dumps(dict(acquisition_protocol=v2.protocol_record(),
                                                      experiments=[exp])),encoding='utf-8')
    receipt=existing/'runs'/f'{exp["id"]}_s2027'/'attempt_001/result.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(dict(status='complete',exit_code=0)),encoding='utf-8')
    monkeypatch.setattr(transfer,'ROOT',fake_root)
    found=transfer.prior_runs('chest',2027,configs,fake_root/'results/new')
    assert len(found['T4_growth_edge'])==1


def test_transfer_binds_same_growth_fork_and_scene_specific_tv_reference(tmp_path,monkeypatch):
    suite=tmp_path/'chest6'
    transfer.prepare(SimpleNamespace(suite=suite,scene='chest',seed=2027,
        baseline_root=None,gradient_fraction=.1))
    manifest=transfer.verify(suite)
    fixed=suite/'synthetic_fixed/checkpoints';fixed.mkdir(parents=True)
    growth=suite/'synthetic_growth/checkpoints';growth.mkdir(parents=True)
    _,_,_,checkpoint,prior,_=build_bundle(fixed)
    shutil.copyfile(checkpoint,fixed/'last_model.pth')
    shutil.copyfile(prior,fixed/'frozen_volume_prior.pt')
    (growth/'last_model.pth').write_bytes(b'growth-checkpoint-from-this-scene')
    paths={'W_fixed':fixed.parent,'W_growth_full':growth.parent}
    monkeypatch.setattr(capacity,'load_row',lambda s,m,e:dict(status='complete',directory=str(paths[e['condition']])))
    capacity.bind_priors(suite,manifest)
    manifest=transfer.verify(suite)
    c3=capacity.unique(manifest,'C3_growth_full')
    t4=capacity.unique(manifest,'T4_growth_edge')
    assert c3['resume_sha256']==t4['resume_sha256']
    assert c3['frozen_volume_prior_sha256']!=t4['frozen_volume_prior_sha256']
    assert c3['prior_reference_checkpoint_sha256']==t4['prior_reference_checkpoint_sha256']
    assert transfer.verify(suite)['scene']=='chest'


def test_abdomen_is_excluded_from_transfer():
    native=chest_native()
    native['data']='abdomen'
    with pytest.raises(ValueError,match='expected one of'):
        transfer.make_configs(native)

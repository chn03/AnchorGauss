import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.guidance_config import GuidanceConfig
from med_guidance.medgemma_localizer import prompt_for
from med_guidance.semantic_regularizer import make_weights, SemanticRegularizer
from med_guidance.slice_sampler import sample_slices
from med_guidance.tissue_prior import (parse_cells, build_tissue_volume, grid_image,
                                      prepare_tissue_support)
from tools import ablate_semantic_mechanisms as mechanisms
from tools import ablate_architecture as arch


def config(**kwargs):
    values = dict(semantic_task='tissue_grid', semantic_axis_mode='axial_context',
        semantic_context_radius=2, semantic_input_mode='relative_multicontrast',
        semantic_fusion='tissue_grid', semantic_allowed_structures=('bone','soft_tissue'),
        semantic_min_adjacent_support=2, tissue_grid_size=4, slice_stride=4,
        regularization_mode='tissue', roi_min_confidence=.6)
    values.update(kwargs)
    return GuidanceConfig(**values)


def reference():
    z,y,x = torch.meshgrid(*[torch.linspace(0,1,16)]*3,indexing='ij')
    return .2*z + .15*y + .5*(x>.5).float()


def support():
    maps = torch.zeros(2,16,16,16)
    maps[0,4:9,2:7,8:12] = .8
    maps[1,4:9,9:14,2:6] = .7
    return maps


def result(z, cells, status='ok'):
    _, rois, _ = parse_cells(json.dumps(dict(cells=cells)),config())
    return dict(status=status, rois=rois, metadata=dict(axis='axial',slice_index=z,
        volume_shape=[16]*3, tissue_grid_size=4))


def test_grid_input_has_unmarked_context_and_unambiguous_coordinates():
    records = sample_slices(reference(),'abdomen',6,config())
    record = records[0]
    pixels = record['image'].tobytes()
    key = grid_image(record['image'],4)
    assert key.size == (512,512) and record['image'].tobytes() == pixels
    assert len(record['context_images']) == 5
    assert record['metadata']['center_context_position'] == 2
    assert record['metadata']['tissue_grid_size'] == 4
    prompt = prompt_for(record,config())
    assert 'NOT calibrated HU' in prompt and 'image 3' in prompt
    assert 'bone' in prompt and 'soft_tissue' in prompt and 'liver' not in prompt


@pytest.mark.parametrize('cells',[
    [[1,'liver',.9]], [[True,'bone',.9]], [[16,'bone',.9]],
    [[1,'bone',float('nan')]], [[1,'bone',.9],[1,'soft_tissue',.8]],
    [[1,'bone',True]], [[1,'bone',1.1]], [[1,'bone']],
])
def test_parser_rejects_unverifiable_classifications(cells):
    with pytest.raises(ValueError):
        parse_cells(json.dumps(dict(cells=cells)),config())


def test_parser_abstention_and_fixed_cell_boxes():
    raw, accepted, rejected = parse_cells(json.dumps(dict(cells=[
        [1,'bone',.8],[9,'soft_tissue',.7],[3,'unknown',.9],[4,'bone',.2]])),config())
    assert len(raw)==4 and len(accepted)==2 and len(rejected)==2
    assert accepted[0]['bbox_2d']==[0,250,250,500]
    assert accepted[1]['bbox_2d']==[500,250,750,500]


def test_explicit_object_contract_matches_legacy_and_declared_index_base():
    labels = [(1,'bone',.8),(9,'soft_tissue',.7)]
    legacy = parse_cells(json.dumps(dict(cells=[list(item) for item in labels])),config())
    for index_base in (0,1):
        raw = json.dumps(dict(index_base=index_base, cells=[
            dict(cell_id=cell+index_base,label=label,confidence=confidence)
            for cell,label,confidence in labels]))
        assert parse_cells(raw,config())==legacy
    with pytest.raises(ValueError,match='explicit index_base'):
        parse_cells('{"cells": [{"cell_id": 1,"label": "bone","confidence": 0.8}]}',config())
    for index_base in (True,2,'0'):
        with pytest.raises(ValueError,match='index_base'):
            parse_cells(json.dumps(dict(index_base=index_base,cells=[])),config())


def test_observed_bone_scores_and_one_based_ids_never_become_soft_labels():
    from med_guidance.tissue_prior import inspect_tissue_output
    raw = '```json\n'+json.dumps([dict(cell_id=i,bone=0.) for i in range(1,65)])+'\n```'
    info = inspect_tissue_output(raw,8)
    assert info['json_valid'] and info['complete_one_based_ids']
    assert info['id_min']==1 and info['id_max']==64 and info['explicit_label_count']==0
    assert info['bone_score_count']==64 and info['positive_bone_score_count']==0
    with pytest.raises(ValueError,match='bone=0 is not soft_tissue'):
        parse_cells(raw,config(tissue_grid_size=8))
    # Merely adding the requested envelope does not fix missing semantics.
    with pytest.raises(ValueError,match='explicit cell_id, label and confidence'):
        parse_cells('{"index_base":0,"cells":[{"cell_id":0,"bone":0.0}]}',config())


def test_tissue_prompt_uses_valid_json_example_and_zero_based_grid():
    import re
    record = sample_slices(reference(),'abdomen',6,config())[0]
    prompt = prompt_for(record,config())
    example = re.search(r'\{"index_base": 0, "cells": \[\{"cell_id".*?\]\}',prompt,flags=re.DOTALL)
    assert example is not None
    parsed = json.loads(example.group(0))
    assert parsed['index_base']==0 and len(parsed['cells'])==2
    assert parse_cells(example.group(0),config())[1]
    assert 'Do not enumerate cells starting at 1' in prompt
    assert 'bone probabilities' in prompt and 'Absence of bone does not establish soft tissue' in prompt


def test_consensus_retains_class_and_abstains_on_disagreement_missing_and_air():
    cells = [[1,'bone',.8],[9,'soft_tissue',.7]]
    maps = build_tissue_volume([result(4,cells),result(8,cells)],(16,)*3,config())
    assert maps[0,6,1,5]>0 and maps[1,6,9,5]>0
    assert maps[1,6,1,5]==0 and maps[0,6,9,5]==0
    assert maps[:,:4].count_nonzero()==0 and maps[:,9:].count_nonzero()==0
    # Labels that disagree across z are not interpolated into fabricated anatomy.
    inconsistent = build_tissue_volume([result(4,cells),
        result(8,[[1,'soft_tissue',.9],[9,'bone',.9]])],(16,)*3,config())
    assert inconsistent.count_nonzero()==0
    for middle in (result(8,[]),result(8,cells,status='skipped')):
        interrupted = build_tissue_volume([result(4,cells),middle,result(12,cells)],(16,)*3,config())
        assert interrupted.count_nonzero()==0
    assert build_tissue_volume([result(4,cells),result(12,cells)],(16,)*3,config()).count_nonzero()==0
    ref = reference()
    ref[:3] = 0
    raw = support()
    raw[1,:3] = 1  # A false positive in air must not modulate the loss.
    raw[:,10,10,10] = 1  # Conflicting confidence maps are unknown.
    gated = prepare_tissue_support(ref,raw,config())
    assert gated[:,:3].count_nonzero()==0 and gated[:,10,10,10].count_nonzero()==0
    assert gated[:,15,15,15].count_nonzero()==0  # Non-bone is not automatically soft.
    swapped = prepare_tissue_support(ref,raw,config(regularization_mode='tissue_swapped'))
    assert torch.equal(gated.flip(0),swapped)
    with pytest.raises(ValueError,match='Both bone and soft_tissue'):
        prepare_tissue_support(ref,torch.stack((gated[0],torch.zeros_like(gated[0]))),config())


def test_tissue_residual_preserves_global_structure_and_zero_limit():
    ref, maps = reference(), support()
    base = make_weights(ref,None,config(regularization_mode='structure'))
    zero = make_weights(ref,maps,config(tissue_regularization_strength=0))
    assert all(torch.equal(a,b) for a,b in zip(base,zero))
    weighted = make_weights(ref,maps,config())
    swapped = make_weights(ref,maps,config(regularization_mode='tissue_swapped'))
    assert any(not torch.equal(a,b) for a,b in zip(weighted,swapped))
    assert all(float(w.min())>0 and float(w.mean())==pytest.approx(1.,abs=1e-6) for w in weighted)
    for axis,(weight,baseline) in enumerate(zip(weighted,base)):
        faces = (maps.narrow(axis+1,0,15)+maps.narrow(axis+1,1,15)).sum(0)
        # Outside the recognized cells all structural weights retain the same
        # relative pattern (one common mean-normalization factor per axis).
        ratio = (weight/baseline)[faces==0]
        assert float(ratio.max()-ratio.min()) < 1e-6
    proxy = make_weights(ref,None,config(regularization_mode='tissue_intensity'))
    assert all(torch.isfinite(w).all() for w in proxy)


def test_tissue_loss_gradients_and_checkpoint_restore():
    ref, maps = reference(), support()
    from med_guidance.regional_allocation import project_volume
    projector = SimpleNamespace(forward_project=lambda value:value)
    observed = project_volume(projector,ref+.1)
    reg = SemanticRegularizer(config(regularization_ramp_iters=0))
    events = []
    logger = SimpleNamespace(event=events.append)
    current = ref.clone().requires_grad_(True)
    frozen = ref.clone().requires_grad_(True)
    loss = reg.loss(current,frozen,maps,projector,observed,5000,logger)
    loss.backward()
    assert current.grad.abs().sum()>0 and frozen.grad is None
    assert events[0]['actual_reference_gradient_fraction']>0
    assert min(events[0]['tissue_coverage'])>0
    assert max(events[0]['mean_absolute_residual_from_structure'])>0
    structural = SemanticRegularizer(config(regularization_mode='structure',regularization_ramp_iters=0))
    structural.loss(current,frozen,None,projector,observed,5000,logger)
    assert reg.evidence['actual_reference_gradient_fraction']==pytest.approx(
        structural.evidence['actual_reference_gradient_fraction'],rel=1e-6)
    restored = SemanticRegularizer(config(regularization_ramp_iters=0))
    restored.load_state_dict(copy.deepcopy(reg.state_dict()))
    assert torch.equal(restored.loss(current,None,None,projector,observed,5000,logger),loss)


def test_shared_cache_identity_tracks_task_but_not_control_arm():
    from med_guidance.semantic_reference import reference_identity
    manager = SimpleNamespace(config=config(),training_config={'fork_checkpoint_sha256':'same'},iteration=5000)
    original = reference_identity(manager)
    manager.config = replace(manager.config,regularization_mode='tissue_swapped')
    assert reference_identity(manager)==original
    manager.config = replace(manager.config,tissue_grid_size=8)
    assert reference_identity(manager)!=original


def test_manager_reuses_two_class_cache_and_restores_tissue_state(tmp_path,monkeypatch):
    from model_harness import load_model_class, make_model
    from med_guidance.guidance_manager import GuidanceManager
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    from med_guidance import inference_lock
    from contextlib import nullcontext
    monkeypatch.setattr(inference_lock,'medgemma_inference_slot',lambda config:nullcontext({}))
    base = yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    cfg = mechanisms.make_configs(base,design='tissues')['U2_med_tissue']
    cfg['fork_checkpoint_sha256'] = 'fixture'
    cfg['med_guidance'].update(tissue_grid_size=4,slice_stride=4,
        semantic_reference_cache=str(tmp_path/'prior.json'))
    calls = []

    class FakeLocalizer(MedGemmaLocalizer):
        def load(self):
            pass

        def predict_text(self, record):
            calls.append(record['metadata']['slice_index'])
            return json.dumps(dict(cells=[[1,'bone',.8],[9,'soft_tissue',.7]]))

    managers = []
    for arm in ('tissue','tissue_swapped'):
        cfg['med_guidance']['regularization_mode'] = arm
        manager = GuidanceManager(make_model(load_model_class(monkeypatch)),cfg,tmp_path/arm,iteration=5000)
        manager.localizer = FakeLocalizer(manager.config)
        directory = manager.output_directory/'iter_005000'
        directory.mkdir()
        manager.maybe_update_semantics(reference(),directory)
        assert manager.tissue_volume.shape == (2,16,16,16)
        assert min(float((v>0).float().mean()) for v in manager.tissue_volume)>0
        assert (directory/'tissue_volume.npy').is_file()
        assert not list(directory.rglob('*.png'))
        managers.append(manager)
    assert calls==[4,8,12]  # Only the first arm calls the model.
    assert managers[0].semantic_reference_sha256==managers[1].semantic_reference_sha256
    assert torch.equal(managers[0].tissue_volume,managers[1].tissue_volume)
    restored = GuidanceManager(make_model(load_model_class(monkeypatch)),cfg,tmp_path/'restore',iteration=5000)
    restored.load_state_dict(managers[1].state_dict(),5000)
    assert torch.equal(restored.tissue_volume,managers[1].tissue_volume)


def prepare_suite(monkeypatch, path, *extra):
    monkeypatch.setattr(mechanisms.sys,'argv',['ablate_semantic_mechanisms.py','prepare',
        '--suite',str(path),*extra])
    mechanisms.main()
    return arch.read_manifest(path)


def test_tissue_suite_has_single_entry_point_and_shared_reference(tmp_path,monkeypatch):
    base = yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    cfgs = mechanisms.make_configs(base,design='tissues')
    from test_mainline_ablation import differences
    assert cfgs['U0_structure']==cfgs['U4_structure_repeat']
    for name in ('U1_intensity_proxy','U2_med_tissue','U3_labels_swapped'):
        assert differences(cfgs[name],cfgs['U0_structure'])=={'med_guidance.regularization_mode'}
        assert cfgs[name]['med_guidance']['full_budget_enabled']
    path = tmp_path/'tissues'
    manifest = prepare_suite(monkeypatch,path,'--design','tissues')
    assert len(manifest['experiments'])==12 and manifest['design']=='tissues'
    for repeat in (1,2):
        configs = [yaml.safe_load((path/e['config']).read_text())['med_guidance']
                   for e in manifest['experiments'] if e['repeat']==repeat and e['condition']!='W_physical']
        assert len({c['semantic_reference_cache'] for c in configs})==1
    arch.verify_suite(path,manifest)
    output = mechanisms.report(path)
    assert len(output['runs'])==12 and not output['comparisons']
    assert not list(path.glob('*report*'))


def test_reuse_pins_completed_warmup_and_rejects_changed_checkpoint(tmp_path,monkeypatch):
    source = tmp_path/'old'
    old = prepare_suite(monkeypatch,source,'--repeats','1')
    warmup = next(e for e in old['experiments'] if e['condition']=='W_physical')
    directory = source/'warmup'
    (directory/'checkpoints').mkdir(parents=True)
    (directory/'checkpoints/last_model.pth').write_bytes(b'fixture checkpoint')
    (directory/'train_log.jsonl').write_text('\n'.join(json.dumps(e) for e in [
        dict(event='test',global_step=5000,**{'test/psnr_3d':25.,'test/ssim_3d':.7,'test/vol_mse':.003}),
        dict(event='run_end',stopped_iteration=5000)]))
    receipt = source/'runs'/f'{warmup["id"]}_s2027'/'attempt_001'
    receipt.mkdir(parents=True)
    arch.dump_json(receipt/'result.json',dict(status='complete',exit_code=0,run_directory='warmup'))
    target = tmp_path/'new'
    new = prepare_suite(monkeypatch,target,'--design','tissues','--repeats','1','--warmup-suite',str(source))
    branches = [e for e in new['experiments'] if e['condition']!='W_physical']
    assert len({e['resume_sha256'] for e in branches})==1
    assert all(Path(e['resume_checkpoint']).is_file() for e in branches)
    assert not list(target.rglob('*.pth'))  # Large checkpoint is referenced, not duplicated.
    (directory/'checkpoints/last_model.pth').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint changed'):
        mechanisms.bind_checkpoints(target,new)

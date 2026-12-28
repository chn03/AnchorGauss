import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from med_guidance.medgemma_localizer import MedGemmaLocalizer
from med_guidance.slice_sampler import sample_slices
from med_guidance.tissue_patches import prepare_queries, parse_patch_reply, patch_prompt, select_cells, patch_table
from med_guidance.localization_diagnostics import foreground_evidence, summarize_results
from med_guidance.volume_snapshot import save_snapshot
from tools import ablate_semantic_mechanisms as mechanisms
from tools import offline_localize
from test_tissue_guidance import reference, config


def patch_config(**kwargs):
    return config(tissue_query_mode='patch_batches',**kwargs)


def is_gray(image):
    value = np.asarray(image)
    return np.array_equal(value[...,0],value[...,1]) and np.array_equal(value[...,1],value[...,2])


def test_batched_inputs_are_monochrome_grounded_and_bounded():
    cfg = patch_config(tissue_patch_max_cells=4)
    record = sample_slices(reference(),'abdomen',6,cfg)[1]
    before = record['image'].tobytes()
    queries = prepare_queries(record,cfg)
    assert len(queries)==1 and len(queries[0]['patch_cells'])==4
    query = queries[0]
    assert len(query['context_images'])==4
    assert all(is_gray(image) for image in query['context_images'])
    assert record['image'].tobytes()==before
    cells = query['patch_cells']
    assert len({c['cell_id'] for c in cells})==4
    assert all(c['foreground_fraction']>=.25 for c in cells)
    assert 'abdomen region' in patch_prompt(query)
    assert 'ONLY the area INSIDE' in patch_prompt(query)
    assert 'do not invent coordinates' in patch_prompt(query)
    assert query['metadata']['context_indices']==[6,8,10]
    assert query['metadata']['context_indices'][query['metadata']['center_context_position']]==8
    assert query['metadata']['source_context_indices']==[6,7,8,9,10]


def test_target_border_remains_visible_on_saturated_and_dark_panels():
    from PIL import Image
    cells = [dict(cell_id=5,bounds_yx=[16,16,32,32])]
    for background in (0,255):
        source = Image.new('RGB',(64,64),(background,)*3)
        before = source.tobytes()
        table = np.asarray(patch_table(source,cells,4))
        panel = table[24:184,:160,0]
        # The target starts at 160/3. Both outlines must be visible even at
        # full scale; the target center must retain its original pixel value.
        assert set(panel[48:60,80].tolist())=={0,255}
        assert panel[80,80]==background and source.tobytes()==before


def test_channel_diagnostics_measure_display_saturation_without_assigning_labels():
    from PIL import Image
    source = np.full((64,64,3),128,dtype=np.uint8)
    source[...,1]=255
    source[...,2]=0
    cells = select_cells(dict(image=Image.fromarray(source)),patch_config(tissue_patch_max_cells=4))
    for cell in cells:
        shown = cell['display_channels']
        assert shown['wide']['full_scale_fraction']==0
        assert shown['middle']['full_scale_fraction']==1
        assert shown['high']['zero_fraction']==1
        assert 'label' not in cell


def test_tail_query_rule_covers_small_bright_targets_with_lower_mean():
    # A constant bright block wins by mean, while a narrow bright stripe has
    # a lower mean. The latter must be queried without being assigned a class.
    gray = np.full((64,64),.2,dtype=np.float32)
    gray[:16,:16]=.8
    gray[:16,16:32]=.75
    gray[32:34,32:48]=1.
    gray[48:50,48:64]=1.
    from PIL import Image
    image = Image.fromarray(np.repeat(np.round(gray[...,None]*255).astype(np.uint8),3,axis=-1))
    record = dict(image=image)
    legacy = select_cells(record,patch_config(tissue_patch_max_cells=4))
    revised = select_cells(record,patch_config(tissue_patch_max_cells=4,tissue_patch_selection='tail_diverse'))
    assert {c['cell_id'] for c in legacy if c['query_stratum']=='high_mean'}=={0,1}
    assert {c['cell_id'] for c in revised if c['query_stratum']=='upper_tail'}=={10,15}
    assert len(revised)==4 and len({c['cell_id'] for c in revised})==4
    assert all(c['foreground_fraction']>=.25 and 'label' not in c for c in revised)


def test_tail_rule_fills_a_small_foreground_without_off_body_candidates():
    from PIL import Image
    value = np.zeros((64,64,3),dtype=np.uint8)
    value[:16,:32]=100
    cells = select_cells(dict(image=Image.fromarray(value)),patch_config(
        tissue_patch_max_cells=4,tissue_patch_selection='tail_diverse'))
    assert len(cells)==2 and {c['cell_id'] for c in cells}=={0,1}


def test_patch_indices_are_mapped_by_code_not_vlm_coordinates():
    cfg = patch_config()
    cells = [dict(cell_id=9),dict(cell_id=13)]
    raw = '{"patches":[{"patch_index":1,"label":"bone","confidence":0.9}]}'
    items,accepted,_ = parse_patch_reply(raw,cells,cfg)
    assert accepted[0]['cell_id']==13 and accepted[0]['bbox_2d']==[750,250,1000,500]
    assert items==accepted
    with pytest.raises(ValueError,match='patch_index'):
        parse_patch_reply(raw.replace('"patch_index":1','"patch_index":13'),cells,cfg)
    with pytest.raises(ValueError,match='Expected'):
        parse_patch_reply('{"cells":[[1,"bone",0.9]]}',cells,cfg)
    unknown = '{"patches":[{"patch_index":0,"label":"unknown","confidence":0.9}]}'
    _,accepted,rejected = parse_patch_reply(unknown,cells,cfg)
    assert not accepted and rejected[0]['reasons']==['abstained']


class FakePatchLocalizer(MedGemmaLocalizer):
    def load(self):
        self.loads = getattr(self,'loads',0)+1
        self.calls = []

    def predict_text(self,record):
        assert all(is_gray(image) for image in record['context_images'])
        self.calls.append([c['cell_id'] for c in record['patch_cells']])
        record['metadata']['processor_image_count']=len(record['context_images'])
        return json.dumps(dict(patches=[dict(patch_index=i,label='bone' if i%2 else 'soft_tissue',
            confidence=.8) for i in range(len(record['patch_cells']))]))


def test_one_batch_per_probe_and_missing_queries_never_reuse_labels():
    cfg = patch_config(tissue_patch_max_cells=4)
    records = sample_slices(reference(),'abdomen',6,cfg)
    localizer = FakePatchLocalizer(cfg)
    results = localizer.infer_slices(records)
    assert localizer.loads==1 and len(localizer.calls)==len(records)
    for result,ids in zip(results,localizer.calls):
        assert {r['cell_id'] for r in result['rois']}==set(ids)
        assert result['metadata']['patch_candidate_coverage']==pytest.approx(len(ids)/16)
        assert result['metadata']['processor_image_count']==4
        assert result['queries'][0]['raw'] in result['raw']
    summary = summarize_results(results)
    assert summary['patch_queries']==3 and summary['failed_patch_queries']==0

    class Partial(FakePatchLocalizer):
        def predict_text(self,record):
            if not self.calls:
                self.calls.append([c['cell_id'] for c in record['patch_cells']])
                return 'not JSON'
            return super().predict_text(record)

    localizer = Partial(patch_config(tissue_patch_max_cells=8))
    result = localizer.infer_slices(records[:1])[0]
    assert result['status']=='ok' and len(result['queries'])==2
    assert result['queries'][0]['status']=='skipped'
    assert not {r['cell_id'] for r in result['rois']} & set(localizer.calls[0])
    assert summarize_results([result])['failed_patch_queries']==1


def test_background_does_not_create_queries_or_soft_labels():
    cfg = patch_config()
    records = sample_slices(torch.zeros(16,16,16),'abdomen',6,cfg)
    localizer = FakePatchLocalizer(cfg)
    results = localizer.infer_slices(records)
    assert not localizer.calls and all(not r['rois'] for r in results)
    assert summarize_results(results)['accepted_rois']==0
    assert summarize_results(results)['valid_json_slices']==0


def test_foreground_evidence_exposes_background_labels_without_relabeling():
    volume = reference()
    volume[:,:4]=0
    results = [dict(metadata=dict(slice_index=8),rois=[dict(cell_id=2,
        structure_name='bone',confidence=.9)])]
    evidence = foreground_evidence(volume,results,patch_config())
    assert evidence[0]['cells'][0]['foreground_fraction']==0
    assert evidence[0]['cells'][0]['bounds_yx']==[0,8,4,12]
    assert results[0]['rois'][0]['structure_name']=='bone'


def test_offline_patch_probe_saves_only_actual_inputs_and_grounded_overlays(tmp_path,monkeypatch,capsys):
    cfg = patch_config(enabled=True,semantic_in_priority=False,semantic_in_confidence=False,
        semantic_update_iters=(5000,),recycle_enabled=False)
    snapshot = tmp_path/'snapshot'
    save_snapshot(reference(),snapshot,5000)
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(data='abdomen',num_proj=6,med_guidance=cfg.to_dict())))
    monkeypatch.setattr('med_guidance.medgemma_localizer.MedGemmaLocalizer',FakePatchLocalizer)
    args = SimpleNamespace(snapshot_dir=snapshot,config=path,output=tmp_path/'output',
        max_slices=1,save_images=True,tissue_query_mode='patch_batches',patch_max_cells=4)
    summary = offline_localize.run(args)
    assert summary['patch_queries']==1 and summary['accepted_rois']==4
    inputs = list((args.output/'slices').glob('*.png'))
    from PIL import Image
    assert len(inputs)==4
    for path in inputs:
        with Image.open(path) as image:
            assert is_gray(image)
    assert len(list((args.output/'overlays').glob('*.png')))==1
    assert not list(args.output.rglob('*.npy'))
    output = capsys.readouterr().out
    assert 'cells_with_foreground' in output and 'queried_cell_ids' in output


def test_patch_suite_keeps_one_semantic_entry_and_cache_identity():
    base = yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    configs = mechanisms.make_configs(base,design='tissues',tissue_query_mode='patch_batches')
    assert configs['W_physical']['med_guidance']['tissue_query_mode']=='global_grid'
    from test_mainline_ablation import differences
    for arm in ('U1_intensity_proxy','U2_med_tissue','U3_labels_swapped'):
        assert differences(configs[arm],configs['U0_structure'])=={'med_guidance.regularization_mode'}
    from med_guidance.semantic_reference import reference_identity
    from dataclasses import replace
    manager = SimpleNamespace(config=patch_config(),training_config={},iteration=5000)
    identity = reference_identity(manager)
    manager.config = replace(manager.config,tissue_query_mode='global_grid')
    assert reference_identity(manager)!=identity


def test_preview_inspects_candidates_without_model_or_prior(tmp_path,monkeypatch,capsys):
    cfg = patch_config()
    snapshot = tmp_path/'snapshot'
    save_snapshot(reference(),snapshot,5000)
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(data='abdomen',num_proj=6,med_guidance=cfg.to_dict())))
    def forbidden(*args,**kwargs):
        raise AssertionError('CPU preview must not construct a model')
    monkeypatch.setattr('med_guidance.medgemma_localizer.MedGemmaLocalizer',forbidden)
    args = SimpleNamespace(snapshot_dir=snapshot,config=path,output=tmp_path/'output',
        max_slices=1,save_images=True,tissue_query_mode='patch_batches',patch_max_cells=4,
        patch_selection='tail_diverse',preview_only=True)
    result = offline_localize.run(args)
    assert result['preview_only'] and len(result['plans'])==1
    assert result['plans'][0]['query_count']==1
    assert 'display_channels' in capsys.readouterr().out
    assert len(list(args.output.glob('*_candidate_preview.png')))==1
    assert len(list((args.output/'slices').glob('*.png')))==4
    assert not list(args.output.rglob('*.npy'))
    assert not (args.output/'medgemma_raw.json').exists()
    assert not any('label' in c for c in result['plans'][0]['targets'])


def test_saved_patch_replies_can_be_reparsed_without_model_or_new_positions():
    cfg = patch_config(tissue_patch_max_cells=4)
    records = sample_slices(reference(),'abdomen',6,cfg)
    localizer = FakePatchLocalizer(cfg)
    original = localizer.infer_slices(records[:1])
    ids = [r['cell_id'] for r in original[0]['rois']]
    original[0]['status']='skipped'
    original[0]['error']='fixture of an earlier parser'
    reparsed = offline_localize.reparse_tissue_results(original,cfg)
    assert reparsed[0]['status']=='ok'
    assert [r['cell_id'] for r in reparsed[0]['rois']]==ids
    assert original[0]['status']=='skipped'

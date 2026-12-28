import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from med_guidance.medgemma_localizer import MedGemmaLocalizer, prompt_for
from med_guidance.slice_sampler import sample_slices
from med_guidance.tissue_patches import prepare_queries, select_cells
from med_guidance.tissue_single import plan_records, single_image, parse_single_reply
from med_guidance.tissue_prior import build_tissue_volume
from med_guidance.localization_diagnostics import adjacent_tissue_consistency, query_evidence
from med_guidance.volume_snapshot import save_snapshot
from tools import offline_localize, ablate_semantic_mechanisms as mechanisms
from test_tissue_guidance import config, reference


def single_config(**kwargs):
    return config(tissue_query_mode='single_patch',tissue_patch_max_cells=4,
                  tissue_patch_selection='tail_diverse',**kwargs)


def records_for(cfg):
    return sample_slices(reference().repeat_interleave(4,dim=0),'abdomen',6,cfg)


def test_candidates_share_positions_and_use_each_slices_own_pixels():
    cfg = single_config()
    records = records_for(cfg)[6:9]
    originals = [r['image'].tobytes() for r in records]
    anchor_ids = [c['cell_id'] for c in select_cells(records[1],cfg)]
    planned = plan_records(records,cfg)
    for record in planned:
        assert record['metadata']['shared_candidate_group']['centers']==[28,32,36]
        assert record['metadata']['shared_candidate_group']['anchor_center']==32
        assert [c['cell_id'] for c in record['single_patch_cells']]==anchor_ids
        assert record['metadata']['planned_cell_ids']==anchor_ids
        for query in prepare_queries(record,cfg):
            assert len(query['context_images'])==1 and len(query['patch_cells'])==1
            pixel = np.asarray(query['image'])
            assert np.array_equal(pixel[...,0],pixel[...,1])
            assert np.array_equal(pixel[...,0],pixel[...,2])
            assert query['metadata']['context_indices']==[record['metadata']['slice_index']]
            assert 'ONE grayscale' in prompt_for(query,cfg)
            assert 'ABDOMEN CT' in prompt_for(query,cfg)
            expected,_ = single_image(record['image'],query['patch_cells'][0],cfg.tissue_grid_size)
            assert query['image'].tobytes()==expected.tobytes()
    assert originals==[r['image'].tobytes() for r in records]
    assert all('single_patch_cells' not in r for r in records)
    assert [r['metadata']['planned_cell_ids'] for r in plan_records(planned,cfg)]==[anchor_ids]*3


def test_background_is_omitted_without_copying_neighbor_labels_or_substituting_cells():
    cfg = single_config()
    records = records_for(cfg)[6:9]
    records[0] = dict(records[0],image=Image.new('RGB',records[0]['image'].size))
    planned = plan_records(records,cfg)
    assert len(planned[0]['single_patch_cells'])==4
    assert len(planned[0]['metadata']['unqueried_cells'])==4
    assert prepare_queries(planned[0],cfg)==[]
    assert len(prepare_queries(planned[1],cfg))==4
    assert all('label' not in cell for cell in planned[0]['single_patch_cells'])


def test_group_boundaries_do_not_bridge_sampling_gaps_and_preserve_caller_order():
    cfg = single_config()
    records = records_for(cfg)
    chosen = [records[i] for i in (8,7,6,0,1)]
    planned = plan_records(chosen,cfg)
    assert [r['metadata']['slice_index'] for r in planned]==[36,32,28,4,8]
    assert planned[0]['metadata']['shared_candidate_group']['centers']==[28,32,36]
    assert planned[-1]['metadata']['shared_candidate_group']['centers']==[4,8]
    with pytest.raises(ValueError,match='unique'):
        plan_records([records[0],records[0]],cfg)


def test_only_wide_pixels_reach_single_crop_and_border_target_maps_back():
    cfg = single_config()
    record = plan_records(records_for(cfg)[6:9],cfg)[1]
    cell = record['single_patch_cells'][0]
    image,transform = single_image(record['image'],cell,cfg.tissue_grid_size)
    changed = np.array(record['image'])
    changed[...,1:]=0
    other,_ = single_image(Image.fromarray(changed),cell,cfg.tissue_grid_size)
    assert image.tobytes()==other.tobytes()
    cy0,cx0,cy1,cx1 = transform['crop_box_yx']
    h,w = transform['resized_shape']
    top,left,_,_ = transform['padding']
    y0,x0,y1,x1 = transform['target_box_input_yx']
    restored = [(y0-top)*(cy1-cy0)/h+cy0,(x0-left)*(cx1-cx0)/w+cx0,
                (y1-top)*(cy1-cy0)/h+cy0,(x1-left)*(cx1-cx0)/w+cx0]
    assert restored==pytest.approx(cell['bounds_yx'])
    assert image.size==(384,384)


@pytest.mark.parametrize('raw',[
    '{"patch_index":0,"label":"bone","confidence":0.9}',
    '{"label":"bone","confidence":true}',
    '{"label":"bone","confidence":1.1}',
    '{"label":"bone","confidence":NaN}',
    '{"label":"liver","confidence":0.9}',
    '[{"label":"bone","confidence":0.9}]',
])
def test_single_parser_does_not_accept_coordinates_or_repair_invalid_labels(raw):
    with pytest.raises(ValueError):
        parse_single_reply(raw,[dict(cell_id=13)],single_config())


def test_single_reply_maps_by_code_and_preserves_abstention():
    raw = '<unused94>thought\nignored draft<unused95>{"label":"bone","confidence":0.8}'
    _,accepted,_ = parse_single_reply(raw,[dict(cell_id=13)],single_config())
    assert accepted[0]['cell_id']==13
    assert accepted[0]['bbox_2d']==[750,250,1000,500]
    _,accepted,rejected = parse_single_reply('{"label":"unknown","confidence":0.9}',
        [dict(cell_id=13)],single_config())
    assert accepted==[] and rejected[0]['reasons']==['abstained']


def test_real_adapter_sends_exactly_one_image_without_appending_grid_or_context():
    cfg = single_config(max_new_tokens=3)
    record = prepare_queries(plan_records(records_for(cfg)[6:9],cfg)[1],cfg)[0]
    seen = {}
    class Inputs(dict):
        def to(self,device):
            return self
    class Processor:
        def apply_chat_template(self,messages,**kwargs):
            seen['messages']=messages
            return 'fixture'
        def __call__(self,**kwargs):
            seen['images']=kwargs['images']
            assert kwargs['do_pan_and_scan'] is False
            return Inputs(input_ids=torch.ones(1,2,dtype=torch.long),pixel_values=torch.ones(1,3,16,16))
        def decode(self,tokens,skip_special_tokens):
            return '{"label":"soft_tissue","confidence":0.8}'
    localizer = MedGemmaLocalizer(cfg)
    localizer.processor = Processor()
    localizer.model = SimpleNamespace(dtype=torch.float32,generate=lambda **kwargs:torch.ones(1,5,dtype=torch.long))
    localizer.predict_text(record)
    assert len(seen['images'])==1 and seen['images'][0] is record['image']
    assert [item['type'] for item in seen['messages'][0]['content']]==['image','text']
    assert record['metadata']['processor_image_count']==1
    assert 'grid_key_image_position' not in record['metadata']


class FakeSingle(MedGemmaLocalizer):
    def load(self):
        self.loads = getattr(self,'loads',0)+1
        self.calls = []

    def predict_text(self,record):
        assert len(record['context_images'])==1
        cell = record['patch_cells'][0]['cell_id']
        ids = record['metadata']['planned_cell_ids']
        self.calls.append((record['metadata']['slice_index'],cell))
        record['metadata']['processor_image_count']=1
        return json.dumps(dict(label='bone' if ids.index(cell)<2 else 'soft_tissue',confidence=.8))


def test_live_routing_fusion_and_diagnostics_follow_shared_cells():
    cfg = single_config()
    localizer = FakeSingle(cfg)
    results = localizer.infer_slices(records_for(cfg)[6:9])
    assert len(localizer.calls)==12 and localizer.loads==1
    assert all(r['metadata']['processor_image_count']==1 for r in results)
    pairs = adjacent_tissue_consistency(results,cfg)
    assert len(pairs)==2
    assert all(len(p['common_queried_cell_ids'])==4 and len(p['matched_labels'])==4 for p in pairs)
    assert all(not p['conflicting_labels'] for p in pairs)
    maps = build_tissue_volume(results,(64,16,16),cfg)
    assert all((channel>0).any() for channel in maps)
    assert not maps[:,:28].any() and not maps[:,37:].any()
    reparsed = offline_localize.reparse_tissue_results(results,cfg)
    assert [r['rois'] for r in reparsed]==[r['rois'] for r in results]
    assert query_evidence(results[0])[0]['labels'][0]['label']=='bone'


def test_failed_query_and_unknown_never_borrow_adjacent_labels():
    cfg = single_config()
    class Partial(FakeSingle):
        def predict_text(self,record):
            value = super().predict_text(record)
            if len(self.calls)==1:
                return '{"patch_index":0,"label":"bone","confidence":1}'
            if len(self.calls)==5:
                return '{"label":"unknown","confidence":0.9}'
            return value
    results = Partial(cfg).infer_slices(records_for(cfg)[6:9])
    cell = results[0]['metadata']['planned_cell_ids'][0]
    assert results[0]['queries'][0]['error_stage']=='parsing'
    assert query_evidence(results[1])[0]['labels'][0]['label']=='unknown'
    assert all(cell not in {r['cell_id'] for r in result['rois']} for result in results[:2])
    pairs = adjacent_tissue_consistency(results,cfg)
    assert all(cell not in p['common_accepted_cell_ids'] for p in pairs)


@pytest.mark.parametrize('save_images',[False,True])
def test_offline_single_probe_is_bounded_and_does_not_write_training_prior(tmp_path,monkeypatch,capsys,save_images):
    cfg = single_config()
    snapshot = tmp_path/'snapshot'
    save_snapshot(reference().repeat_interleave(4,dim=0),snapshot,5000)
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(data='abdomen',num_proj=6,med_guidance=cfg.to_dict())))
    monkeypatch.setattr('med_guidance.medgemma_localizer.MedGemmaLocalizer',FakeSingle)
    args = SimpleNamespace(snapshot_dir=snapshot,config=path,output=tmp_path/'probe',
        max_slices=3,save_images=save_images,tissue_query_mode='single_patch',patch_max_cells=4)
    summary = offline_localize.run(args)
    assert summary['patch_queries']==12 and summary['accepted_rois']==12
    assert not list(args.output.rglob('*.npy'))
    assert len(list((args.output/'slices').glob('*.png')))==(12 if save_images else 0)
    assert len(list((args.output/'overlays').glob('*.png')))==(3 if save_images else 0)
    text = capsys.readouterr().out
    assert 'adjacent_consistency' in text and 'query_results' in text
    if save_images:
        for path in (args.output/'slices').glob('*.json'):
            manifest = json.loads(path.read_text())
            assert len(manifest['input_images'])==1 and len(manifest['targets'])==1


def test_single_preview_does_not_load_model(tmp_path,monkeypatch):
    cfg = single_config()
    snapshot = tmp_path/'snapshot'
    save_snapshot(reference().repeat_interleave(4,dim=0),snapshot,5000)
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(data='abdomen',num_proj=6,med_guidance=cfg.to_dict())))
    def forbid(*args,**kwargs):
        raise AssertionError('Preview must not load a model')
    monkeypatch.setattr('med_guidance.medgemma_localizer.MedGemmaLocalizer',forbid)
    args = SimpleNamespace(snapshot_dir=snapshot,config=path,output=tmp_path/'preview',
        max_slices=3,save_images=False,tissue_query_mode='single_patch',preview_only=True)
    result = offline_localize.run(args)
    assert len(result['plans'])==3 and all(p['query_count']==4 for p in result['plans'])
    assert not list(args.output.iterdir())


def test_single_protocol_is_cache_isolated_and_available_to_all_tissue_arms(monkeypatch):
    from med_guidance.semantic_reference import reference_identity
    from med_guidance import tissue_single
    cfg = single_config()
    manager = SimpleNamespace(config=cfg,training_config={},iteration=5000)
    identity = reference_identity(manager)
    manager.config = replace(cfg,tissue_query_mode='patch_batches')
    assert reference_identity(manager)!=identity
    manager.config = cfg
    monkeypatch.setattr(tissue_single,'SINGLE_PATCH_PROTOCOL_VERSION',99)
    assert reference_identity(manager)!=identity
    base = yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    configs = mechanisms.make_configs(base,design='tissues',tissue_query_mode='single_patch')
    assert configs['W_physical']['med_guidance']['tissue_query_mode']=='global_grid'
    from test_mainline_ablation import differences
    for arm in ('U1_intensity_proxy','U2_med_tissue','U3_labels_swapped'):
        assert differences(configs[arm],configs['U0_structure'])=={'med_guidance.regularization_mode'}

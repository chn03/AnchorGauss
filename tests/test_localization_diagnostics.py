import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from med_guidance.localization_diagnostics import summarize_results
from med_guidance.guidance_manager import GuidanceManager
from med_guidance.medgemma_localizer import MedGemmaLocalizer
from med_guidance.volume_snapshot import save_snapshot
from tools import ablate_semantic_mechanisms as mechanisms
from tools import offline_localize
from test_tissue_guidance import reference, config


def fixture_results(records, kind):
    results = []
    for record in records:
        base = dict(metadata=record['metadata'], rois=[])
        if kind == 'schema':
            base.update(status='skipped', raw='{"structures": []}',
                        error_stage='parsing', error='Expected cells schema')
        elif kind == 'empty':
            base.update(status='ok', raw='{"cells": []}', raw_rois=[], rejected_rois=[])
        elif kind == 'filtered':
            from med_guidance.tissue_prior import parse_cells
            raw = '{"cells": [[1,"bone",0.2],[9,"unknown",0.9]]}'
            raw_rois, rois, rejected = parse_cells(raw, config())
            base.update(status='ok', raw=raw, raw_rois=raw_rois, rois=rois, rejected_rois=rejected)
        else:
            from med_guidance.tissue_prior import parse_cells
            raw = '{"cells": [[1,"bone",0.8],[9,"soft_tissue",0.7]]}'
            raw_rois, rois, rejected = parse_cells(raw, config())
            base.update(status='ok', raw=raw, raw_rois=raw_rois, rois=rois, rejected_rois=rejected)
        results.append(base)
    return results


@pytest.mark.parametrize('kind', ['schema', 'empty', 'filtered'])
def test_failed_shared_reference_retains_raw_and_cannot_publish_cache(tmp_path,monkeypatch,kind):
    from contextlib import nullcontext
    from med_guidance import inference_lock
    from model_harness import load_model_class, make_model
    monkeypatch.setattr(inference_lock,'medgemma_inference_slot',lambda c:nullcontext({}))
    base = yaml.safe_load((mechanisms.ROOT/'configs/abdomen_6.yaml').read_text())
    cfg = mechanisms.make_configs(base, design='tissues')['U2_med_tissue']
    cfg['fork_checkpoint_sha256'] = 'fixture'
    cfg['med_guidance'].update(tissue_grid_size=4,slice_stride=4,
                              semantic_reference_cache=str(tmp_path/'prior.json'))
    manager = GuidanceManager(make_model(load_model_class(monkeypatch)),cfg,tmp_path,iteration=5000)
    monkeypatch.setattr(manager,'_run_medgemma',lambda records,directory:fixture_results(records,kind))
    directory = manager.output_directory/'iter_005000'
    with pytest.warns(UserWarning,match='no accepted tissue cell'):
        with pytest.raises(RuntimeError,match='medgemma_raw.json'):
            manager.maybe_update_semantics(reference(),directory)
    raw = json.loads((directory/'medgemma_raw.json').read_text())
    errors = json.loads((directory/'semantic_error.json').read_text())
    assert len(raw)==3 and all(result['raw'] for result in raw)
    assert errors['inference_summary']==summarize_results(raw)
    assert errors['inference_summary']['accepted_rois']==0
    if kind=='schema':
        assert errors['inference_summary']['error_stages']=={'parsing':3}
    if kind=='filtered':
        assert errors['inference_summary']['rejection_reasons']=={'low_confidence':3,'abstained':3}
    assert not (tmp_path/'prior.json').exists()
    assert not (tmp_path/'prior.volume.npy').exists()
    assert manager.tissue_volume is None


def test_generation_errors_are_distinct_from_parsing_errors():
    class FakeLocalizer(MedGemmaLocalizer):
        def load(self):
            pass

        def predict_text(self, record):
            if record['metadata']['slice_index']==4:
                raise RuntimeError('generation failure fixture')
            return 'not JSON'

    from med_guidance.slice_sampler import sample_slices
    results = FakeLocalizer(config()).infer_slices(sample_slices(reference(),'abdomen',6,config()))
    assert results[0]['error_stage']=='generation' and results[0]['raw']==''
    assert results[1]['error_stage']=='parsing' and results[1]['raw']=='not JSON'


def test_generation_retains_special_tokens_and_unmarked_images():
    from med_guidance.slice_sampler import sample_slices
    record = sample_slices(reference(),'abdomen',6,config())[0]
    original = record['image'].tobytes()
    seen = {}

    class Inputs(dict):
        def to(self,device):
            return self

    class Processor:
        def apply_chat_template(self,messages,**kwargs):
            seen['messages'] = messages
            return 'fixture prompt'

        def __call__(self,**kwargs):
            seen['image_count'] = len(kwargs['images'])
            return Inputs(input_ids=torch.ones(1,2,dtype=torch.long),pixel_values=torch.ones(1,3,16,16))

        def decode(self,tokens,skip_special_tokens):
            return '{"cells": []}' if skip_special_tokens else '<unused94>thought<unused95>{"cells": []}'

    localizer = MedGemmaLocalizer(config(max_new_tokens=3))
    localizer.processor = Processor()
    localizer.model = SimpleNamespace(dtype=torch.float32,
        generate=lambda **kwargs:torch.ones(1,5,dtype=torch.long))
    assert localizer.predict_text(record)=='{"cells": []}'
    assert record['raw_with_special_tokens'].startswith('<unused94>')
    assert record['metadata']['generation_token_limit_reached']
    assert record['metadata']['processor_image_count']==6 and seen['image_count']==6
    assert record['metadata']['grid_key_image_position']==5
    assert record['image'].tobytes()==original


@pytest.mark.parametrize('kind', ['schema','accepted'])
def test_offline_probe_uses_only_three_centers_no_training_maps(tmp_path,monkeypatch,capsys,kind):
    volume = reference().repeat_interleave(4,dim=0)
    snapshot = tmp_path/'snapshot'
    save_snapshot(volume,snapshot,5000)
    cfg = config(enabled=True, semantic_in_priority=False, semantic_in_confidence=False,
        regularization_start_iter=5000,semantic_update_iters=(5000,),slice_stride=4,
        recycle_enabled=False).to_dict()
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(data='abdomen',num_proj=6,med_guidance=cfg)))
    seen = []

    def infer(self,records):
        seen.extend(r['metadata']['slice_index'] for r in records)
        return fixture_results(records,kind)

    monkeypatch.setattr(MedGemmaLocalizer,'infer_slices',infer)
    output = tmp_path/'output'
    output.mkdir()
    (output/'console.log').write_text('wrapper log must be allowed')
    args = SimpleNamespace(snapshot_dir=snapshot,config=path,output=output,max_slices=3,save_images=False)
    if kind=='schema':
        with pytest.raises(SystemExit,match='raw evidence was saved'):
            offline_localize.run(args)
    else:
        summary = offline_localize.run(args)
        assert summary['accepted_rois']==6
    assert seen==[28,32,36]
    assert (output/'medgemma_raw.json').is_file() and (output/'parsed_roi.json').is_file()
    assert not list(output.rglob('*.npy')) and not list(output.rglob('*.png'))
    assert 'diagnostic_subset' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        offline_localize.run(args)
    assert seen==[28,32,36]  # Refuse overwrites before any expensive inference.


def test_raw_reparse_does_not_load_model_or_invent_missing_soft_tissue(tmp_path,monkeypatch,capsys):
    from med_guidance.slice_sampler import sample_slices
    volume = reference().repeat_interleave(4,dim=0)
    snapshot = tmp_path/'snapshot'
    save_snapshot(volume,snapshot,5000)
    guidance = config(enabled=True,semantic_in_priority=False,semantic_in_confidence=False,
        semantic_update_iters=(5000,),slice_stride=4,recycle_enabled=False)
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(data='abdomen',num_proj=6,med_guidance=guidance.to_dict())))
    records = sample_slices(volume,'abdomen',6,guidance)[6:9]
    raw_text = json.dumps([dict(cell_id=i,bone=0.) for i in range(1,17)])
    original = [dict(metadata=r['metadata'],raw=raw_text,status='skipped',rois=[],error='old error') for r in records]
    raw_path = tmp_path/'original.json'
    raw_path.write_text(json.dumps(original))
    bytes_before = raw_path.read_bytes()

    def forbid_model(*args,**kwargs):
        raise AssertionError('CPU reparse must not load/invoke MedGemma')

    monkeypatch.setattr(MedGemmaLocalizer,'infer_slices',forbid_model)
    args = SimpleNamespace(snapshot_dir=snapshot,config=path,output=tmp_path/'reparsed',
        max_slices=0,save_images=False,reparse_raw=raw_path)
    with pytest.raises(SystemExit,match='No accepted labels'):
        offline_localize.run(args)
    reparsed = json.loads((args.output/'medgemma_raw.json').read_text())
    assert len(reparsed)==3 and all(r['rois']==[] for r in reparsed)
    assert all('bone=0 is not soft_tissue' in r['error'] for r in reparsed)
    assert all(r['metadata']['tissue_output_inspection']['complete_one_based_ids'] for r in reparsed)
    assert raw_path.read_bytes()==bytes_before
    assert '"reparse_only": true' in capsys.readouterr().out
    assert not list(args.output.glob('*.npy'))


def test_reparse_can_recover_explicit_objects_without_inference():
    raw = '{"index_base":0,"cells":[{"cell_id":1,"label":"bone","confidence":0.8}]}'
    original = [dict(metadata=dict(axis='axial',slice_index=4),raw=raw,
        status='skipped',error='old schema check')]
    reparsed = offline_localize.reparse_tissue_results(original,config())
    assert reparsed[0]['status']=='ok' and reparsed[0]['rois'][0]['structure_name']=='bone'
    assert 'error' not in reparsed[0] and 'error' in original[0]

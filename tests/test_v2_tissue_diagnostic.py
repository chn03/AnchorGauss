import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from med_guidance.guidance_config import GuidanceConfig
from med_guidance.tissue_prior import parse_cells
from tools import run_v2_full_parallel as diagnostic
from tools import ablate_architecture as arch
from test_tissue_guidance import config
from test_v2_medgemma_tv import edge, prepared, complete_inference


def body_phantom():
    y, x = np.mgrid[:48, :64]
    radius = (y - 24)**2 + (x - 22)**2
    shell = (radius < 14**2) & (radius > 5**2)
    separate = (y - 25)**2 + (x - 53)**2 < 4**2
    value = np.broadcast_to((shell | separate).astype(np.float32) * .5, (16, 48, 64)).copy()
    value[8, 2, 2] = 1.  # Isolated bright noise must not become body.
    return value


def test_body_mask_preserves_open_z_lumen_and_separate_anatomy():
    value = body_phantom()
    before = value.copy()
    masks, metadata = diagnostic.body_region_mask(value)
    body = masks['body_mask']
    assert body[:, 24, 22].all()  # Interior lumen reaches both z boundaries.
    assert masks['internal_low_density'][:, 24, 22].all()
    assert body[:, 25, 53].all()  # A smaller disconnected anatomical component.
    assert not body[:, 0, 0].any() and not body[8, 2, 2]
    assert np.array_equal(~body, masks['external_air_candidate'])
    assert np.array_equal(body, masks['tissue_candidate'] | masks['internal_low_density'])
    assert not (masks['tissue_candidate'] & masks['internal_low_density']).any()
    assert not metadata['touches_lateral_fov']
    assert np.array_equal(value, before)
    shifted, _ = diagnostic.body_region_mask(value * 3 + 7)
    assert np.array_equal(body, shifted['body_mask'])  # No assumed HU zero point.


def test_body_mask_reports_cropped_lateral_fov_without_eroding_boundary():
    value = body_phantom()[:, :, 18:]
    masks, metadata = diagnostic.body_region_mask(value)
    assert metadata['touches_lateral_fov']
    assert masks['body_mask'][0, 13, 0] and masks['body_mask'][-1, 13, 0]


@pytest.mark.parametrize('value', [np.zeros((8, 8, 8)), np.full((8, 8, 8), np.nan), np.ones((8, 8))])
def test_body_mask_rejects_uninformative_or_invalid_input(value):
    with pytest.raises(ValueError):
        diagnostic.body_region_mask(value)


def test_body_diagnostic_exports_existing_snapshot_without_training(prepared, monkeypatch):
    suite, _, tissue = prepared
    complete_inference(suite, tissue)
    before = {p: arch.digest(p) for p in suite.rglob('*') if p.is_file()}
    monkeypatch.setattr(diagnostic.full, 'prepare', lambda *_: pytest.fail('Unexpected preparation'))
    monkeypatch.setattr(diagnostic.semantic, 'infer', lambda *_: pytest.fail('Unexpected inference'))
    monkeypatch.setattr(diagnostic.arch, 'run', lambda *_: pytest.fail('Unexpected training'))
    report = diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--diagnose-body']))
    assert not report['uses_ground_truth'] and not report['applied_to_training']
    assert all(arch.digest(p) == sha for p, sha in before.items())
    assert {p.name for p in suite.rglob('*') if p.is_file() and p not in before} == {
        'body_masks.npz', 'body_mask_preview.png', 'body_mask_report.json'}
    masks = np.load(report['masks'], allow_pickle=False)
    body = masks['body_mask']
    for index, label in enumerate(('bone', 'soft_tissue')):
        support = (tissue[index].numpy() > 0) & masks['legacy_foreground']
        coverage = report['semantic_coverage'][label]
        assert coverage['inside_body_voxels'] == int((support & body).sum())
        assert coverage['body_fraction'] == pytest.approx((support & body).sum() / body.sum())


def test_body_sampling_is_spatial_and_excludes_every_previously_queried_position():
    body = np.zeros((24, 32, 32), dtype=bool)
    body[:, 4:28, 4:28] = True
    meta = dict(axis='axial', slice_index=8, volume_shape=list(body.shape),
                case_name='abdomen', view_num=6, tissue_grid_size=4)
    results = [dict(metadata=meta, queries=[
        dict(metadata=meta, targets=[dict(cell_id=5)], status='ok', raw='unknown'),
        dict(metadata=meta, targets=[dict(cell_id=6)], status='failed', raw=''),
        dict(metadata=meta, targets=[dict(cell_id=9)], status='ok', raw='soft_tissue', confidence=.1)])]
    queried = diagnostic._queried_body_cells(results, body.shape, 4, 'abdomen', 6)
    assert queried == {(8, 5), (8, 6), (8, 9)}
    first = diagnostic.body_sampling_positions(body, queried, grid=4, stride=4, count=16)
    changed = copy.deepcopy(results)
    for query in changed[0]['queries']:
        query.update(raw='bone', confidence=1., status='ok')
    assert queried == diagnostic._queried_body_cells(changed, body.shape, 4, 'abdomen', 6)
    assert first == diagnostic.body_sampling_positions(body.copy(), queried, grid=4, stride=4, count=16)
    assert not first['uses_tissue_labels'] and not first['uses_intensity_ranking']
    positions = {(s['z'], s['cell_id']) for s in first['samples']}
    assert len(positions) == 16 and not (positions & queried)
    assert len({s['z'] for s in first['samples']}) >= 3
    for sample in first['samples']:
        assert body[tuple(sample['center_zyx'])]
        y0, x0, y1, x1 = sample['bounds_yx']
        assert sample['body_fraction'] == pytest.approx(body[sample['z'], y0:y1, x0:x1].mean())
        assert sample['body_fraction'] >= .5
    all_positions = diagnostic.body_sampling_positions(body, set(), grid=4, stride=4, count=1000)
    visited = {(s['z'], s['cell_id']) for s in all_positions['samples']}
    assert len(visited) == all_positions['candidate_count']
    assert diagnostic.body_sampling_positions(body, visited, grid=4, stride=4)['selected_samples'] == 0
    with pytest.raises(ValueError, match='geometry'):
        diagnostic._queried_body_cells(results, body.shape, 8, 'abdomen', 6)
    with pytest.raises(ValueError, match='targets'):
        diagnostic._queried_body_cells([dict(metadata=meta)], body.shape, 4, 'abdomen', 6)


def test_body_sampling_plan_reuses_mask_answers_and_fixed_plan(prepared, monkeypatch):
    suite, context, tissue = prepared
    manifest = complete_inference(suite, tissue)
    diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--diagnose-body']))
    with np.load(suite/'diagnostics/body_region/body_masks.npz') as saved:
        body = saved['body_mask']
    old, = diagnostic.body_sampling_positions(body, set(), grid=8, stride=4, count=1)['samples']
    meta = dict(axis='axial', slice_index=old['z'], volume_shape=list(body.shape),
                case_name='abdomen', view_num=6, tissue_grid_size=8)
    raw_path = suite/'localization/medgemma_raw.json'
    arch.dump_json(raw_path, [dict(metadata=meta, queries=[
        dict(metadata=meta, targets=[dict(cell_id=old['cell_id'])], status='ok', raw='unknown')])])
    manifest['artifact_sha256']['localization/medgemma_raw.json'] = arch.digest(raw_path)
    arch.dump_json(suite/'manifest.json', manifest)
    before = {p: arch.digest(p) for p in suite.rglob('*') if p.is_file()}
    monkeypatch.setattr(diagnostic.full, 'prepare', lambda *_: pytest.fail('Unexpected preparation'))
    monkeypatch.setattr(diagnostic.semantic, 'infer', lambda *_: pytest.fail('Unexpected classification'))
    monkeypatch.setattr(diagnostic.arch, 'run', lambda *_: pytest.fail('Unexpected training'))
    args = diagnostic.parse_args(['--suite', str(suite), '--plan-body-sampling',
                                  '--new-samples', '12', '--sampling-stride', '4'])
    first = diagnostic.run(args)
    assert first['selected_samples'] == 12 and first['previous_unique_queries'] == 1
    assert old['id'] not in {s['id'] for s in first['samples']}
    assert all(arch.digest(p) == sha for p, sha in before.items())
    outputs = {p: arch.digest(p) for p in suite.rglob('*') if p.is_file() and p not in before}
    assert {p.name for p in outputs} == {'sampling_plan.json', 'sampling_preview.png'}
    assert diagnostic.run(args) == first
    assert all(arch.digest(p) == sha for p, sha in outputs.items())
    args.new_samples = 13
    with pytest.raises(ValueError, match='fixed plan'):
        diagnostic.run(args)
    assert all(arch.digest(p) == sha for p, sha in outputs.items())
    args.new_samples = 12
    (suite/'diagnostics/body_region/body_masks.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='does not match'):
        diagnostic.run(args)


@pytest.mark.parametrize('raw', [
    '{"label":"bone","confidence":1}',
    '{"assessable":true,"structure_visibility":true,"artifact_interference":0,"confidence":1}',
    '{"assessable":true,"structure_visibility":NaN,"artifact_interference":0,"confidence":1}',
    '{"assessable":false,"structure_visibility":0,"artifact_interference":null,"confidence":0}',
    '{"assessable":false,"structure_visibility":null,"artifact_interference":null,"confidence":0.1}',
    '{"assessable":true,"structure_visibility":1,"artifact_interference":0,"confidence":1,"confidence":0}',
    'Here is my answer: {"assessable":false}',
])
def test_body_assessment_rejects_invalid_scores_and_old_classes(raw):
    assert diagnostic._body_assessment_result(raw)['status'] == 'invalid_response'


def test_body_assessment_parses_only_final_answer():
    answer = dict(assessable=True, structure_visibility=.6, artifact_interference=.4, confidence=.7)
    raw = '<unused94>thought\n{"assessable":false}<unused95>```json\n' + json.dumps(answer) + '\n```'
    assert diagnostic.parse_body_assessment(raw) == answer
    abstain = dict(assessable=False, structure_visibility=None, artifact_interference=None, confidence=0)
    assert diagnostic._body_assessment_result(json.dumps(abstain)) == dict(status='abstained', assessment=abstain)


@pytest.mark.parametrize('raw,hit,ended,reason,retry', [
    ('<unused94>thought\nUnfinished draft, visibility: 0.', True, False, 'token_limit_before_final', True),
    ('<unused94>thought\nUnfinished draft', False, False, 'missing_final_boundary', False),
    ('<unused94>thought\nUnfinished draft', True, True, 'missing_final_boundary', False),
    ('<unused94>thought\ndraft<unused95>```json\n{"assessable":true,', True, False, 'token_limit_in_final_json', True),
    ('{"assessable":true,', True, False, 'token_limit_in_final_json', True),
    ('{"assessable":true}', True, False, 'invalid_format_or_schema', False),
])
def test_body_diagnosis_distinguishes_truncation_from_invalid_answers(raw, hit, ended, reason, retry):
    result = dict(diagnostic._body_assessment_result(raw), raw=raw,
        raw_with_special_tokens=raw + ('<end_of_turn>' if ended else ''),
        metadata=dict(generated_tokens=256, generation_hit_token_limit=hit))
    actual = diagnostic._body_response_diagnosis(result)
    assert actual['reason'] == reason and actual['retryable_truncation'] == retry
    assert actual['generated_tokens'] == 256


@pytest.mark.parametrize('outcome', ['assessed', 'still_truncated', 'oom'])
def test_body_recovers_only_truncated_replies_once_with_originals_preserved(prepared, monkeypatch, outcome):
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    suite, _, tissue = prepared
    complete_inference(suite, tissue)
    diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--diagnose-body']))
    plan = diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--plan-body-sampling',
                                               '--new-samples', '4', '--sampling-stride', '4']))
    calls = []
    monkeypatch.setattr(MedGemmaLocalizer, 'load', lambda *_: None)
    monkeypatch.setattr(MedGemmaLocalizer, 'release', lambda *_: None)
    monkeypatch.setattr(diagnostic.semantic, 'model_fingerprint', lambda *_: {})
    assessed = json.dumps(dict(assessable=True, structure_visibility=.6, artifact_interference=.4, confidence=.7))
    abstained = json.dumps(dict(assessable=False, structure_visibility=None, artifact_interference=None, confidence=0))
    truncated = '<unused94>thought\nUnfinished draft, visibility: 0.'

    def generate(localizer, query):
        limit = localizer.config.max_new_tokens
        calls.append((query['metadata']['slice_index'], query['metadata']['cell_id'], limit))
        if len(calls) <= 4:
            raw = [truncated, assessed, abstained, '{"assessable":true}'][len(calls) - 1]
        else:
            if outcome == 'oom' and len(calls) == 5:
                raise RuntimeError('simulated recovery OOM')
            raw = truncated if outcome == 'still_truncated' else assessed
        hit = raw == truncated
        query['metadata'].update(generated_tokens=limit if hit else 29, generation_hit_token_limit=hit)
        query['raw_with_special_tokens'] = raw if hit else raw + '<end_of_turn>'
        return raw

    monkeypatch.setattr(diagnostic, '_predict_body_assessment', generate)
    args = diagnostic.parse_args(['--suite', str(suite), '--infer-body-sampling'])
    diagnostic.run(args)
    directory = suite/'body_sampling_v1'
    first_path = directory/'queries'/plan['samples'][0]['id']/'attempt_001/result.json'
    # Older saved receipts lack the newly recorded generation settings.
    first = json.loads(first_path.read_text())
    first.pop('generation')
    arch.dump_json(first_path, first)
    old = {p: arch.digest(p) for p in directory.rglob('*') if p.is_file() and p.name != 'assessment_results.json'}
    report = diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--diagnose-body-assessment']))
    assert report['status_counts'] == {'invalid_response': 2, 'assessed': 1, 'abstained': 1}
    assert report['reason_counts']['token_limit_before_final'] == 1
    assert report['eligible_256_to_1024'] == 1 and report['eligible_ids'] == [plan['samples'][0]['id']]
    assert len(calls) == 4
    diagnostic.run(args)  # Plain rerun never resubmits even the token-limited reply.
    assert len(calls) == 4
    args.retry_truncated = True
    args.dry_run = True
    diagnostic.run(args)
    assert len(calls) == 4
    args.dry_run = False
    if outcome == 'oom':
        with pytest.raises(RuntimeError, match='recovery OOM'):
            diagnostic.run(args)
        with pytest.raises(RuntimeError, match='retry-failed'):
            diagnostic.run(args)
        args.retry_failed = True
    result = diagnostic.run(args)
    assert all(arch.digest(p) == sha for p, sha in old.items())
    assert result['status_counts']['invalid_response'] == (2 if outcome == 'still_truncated' else 1)
    assert result['results'][0]['generation']['max_new_tokens'] == 1024
    assert all(c == (plan['samples'][0]['z'], plan['samples'][0]['cell_id'], 1024) for c in calls[4:])
    calls_before = len(calls)
    diagnostic.run(args)
    assert len(calls) == calls_before  # No further budget increase, even after another truncation.
    assert calls_before == (6 if outcome == 'oom' else 5)
    first['result']['raw'] += 'changed'
    arch.dump_json(first_path, first)
    with pytest.raises(ValueError, match='Original token-limited response changed'):
        diagnostic.run(args)


def test_body_inference_uses_saved_positions_resumes_and_preserves_history(prepared, monkeypatch):
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    suite, _, tissue = prepared
    complete_inference(suite, tissue)
    diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--diagnose-body']))
    plan = diagnostic.run(diagnostic.parse_args(['--suite', str(suite), '--plan-body-sampling',
                                               '--new-samples', '4', '--sampling-stride', '4']))
    before = {p: arch.digest(p) for p in suite.rglob('*') if p.is_file()}
    monkeypatch.setattr(diagnostic.full, 'prepare', lambda *_: pytest.fail('No training preparation'))
    monkeypatch.setattr(diagnostic.semantic, 'infer', lambda *_: pytest.fail('No tissue classification'))
    monkeypatch.setattr(diagnostic.arch, 'run', lambda *_: pytest.fail('No training'))
    monkeypatch.setattr(diagnostic.semantic, 'model_fingerprint', lambda *_: {})
    loads, calls = [], []
    monkeypatch.setattr(MedGemmaLocalizer, 'load', lambda self: loads.append(self.config.medgemma_device))
    monkeypatch.setattr(MedGemmaLocalizer, 'release', lambda *_: None)
    answer = dict(assessable=True, structure_visibility=.6, artifact_interference=.4, confidence=.7)
    abstain = dict(assessable=False, structure_visibility=None, artifact_interference=None, confidence=0)

    def generate(localizer, query):
        calls.append((query['metadata']['slice_index'], query['metadata']['cell_id']))
        assert query['image'].size == (384, 384)
        if len(calls) == 2:
            raise RuntimeError('simulated CUDA out of memory')
        return json.dumps(abstain if len(calls) == 3 else answer) if len(calls) != 4 else 'invalid reply'

    monkeypatch.setattr(diagnostic, '_predict_body_assessment', generate)
    args = diagnostic.parse_args(['--suite', str(suite), '--infer-body-sampling', '--inference-gpu', '2'])
    args.dry_run = True
    diagnostic.run(args)
    assert not calls and not loads
    assert not (suite/'body_sampling_v1/inference_manifest.json').exists()
    args.dry_run = False
    with pytest.raises(RuntimeError, match='simulated CUDA'):
        diagnostic.run(args)
    partial = json.loads((suite/'body_sampling_v1/assessment_results.json').read_text())
    assert partial['status_counts'] == {'assessed': 1, 'failed': 1, 'pending': 2}
    assert not (suite/'active_run.lock').exists()
    with pytest.raises(RuntimeError, match='retry-failed'):
        diagnostic.run(args)
    assert len(calls) == 2
    args.retry_failed = True
    result = diagnostic.run(args)
    assert result['complete'] and result['status_counts'] == {'assessed': 2, 'abstained': 1, 'invalid_response': 1}
    positions = [(s['z'], s['cell_id']) for s in plan['samples']]
    assert calls == positions[:2] + positions[1:]
    assert loads == ['cuda:0', 'cuda:0']
    assert all(arch.digest(p) == sha for p, sha in before.items())
    monkeypatch.setattr(MedGemmaLocalizer, 'load', lambda *_: pytest.fail('Completed queries must be skipped'))
    monkeypatch.setattr(diagnostic.semantic, 'model_fingerprint', lambda *_: pytest.fail('No weights needed for reuse'))
    assert diagnostic.run(args) == result
    assert len(calls) == 5
    changed = copy.deepcopy(plan)
    changed['samples'][0]['bounds_yx'][0] += 1
    arch.dump_json(suite/'body_sampling_v1/sampling_plan.json', changed)
    with pytest.raises(ValueError, match='sampling plan or inputs changed'):
        diagnostic.run(args)
    arch.dump_json(suite/'body_sampling_v1/sampling_plan.json', plan)
    receipt_path = suite/'body_sampling_v1/queries'/plan['samples'][0]['id']/'attempt_001/result.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['status'] = 'running'
    arch.dump_json(receipt_path, receipt)
    with pytest.raises(RuntimeError, match='finished failed generation'):
        diagnostic.run(args)


def test_body_generator_uses_new_prompt_one_image_greedy_and_turn_stop():
    from PIL import Image
    calls = {}

    class Inputs(dict):
        def to(self, device):
            assert device == 'cpu'
            return self

    class Processor:
        tokenizer = SimpleNamespace(get_vocab=lambda: {'<end_of_turn>': 77})

        def apply_chat_template(self, messages, **kwargs):
            calls['messages'] = messages
            assert kwargs == dict(add_generation_prompt=True, tokenize=False)
            return 'chat-template'

        def __call__(self, **kwargs):
            assert len(kwargs['images']) == 1 and kwargs['do_pan_and_scan'] is False
            return Inputs(input_ids=torch.tensor([[1, 2]]), pixel_values=torch.ones(1, 3, 4, 4))

        def decode(self, tokens, skip_special_tokens):
            assert tokens.tolist() == [42, 77]
            return 'raw' if skip_special_tokens else 'raw<end_of_turn>'

    class Model:
        dtype = torch.bfloat16
        generation_config = SimpleNamespace(eos_token_id=1)

        def generate(self, **kwargs):
            calls['generation'] = kwargs
            assert not torch.is_grad_enabled()
            return torch.tensor([[1, 2, 42, 77]])

    localizer = SimpleNamespace(processor=Processor(), model=Model(),
        config=SimpleNamespace(medgemma_device='cpu', max_new_tokens=256))
    query = dict(image=Image.new('RGB', (384, 384)), metadata={})
    assert diagnostic._predict_body_assessment(localizer, query) == 'raw'
    assert calls['messages'][0]['content'][1]['text'] == diagnostic.BODY_ASSESSMENT_PROMPT
    assert calls['generation']['eos_token_id'] == [1, 77]
    assert calls['generation']['do_sample'] is False and calls['generation']['num_return_sequences'] == 1
    assert calls['generation']['pixel_values'].dtype == torch.bfloat16
    assert query['raw_with_special_tokens'] == 'raw<end_of_turn>'
    assert query['metadata']['generated_tokens'] == 2


def test_body_reconstruction_targets_use_geometry_only_and_never_repeat():
    body = np.ones((16, 16, 16), dtype=bool)
    body[:, 3:6, 3:6] = False
    plan = diagnostic.body_sampling_positions(body, set(), grid=4, stride=4, count=8)
    plan['shape_zyx'] = list(body.shape)
    first = diagnostic.body_reconstruction_targets(body, plan, events=3, per_cell=4)
    assert first == diagnostic.body_reconstruction_targets(body.copy(), plan, events=3, per_cell=4)
    assert [len(ids) for ids in first] == [32, 32, 32]
    ids = np.concatenate(first)
    assert len(np.unique(ids)) == len(ids) and body.reshape(-1)[ids].all()
    assert set(first[0]) >= {np.ravel_multi_index(s['center_zyx'], body.shape) for s in plan['samples']}
    state = np.random.get_state()
    diagnostic.body_reconstruction_targets(body, plan, events=3, per_cell=4)
    assert np.array_equal(np.random.get_state()[1], state[1])


@pytest.mark.parametrize('outcome', ['accept', 'reject', 'exception'])
def test_body_reconstruction_preserves_budget_and_rolls_back_rejected_moves(monkeypatch, tmp_path, outcome):
    from test_budgeted_allocation import fixture, snapshot_state, assert_state_equal
    from med_guidance.regional_allocation import project_volume
    manager, grid, projector, observed = fixture(monkeypatch, tmp_path)
    model = manager.model
    before = snapshot_state(model, manager.tracker)
    body = np.ones((8, 8, 8), dtype=bool)
    settings = dict(protocol='body_sampling_reallocation_v1', first_step=5100, last_step=5100,
                    interval=100, max_slots=1)
    logs = []
    controller = diagnostic.BodySamplingReconstruction(body, [[73]], manager.training_config, settings, logs.append)
    # The real budget assertion uses this fixture's six Gaussian rows.
    original = model.grid_sample
    if outcome != 'accept':
        def render(g):
            if not torch.equal(model.get_xyz, before[0][0]):
                if outcome == 'exception':
                    raise RuntimeError('fixture actual render failure')
                return original(g) * 0 + 100
            return original(g)
        model.grid_sample = render
    if outcome == 'exception':
        with pytest.raises(RuntimeError, match='actual render failure'):
            controller(model, grid, projector, observed, 5100)
    else:
        controller(model, grid, projector, observed, 5099)
        assert not logs
        controller(model, grid, projector, observed, 5100)
        assert len(logs) == 1 and logs[0]['count_before'] == logs[0]['count_after'] == 6
        if outcome == 'accept':
            assert logs[0]['moved'] == 1 and logs[0]['actual_projection_mse_after'] < logs[0]['projection_mse_before']
            assert torch.allclose(model.get_xyz[0], grid.reshape(-1, 3)[73])
            for group in model.optimizer.param_groups:
                assert not model.optimizer.state[group['params'][0]]['exp_avg'][0].any()
        else:
            assert logs[0]['moved'] == 0
        with pytest.raises(RuntimeError, match='exactly once'):
            controller(model, grid, projector, observed, 5100)
    if outcome != 'accept':
        assert_state_equal(before, model, manager.tracker)


def volume():
    result = torch.zeros((16, 16, 16))
    result[:, 4:8, 4:8] = 1.
    result[:, 4:8, 8:12] = .4
    return result


def answer(z, cells):
    raw = json.dumps(dict(index_base=0, cells=cells))
    items, accepted, rejected = parse_cells(raw, config())
    return dict(raw=raw, status='ok', raw_rois=items, rois=accepted, rejected_rois=rejected,
        metadata=dict(axis='axial', slice_index=z, volume_shape=[16]*3, tissue_grid_size=4,
                      case_name='abdomen', view_num=6))


@pytest.mark.parametrize('mode,stage', [
    ('missing', 'no_parsed_class_labels'),
    ('low_confidence', 'confidence_or_label_filter'),
    ('disagreement', 'adjacent_consensus_or_conflict_filter'),
    ('air', 'air_gate'),
    ('valid', 'retained'),
])
def test_locates_stage_where_a_class_disappears_without_filling_it(mode, stage):
    cells = [[5, 'bone', .9], [6, 'soft_tissue', .9]]
    if mode == 'missing':
        cells = cells[1:]
    if mode == 'low_confidence':
        cells[0][2] = .4
    results = [answer(4, cells), answer(8, cells)]
    if mode == 'disagreement':
        results[1] = answer(8, [[5, 'unknown', .9], [6, 'soft_tissue', .9]])
    reference = volume()
    if mode == 'air':
        reference[:, 4:8, 4:8] = 0
    before = copy.deepcopy(results)
    report = diagnostic.analyze_tissue_results(results, reference, config())
    assert report['classes']['bone']['outcome'] == stage
    assert report['classes']['soft_tissue']['outcome'] == 'retained'
    assert report['both_classes_retained'] == (mode == 'valid')
    if mode != 'valid':
        assert report['classes']['bone']['after_air_gate_voxels'] == 0
        assert 'Both bone and soft_tissue' in report['validation_error']
    assert results == before


def test_isolated_labels_are_not_extrapolated_across_missing_slices():
    cells = [[5, 'bone', .9], [6, 'soft_tissue', .9]]
    report = diagnostic.analyze_tissue_results([answer(4, cells), answer(12, cells)], volume(), config())
    assert not report['both_classes_retained']
    assert all(item['consensus_voxels'] == 0 for item in report['classes'].values())


def write_saved_patch_answers(suite):
    from med_guidance.slice_sampler import sample_slices
    from med_guidance.tissue_single import parse_single_reply
    cfg = yaml.safe_load((suite/'inference.yaml').read_text())
    guidance = GuidanceConfig.from_dict(cfg['med_guidance'])
    reference = np.load(suite/'snapshot/intermediate_volume.npy')
    records = sample_slices(reference, cfg['data'], cfg['num_proj'], guidance)
    results = []
    for record in records:
        queries, raw_rois, accepted, rejected = [], [], [], []
        for cell, label in ((5, 'bone'), (6, 'soft_tissue')):
            # Each query has its own final-answer boundary, just as in the real logs.
            raw = '<unused94>thought\ndraft not used<unused95>```json\n' + json.dumps(
                dict(label=label, confidence=.9)) + '\n```'
            targets = [dict(cell_id=cell)]
            items, rois, blocked = parse_single_reply(raw, targets, guidance)
            queries.append(dict(raw=raw, targets=targets, status='ok', raw_rois=items, rois=rois,
                rejected_rois=blocked, metadata=dict(tissue_query_mode='single_patch')))
            raw_rois.extend(items)
            accepted.extend(rois)
            rejected.extend(blocked)
        results.append(dict(metadata=record['metadata'], status='ok', queries=queries,
            raw='\n\n'.join(query['raw'] for query in queries), raw_rois=raw_rois,
            rois=accepted, rejected_rois=rejected))
    path = suite/'localization/medgemma_raw.json'
    path.parent.mkdir()
    arch.dump_json(path, results)
    return path


def test_full_diagnostic_reparses_per_query_on_cpu_and_preserves_evidence(prepared, monkeypatch):
    from med_guidance.medgemma_localizer import MedGemmaLocalizer
    suite = prepared[0]
    write_saved_patch_answers(suite)
    before = {path: arch.digest(path) for path in suite.rglob('*') if path.is_file()}
    monkeypatch.setattr(MedGemmaLocalizer, 'load', lambda *_: pytest.fail('No model load'))
    monkeypatch.setattr(MedGemmaLocalizer, 'infer_slices', lambda *_: pytest.fail('No inference'))
    monkeypatch.setattr(arch, 'run', lambda *_: pytest.fail('No training'))
    report = diagnostic.diagnose_tissue(SimpleNamespace(suite=suite))
    assert report['complete_sampling']
    # The 24^3 fixture has one sampled slice at stride 16: no adjacent agreement.
    assert report['conclusion'] == 'insufficient_two_class_evidence'
    assert report['reparsed']['summary']['accepted_labels'] == {'bone': 1, 'soft_tissue': 1}
    assert report['saved']['classes'] == report['reparsed']['classes']
    assert all(arch.digest(path) == sha for path, sha in before.items())
    assert (suite/'diagnostics/tissue_support_report.json').is_file()
    assert not (suite/'localization/tissue_volume.npy').exists()
    assert not (suite/'priors').exists()


def test_diagnostic_rejects_answers_from_another_scene(prepared):
    suite = prepared[0]
    path = write_saved_patch_answers(suite)
    raw = json.loads(path.read_text())
    raw[0]['metadata']['case_name'] = 'chest'
    arch.dump_json(path, raw)
    with pytest.raises(ValueError, match='metadata differs'):
        diagnostic.diagnose_tissue(SimpleNamespace(suite=suite))
    assert not (suite/'diagnostics').exists()

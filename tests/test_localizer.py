import json
import pytest
from PIL import Image
from med_guidance.guidance_config import GuidanceConfig
from med_guidance.medgemma_localizer import (filter_rois, parse_rois, prompt_for,
                                             MedGemmaLocalizer)

ROI = dict(structure_name='unspecified visible structure', category='bone', confidence=0.8,
           importance=0.6, bbox_2d=[100, 200, 500, 700])


def test_strict_json_and_one_safe_fence_repair():
    text = json.dumps({'structures': [ROI]})
    assert parse_rois(text) == [ROI]
    assert parse_rois('```json\n' + text + '\n```') == [ROI]
    for invalid in ('explanation ' + text, '{"structures": [NaN]}', '__import__("os")',
                    json.dumps({'structures': [dict(ROI, confidence=2)]}),
                    json.dumps({'structures': [dict(ROI, bbox_2d=[0, 0, 1, 1001])]})):
        with pytest.raises(ValueError):
            parse_rois(invalid)


def test_bad_slice_does_not_abort_other_slices():
    class FakeLocalizer(MedGemmaLocalizer):
        def load(self):
            pass
        def predict_text(self, record):
            return 'bad' if record['metadata']['index'] == 0 else json.dumps({'structures': [ROI]})
    records = [dict(image=Image.new('RGB', (16, 16)), metadata=dict(index=i)) for i in range(2)]
    result = FakeLocalizer(GuidanceConfig()).infer_slices(records)
    assert [item['status'] for item in result] == ['skipped', 'ok']
    assert result[1]['rois'] == [ROI]


def test_medgemma_final_answer_takes_precedence_over_draft_json():
    draft = json.dumps({'structures': [dict(ROI, structure_name='draft_only')]})
    final = json.dumps({'structures': [ROI]})
    raw = '<unused94>thought\n' + draft + '\n<unused95>```json\n' + final + '\n```'
    assert parse_rois(raw) == [ROI]
    # An empty final answer must not be replaced by nonempty reasoning content.
    assert parse_rois('<unused94>thought\n' + draft + '<unused95>{"structures": []}') == []


@pytest.mark.parametrize('suffix', [
    '',  # Missing answer boundary: the reasoning contains a complete but unusable draft.
    '<unused95>',
    '<unused95>```json\n{"structures": [{"structure_name": "truncated',
    '<unused95>{"structures": []}<unused95>{"structures": []}',
    '<unused95>Here is the result: {"structures": []}',
])
def test_incomplete_or_ambiguous_answers_never_fall_back_to_reasoning(suffix):
    draft = json.dumps({'structures': [ROI]})
    with pytest.raises(ValueError):
        parse_rois('<unused94>thought\n' + draft + suffix)


def test_prompt_does_not_anchor_full_frame_and_includes_slice_context():
    prompt = prompt_for(dict(metadata=dict(axis='coronal', slice_index=64)))
    assert 'coronal slice (index 64)' in prompt
    assert '[0, 0, 1000, 1000]' not in prompt
    assert 'less than 80%' in prompt


def test_roi_policy_rejects_broad_low_confidence_and_artifact_outputs():
    broad = dict(ROI, bbox_2d=[0, 0, 1000, 1000])
    low = dict(ROI, confidence=.49)
    artifact = dict(ROI, category='artifact')
    accepted, rejected = filter_rois([ROI, broad, low, artifact], GuidanceConfig())
    assert accepted == [ROI]
    assert [item['reasons'] for item in rejected] == [
        ['box_too_large'], ['low_confidence'], ['rejected_category']]


def test_context_prompt_and_closed_abdomen_vocabulary():
    cfg = GuidanceConfig(semantic_axis_mode='axial_context', semantic_context_radius=2,
        semantic_allowed_structures=('liver','spleen'), roi_max_area_fraction=.5)
    record = dict(image=Image.new('RGB',(16,16)), context_images=[Image.new('RGB',(16,16)) for _ in range(5)],
                  metadata=dict(center_context_position=2))
    prompt = prompt_for(record, cfg)
    assert 'number 3 of 5' in prompt and 'liver, spleen' in prompt
    liver = dict(ROI, structure_name='liver', category='anatomy')
    bad = dict(ROI, structure_name='brain', category='bone')
    accepted, rejected = filter_rois([liver,bad], cfg)
    assert accepted == [liver]
    assert rejected[0]['reasons'] == ['invalid_category','unlisted_structure']

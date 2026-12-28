from types import SimpleNamespace

import pytest

from med_guidance.guidance_config import GuidanceConfig
from med_guidance.medgemma_localizer import prompt_for
from med_guidance.scene_context import scene_context
from med_guidance.slice_sampler import sample_slices
from med_guidance.tissue_patches import prepare_queries
from test_tissue_guidance import config, reference


@pytest.mark.parametrize('scene,header',[
    ('head','HEAD / CRANIAL CT'),
    ('abdomen','ABDOMEN CT'),
    ('jaw','JAW / MAXILLOFACIAL CT'),
    ('foot','FOOT CT'),
    ('chest','CHEST / THORACIC CT'),
])
@pytest.mark.parametrize('mode',['global_grid','patch_batches','single_patch','legacy_axial'])
def test_dataset_region_reaches_every_prompt_path(scene,header,mode):
    if mode=='legacy_axial':
        cfg = GuidanceConfig(semantic_axis_mode='axial_context',semantic_context_radius=1,
            semantic_allowed_structures=('bone',),slice_stride=4)
    else:
        cfg = config(tissue_query_mode=mode,tissue_patch_max_cells=4)
    record = sample_slices(reference(),scene,6,cfg)[1]
    if mode=='single_patch':
        from med_guidance.tissue_single import plan_records
        record = plan_records([record],cfg)[0]
    if mode in ('patch_batches','single_patch'):
        record = prepare_queries(record,cfg)[0]
    text = prompt_for(record,cfg)
    assert header in text
    if scene!='abdomen':
        assert 'abdomen CT reconstruction' not in text
        assert 'ABDOMEN CT' not in text
    assert 'not proof' in text and 'unknown' in text


def test_missing_scene_does_not_default_to_abdomen_and_names_normalize():
    assert scene_context(' HEAD ')==scene_context('head')
    text = scene_context(None)
    assert 'No verified anatomical region' in text
    assert 'ABDOMEN CT' not in text


def test_context_revision_invalidates_shared_prior_identity(monkeypatch):
    from med_guidance import scene_context as context_module
    from med_guidance.semantic_reference import reference_identity
    manager = SimpleNamespace(config=config(),training_config=dict(data='abdomen'),iteration=5000)
    previous = reference_identity(manager)
    monkeypatch.setattr(context_module,'SCENE_CONTEXT_VERSION',context_module.SCENE_CONTEXT_VERSION+1)
    assert reference_identity(manager)!=previous

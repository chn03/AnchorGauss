import importlib.util
from pathlib import Path
from med_guidance.guidance_config import GuidanceConfig


def test_all_105_ablation_cases_and_phase_flags():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'make_experiment.py'
    spec = importlib.util.spec_from_file_location('make_experiment', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for anatomy in ('abdomen', 'chest', 'foot', 'head', 'jaw'):
        for views in (6, 8, 10):
            for ablation in module.ABLATIONS:
                config = module.make_config(anatomy, views, ablation)
                assert config['num_proj'] == views and config['data'] == anatomy
                assert config['img_size'] == [128, 128, 128]
                assert GuidanceConfig.from_dict(config['med_guidance']).enabled == (ablation != 'B0')
    for phase in range(2, 13):
        cfg = module.make_config('abdomen', 6, phase=phase)['med_guidance']
        assert cfg['use_confidence_gate'] == (phase >= 9)
        assert cfg['recycle_enabled'] == (phase >= 10)

"""Generate an explicit phase/ablation config without editing baseline configs."""
import argparse
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from med_guidance.guidance_config import GuidanceConfig

ABLATIONS = {
    'B0': dict(enabled=False),
    'B1': dict(phase=3, semantic_enabled=False, confidence_enabled=False, use_confidence_gate=False, recycle_enabled=False),
    'B2': dict(phase=9, semantic_enabled=False, recycle_enabled=False),
    'B3': dict(phase=10, semantic_enabled=False, recycle_mode='random'),
    'B4': dict(phase=11, semantic_enabled=False, recycle_mode='structural'),
    'B5': dict(phase=12, recycle_mode='semantic'),
    'B6': dict(phase=12, recycle_mode='semantic_structural'),
}


def make_config(anatomy, views, ablation='B6', phase=None, model_path=None, model_python=None):
    baseline = ROOT / 'configs' / f'{anatomy}_{views}.yaml'
    config = yaml.safe_load(baseline.read_text(encoding='utf-8-sig'))
    guidance = GuidanceConfig(enabled=True).to_dict()
    guidance.update(ABLATIONS[ablation])
    if phase is not None:
        guidance.update(enabled=True, phase=phase, probation_enabled=phase >= 3,
                        semantic_enabled=phase in (5, 6, 7, 8, 9, 12), confidence_enabled=phase >= 8,
                        use_confidence_gate=phase >= 9, recycle_enabled=phase >= 10,
                        recycle_mode='random' if phase == 10 else ('structural' if phase == 11 else 'semantic_structural'))
    if model_path is not None:
        guidance['model_path'] = model_path
    if model_python is not None:
        guidance['model_python'] = model_python
    config['med_guidance'] = GuidanceConfig.from_dict(guidance).to_dict()
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--anatomy', choices=['abdomen', 'chest', 'foot', 'head', 'jaw'], default='abdomen')
    parser.add_argument('--views', type=int, choices=[6, 8, 10], default=6)
    parser.add_argument('--ablation', choices=list(ABLATIONS), default='B6')
    parser.add_argument('--phase', type=int, choices=range(2, 13))
    parser.add_argument('--model-path')
    parser.add_argument('--model-python', help='Existing MedGemma environment Python; empty means current process')
    parser.add_argument('--matched-schedule', action='store_true', help='Additional B0 schedule control; not Original 3DGR')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = make_config(args.anatomy, args.views, args.ablation, args.phase, args.model_path, args.model_python)
    if args.matched_schedule:
        if config['med_guidance']['enabled']:
            raise ValueError('--matched-schedule is only for additional B0 control')
        config['freeze_densify_after_low_res'] = False
        config['densify_until_iter'] = config['med_guidance']['densify_stop_iter']
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite config: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()

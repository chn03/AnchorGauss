"""Read-only audit of a completed v2 capacity/TV suite; never launches training."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml


METRICS = ('test/psnr_3d', 'test/ssim_3d', 'test/vol_mse')
TOLERANCE = (1e-5, 1e-6, 1e-8)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_tests(directory):
    tests = {}
    with (Path(directory) / 'train_log.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            if event.get('event') == 'test':
                tests[int(event['global_step'])] = event
    return tests


def receipt_gpu(suite, exp):
    receipts = sorted((suite / 'runs' / f'{exp["id"]}_s{exp["seed"]}').glob('attempt_*/result.json'))
    return read_json(receipts[-1]).get('physical_gpu') if receipts else None


def source_gpu(manifest):
    source = Path(manifest['source_suite'])
    original = read_json(source / 'manifest.json')
    controls = [e for e in original['experiments'] if e['condition'] == 'V0_3dgr'
                and e['scene'] == 'abdomen' and e['views'] == 6
                and e['seed'] == manifest['seeds'][0] and e['repeat'] == 1]
    if len(controls) != 1:
        raise ValueError('Cannot identify one source abdomen/6 V0 receipt')
    return receipt_gpu(source, controls[0])


def pinned_control_valid(manifest):
    pins = manifest.get('external_sha256', {})
    source = Path(manifest['source_suite']).resolve()
    selected = {path: digest for path, digest in pins.items()
                if Path(path).resolve().is_relative_to(source)}
    if len(selected) < 3:
        return None
    for path, expected in selected.items():
        candidate = Path(path)
        if not candidate.is_file():
            return False
        current = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if current != expected:
            return False
    return True


def fork_checks(experiments):
    def same(names, key):
        values = [experiments[name].get(key) for name in names]
        return all(values) and len(set(values)) == 1
    return {
        'growth_branches_share_checkpoint': bool(same(
            ('C3_growth_full', 'T4_growth_edge', 'T5_growth_structure'), 'resume_sha256')),
        'fixed_branches_share_checkpoint': bool(same(
            ('C4_fixed_full', 'T1_fixed_uniform', 'T2_fixed_edge', 'T3_fixed_structure'), 'resume_sha256')),
        'edge_prior_shared_across_capacity': bool(same(
            ('T2_fixed_edge', 'T4_growth_edge'), 'frozen_volume_prior_sha256')),
        'structure_prior_shared_across_capacity': bool(same(
            ('T3_fixed_structure', 'T5_growth_structure'), 'frozen_volume_prior_sha256')),
    }


def audit(suite):
    suite = Path(suite).resolve()
    manifest = read_json(suite / 'manifest.json')
    report = read_json(suite / 'capacity_tv_report.json')
    if manifest.get('kind') != 'v2_capacity_tv':
        raise ValueError('Expected a v2_capacity_tv suite')
    runs = {row['condition']: row for row in report['runs']}
    experiments = {row['condition']: row for row in manifest['experiments']}
    a, b = runs['C1_freeze'], runs['C0_native']
    if a['status'] != 'complete' or b['status'] != 'complete':
        raise ValueError('Need complete C1 and V0 run evidence to audit their comparison')
    config_a = yaml.safe_load((suite / experiments['C1_freeze']['config']).read_text(encoding='utf-8-sig'))
    config_b = yaml.safe_load((suite / experiments['C0_native']['config']).read_text(encoding='utf-8-sig'))
    config_differences = sorted(k for k in config_a.keys() | config_b.keys()
                                if config_a.get(k) != config_b.get(k))
    tests_a, tests_b = read_tests(a['directory']), read_tests(b['directory'])
    for row, tests in ((a, tests_a), (b, tests_b)):
        if (not tests or max(tests) != row.get('stopped_iteration')
                or (row.get('evaluations') is not None
                    and set(map(int, row['evaluations'])) != tests.keys())):
            raise ValueError(f'{row["condition"]} report and training log disagree; regenerate the report')
    # The freeze limits 0-based density iterations to <5000, so its first
    # possible training-step effect is step 5001.
    pre = sorted(s for s in tests_a.keys() & tests_b.keys() if s <= manifest['fork_step'])
    post = sorted(s for s in tests_a.keys() & tests_b.keys() if s > manifest['fork_step'])
    first_difference = None
    max_psnr_gap = None
    for step in pre:
        values_a, values_b = tests_a[step], tests_b[step]
        gaps = [float(values_a[key]) - float(values_b[key]) for key in METRICS]
        gap = abs(gaps[0])
        max_psnr_gap = gap if max_psnr_gap is None else max(max_psnr_gap, gap)
        count_a, count_b = values_a.get('test/gaussian_count'), values_b.get('test/gaussian_count')
        if first_difference is None and (any(abs(value) > tolerance for value, tolerance in zip(gaps, TOLERANCE))
                                         or count_a != count_b):
            first_difference = dict(step=step, delta_psnr_db=gaps[0], delta_ssim=gaps[1],
                                    delta_mse=gaps[2], gaussian_count_C1=count_a,
                                    gaussian_count_V0=count_b)
    hash_a, hash_b = a.get('initial_parameter_sha256'), b.get('initial_parameter_sha256')
    same_initial = (hash_a == hash_b) if hash_a and hash_b else None
    control_pins = pinned_control_valid(manifest)
    checks = fork_checks(experiments)
    result = dict(
        V0=dict(status=b['status'], stopped_step=b.get('stopped_iteration'), gpu=source_gpu(manifest),
                initial_parameter_sha256=hash_b),
        C1=dict(status=a['status'], stopped_step=a.get('stopped_iteration'),
                gpu=receipt_gpu(suite, experiments['C1_freeze']), initial_parameter_sha256=hash_a),
        config_differences=config_differences, same_initial_parameters=same_initial,
        source_control_pins_valid=control_pins,
        through_5000_common_evaluations=len(pre), first_through_5000_difference=first_difference,
        max_through_5000_absolute_psnr_gap_db=max_psnr_gap,
        post_5000_common_evaluations=len(post), fork_checks=checks)
    result['C1_freeze_effect_identifiable'] = bool(
        config_differences == ['freeze_densify_after_low_res'] and same_initial is True
        and control_pins is True and pre and first_difference is None and post)
    if first_difference or same_initial is False:
        result['interpretation'] = ('C1 在冻结开关生效前已与 V0 不同；'
                                    '不能把 C1-V0 或 C2-C1 的差值归因于 5000 步后的增密日程。')
    elif not post:
        result['interpretation'] = '5000 步后没有共同评估点，无法从 C1-V0 估计冻结增密的效果。'
    elif result['C1_freeze_effect_identifiable']:
        result['interpretation'] = 'C1 与 V0 到 5000 步一致；可以用后续共同评估点检查冻结开关。'
    else:
        result['interpretation'] = '来源或初始化证据不完整；归因前需核查上面的字段。'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.suite), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

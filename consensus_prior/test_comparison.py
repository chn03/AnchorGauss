"""CPU checks for the comparison contract; torch/ODL/W&B are not required."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from comparison import DESIGN, cached_reference, initialize_volume, write_factorial_report, write_report


class ComparisonTests(unittest.TestCase):
    def test_missing_training_mode_gives_actionable_cli_error(self):
        script = Path(__file__).with_name('train_ct_recon.py')
        result = subprocess.run([sys.executable, str(script), '--output_path', 'unused', '--gpu_ids', '0'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('--gr-pair --r-source-suite DIR', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        template = dict(status='completed', stop_reason='max_iter', max_iter=15000,
            stopped_iteration=15000, best_iteration=7800,
            config=dict(initialization_method='sart_tv', consensus_reference='initialization',
                        consensus_enabled=True, comparison_design=DESIGN, ablation_seed=2027, max_iter=15000),
            initialization=dict(design=DESIGN, consensus_enabled=True,
                observed_sha256='rays', data_sha256='same_input',
                scientific_sources={'training': 'same'}, psnr_3d=20., ssim_3d=.6,
                vol_mse=.01, ray_mse=.001, method_seconds=2., consensus_preparation_seconds=.1),
            final_metrics=dict(psnr_3d=29., ssim_3d=.8, vol_mse=.002))
        template.update({'test/best_psnr_3d': 30., 'test/best_ssim_3d': .9,
                         'test/best_vol_mse': .001})
        self.runs = []
        for method in ('sart_tv', 'fbp'):
            run = copy.deepcopy(template)
            run['config']['initialization_method'] = method
            run['initialization'].update(method=method, reference_method=method,
                initial_sha256=f'{method}_volume', reference_sha256=f'{method}_volume',
                gaussian_parameter_sha256=f'{method}_gaussians',
                sart_tv_solver_seconds=1. if method == 'sart_tv' else 0.)
            run['output_directory'] = str(self.root/method)
            (self.root/method).mkdir()
            self.runs.append(run)
        self.save_runs()

    def save_runs(self):
        for run in self.runs:
            (Path(run['output_directory'])/'train_summary.json').write_text(json.dumps(run))

    def report(self):
        return write_report([r['output_directory'] for r in self.runs], self.root/'report.json')

    def test_report_uses_best_step_metrics_and_runs_without_training_dependencies(self):
        self.runs[0]['test/best_psnr_3d'] = 31.
        self.save_runs()
        report = self.report()
        self.assertEqual(report['delta_sart_tv_minus_fbp']['best_psnr'], 1.)
        self.assertEqual(report['rows'][1]['best_ssim'], .9)
        self.assertTrue((self.root/'report.csv').exists())
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('train_ct_recon.py')),
            '--compare-runs', *[r['output_directory'] for r in self.runs],
            '--comparison-output', str(self.root/'cli.json')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_report_rejects_changed_prior_seed_or_incomplete_horizon(self):
        baseline = copy.deepcopy(self.runs)
        for mutate in (
            lambda run: run['initialization'].update(reference_sha256='different'),
            lambda run: run['config'].update(ablation_seed=999),
            lambda run: run.update(stopped_iteration=5000),
        ):
            self.runs = copy.deepcopy(baseline)
            mutate(self.runs[1])
            self.save_runs()
            with self.assertRaises(ValueError):
                self.report()

    def test_g_initialization_report_labels_backbone_and_rejects_native_control(self):
        for run in self.runs:
            run['config'].update(consensus_enabled=False, growth_comparison_initialization='full')
            run['initialization'].update(consensus_enabled=False, reference_method='none', reference_sha256=None)
        self.save_runs()
        self.assertEqual({row['backbone'] for row in self.report()['rows']}, {'G_full'})
        self.runs[1]['config'].pop('growth_comparison_initialization')
        self.save_runs()
        with self.assertRaisesRegex(ValueError, 'configurations differ'):
            self.report()

    def test_cached_reference_is_built_once_and_checked(self):
        import numpy as np
        calls = []

        def build():
            calls.append(1)
            return np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)

        reference, meta = cached_reference(self.root/'cache', {'rays': 'same'}, build)
        loaded, loaded_meta = cached_reference(self.root/'cache', {'rays': 'same'}, build)
        self.assertEqual(len(calls), 1)
        self.assertTrue(loaded_meta['cache_hit'])
        np.testing.assert_array_equal(reference, loaded)
        with open(meta['cache_path'], 'wb') as stream:
            np.savez(stream, reference=reference+1,
                     metadata=json.dumps({k: v for k, v in meta.items()
                                          if k not in ('cache_hit', 'cache_path')}))
        with self.assertRaises(ValueError):
            cached_reference(self.root/'cache', {'rays': 'same'}, build)

    def test_fbp_uses_original_values_without_sart_or_cache(self):
        import numpy as np
        fbp = np.array([-0.3, 0.4, 1.6], dtype=np.float32)

        def forbidden_sart():
            self.fail('FBP must never call SART-TV')

        volume, meta = initialize_volume('fbp', fbp, self.root/'unused', {}, forbidden_sart)
        np.testing.assert_array_equal(volume, fbp)
        self.assertIsNot(volume, fbp)
        self.assertEqual(meta['calculation_seconds'], 0.)
        self.assertFalse((self.root/'unused').exists())

    def make_factorial(self):
        on_runs = list(self.runs)
        for on_run in on_runs:
            off_run = copy.deepcopy(on_run)
            off_run['config']['consensus_enabled'] = False
            off_run['initialization'].update(consensus_enabled=False,
                reference_method='none', reference_sha256=None, consensus_preparation_seconds=0.)
            off_run['output_directory'] += '_off'
            Path(off_run['output_directory']).mkdir()
            self.runs.append(off_run)
        for run in self.runs:
            method, enabled = run['config']['initialization_method'], run['config']['consensus_enabled']
            run['test/best_psnr_3d'] = {
                ('fbp', False): 30., ('fbp', True): 31.,
                ('sart_tv', False): 32., ('sart_tv', True): 35.,
            }[method, enabled]
        self.save_runs()

    def test_factorial_effects_and_cli(self):
        self.make_factorial()
        directories = [r['output_directory'] for r in self.runs]
        report = write_factorial_report(directories, self.root/'factorial.json')
        effects = report['effects']['best_psnr']
        self.assertEqual(effects['initialization_effect_without_consensus'], 2.)
        self.assertEqual(effects['initialization_effect_with_consensus'], 4.)
        self.assertEqual(effects['mean_consensus_effect'], 2.)
        self.assertEqual(effects['mean_initialization_effect'], 3.)
        self.assertEqual(effects['interaction'], 2.)
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('train_ct_recon.py')),
            '--factorial-runs', *directories,
            '--comparison-output', str(self.root/'factorial_cli.json')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_factorial_rejects_changed_gaussians_or_a_shared_prior(self):
        self.make_factorial()
        baseline = copy.deepcopy(self.runs)
        for mutate in (
            lambda run: run['initialization'].update(gaussian_parameter_sha256='changed'),
            lambda run: run['config'].update(consensus_reference='sart_tv'),
        ):
            self.runs = copy.deepcopy(baseline)
            mutate(self.runs[-1])
            self.save_runs()
            with self.assertRaises(ValueError):
                write_factorial_report([r['output_directory'] for r in self.runs], self.root/'bad.json')


if __name__ == '__main__':
    unittest.main()

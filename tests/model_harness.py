"""CPU harness for real GaussianModel tensor/Adam methods; CUDA renderer is NOT tested here."""
import importlib.util
import math
from pathlib import Path
import sys
import types
import torch


def load_model_class(monkeypatch, source=None):
    root = Path(__file__).resolve().parents[1]
    def no_renderer(*args, **kwargs):
        raise AssertionError('CUDA renderer must not be used in this CPU optimizer test')
    for name, attrs in {
        'plyfile': {'PlyData': object, 'PlyElement': object},
        'simple_knn': {}, 'simple_knn._C': {'distCUDA2': no_renderer},
        'gs_utils.Compute_intensity': {'compute_intensity': no_renderer},
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(source) if source else root / 'models' / 'gaussian_model.py'
    spec = importlib.util.spec_from_file_location('cpu_test_gaussians', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GaussianModel


def make_model(model_class, n=6):
    model = model_class()
    model._xyz = torch.nn.Parameter(torch.full((n, 3), .5))
    model._scaling = torch.nn.Parameter(torch.full((n, 3), math.log(.01)))
    model._intensity = torch.nn.Parameter(torch.zeros(n, 1))
    rotation = torch.zeros(n, 4)
    rotation[:, 0] = 1
    model._rotation = torch.nn.Parameter(rotation)
    model.spatial_lr_scale = 1
    args = types.SimpleNamespace(percent_dense=.01, position_lr_init=.002, intensity_lr=.05,
                                 scaling_lr=.005, rotation_lr=.001, position_lr_final=.000002,
                                 position_lr_delay_mult=.01, position_lr_max_steps=30000)
    model.training_setup(args)
    return model


def populate_adam(model):
    for group in model.optimizer.param_groups:
        group['params'][0].grad = torch.ones_like(group['params'][0])
    model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)


def training_config(**guidance):
    return dict(max_gaussians=8, low_reso_stage=5000, densify_until_iter=15000,
                data='head', num_proj=8, log_iter=200,
                med_guidance=dict(enabled=True, **guidance))

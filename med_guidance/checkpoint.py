"""Backwards-compatible checkpoint helpers, including exact RNG stream restoration."""
import os
from pathlib import Path
import random
import numpy as np
import torch


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])


def save_training_checkpoint(path, model, iteration, config, manager=None, training_state=None):
    payload = dict(iteration=iteration, model_args=model.capture(), config=config,
                   training_state=training_state or {}, rng_state=capture_rng())
    if config.get('acquisition_protocol_record') is not None:
        payload['acquisition_protocol'] = config['acquisition_protocol_record']
    if manager is not None:
        payload['med_guidance'] = manager.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_training_checkpoint(path, model, optimization_args):
    # Only load the user's own trusted training checkpoints (optimizer/RNG use pickle).
    payload = torch.load(path, map_location=model.get_xyz.device, weights_only=False)
    if not isinstance(payload, dict) or 'model_args' not in payload:
        raise ValueError('Expected baseline/guided checkpoint with model_args')
    model.restore(payload['model_args'], optimization_args)
    return payload


TRAINING_STATE_KEYS = ('best_test_psnr', 'best_monitor_score', 'best_test_proj_psnr',
                       'best_test_proj_ssim', 'best_test_loss', 'best_test_ssim', 'best_iteration',
                       'no_improve_count', 'last_test_ssim', 'last_test_proj_ssim',
                       'last_test_ssim_low_reso', 'best_ckpt_path',
                       'best_test_voxel_mse', 'early_stop_state')


def training_state(namespace):
    return {key: namespace[key] for key in TRAINING_STATE_KEYS if key in namespace}


def checkpoint_extras(manager, namespace):
    if manager is None:
        return {}
    return dict(med_guidance=manager.state_dict(), training_state=training_state(namespace), rng_state=capture_rng())

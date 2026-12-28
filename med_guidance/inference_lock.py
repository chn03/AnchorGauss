"""Cross-process GPU slots for bounded local MedGemma inference."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import time


@contextmanager
def medgemma_inference_slot(config):
    """Acquire one per-physical-GPU inference slot on Linux.

    Training workers see one CUDA device as cuda:0, so the physical GPU key is
    read from CUDA_VISIBLE_DEVICES. flock releases automatically if a worker
    exits and stale lock files are harmless.
    """
    started = time.monotonic()
    physical = os.environ.get('CUDA_VISIBLE_DEVICES', config.medgemma_device)
    gpu_key = re.sub(r'[^A-Za-z0-9_.-]+', '_', physical or 'unknown')
    if os.name != 'posix':
        yield dict(slot=0, physical_gpu=gpu_key, wait_sec=0.0, lock_enabled=False)
        return

    import fcntl
    directory = Path(config.inference_lock_dir)
    directory.mkdir(parents=True, exist_ok=True)
    deadline = started + config.inference_lock_timeout
    while True:
        for slot in range(config.inference_slots_per_gpu):
            handle = (directory / f'gpu_{gpu_key}_slot_{slot}.lock').open('a+b')
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield dict(slot=slot, physical_gpu=gpu_key,
                           wait_sec=time.monotonic() - started, lock_enabled=True)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Timed out waiting for a MedGemma inference slot on physical GPU {gpu_key}')
        time.sleep(config.inference_lock_poll_sec)

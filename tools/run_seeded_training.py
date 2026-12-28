"""Seed a fresh process before either the original or copied training entry point."""
import argparse
import os
from pathlib import Path
import random
import runpy
import sys
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    args, remaining = parser.parse_known_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    seed = int(config['ablation_seed'])
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    entry = args.entry.resolve()
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), '--config', str(args.config.resolve()), '--gpu_ids', args.gpu, *remaining]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()

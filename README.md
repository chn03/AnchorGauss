# AnchorGauss

Reference-Anchored Gaussian Reconstruction for Sparse-View CT.

This repository publishes source code, configuration files, tests and required local source dependencies. Research results, detailed method and experiment documents, manuscripts, CT datasets, model weights and generated outputs are excluded.

## Source layout

- `train_ct_recon.py`: training entry point.
- `consensus_prior/`: additional training entry and related modules.
- `models/`, `gs_utils/`, `med_guidance/`: model and reconstruction components.
- `configs/`: configuration templates.
- `tools/`: experiment utilities.
- `ct_protocol/`: shared acquisition and evaluation utilities.
- `tests/`: existing test suite.
- `third_party/simple-knn/`: bundled CUDA dependency source.

## Environment and data

The environment files are snapshots of the original Linux/CUDA server environment. They contain platform-specific builds and local paths; adapt them to the target system before installation. A compatible PyTorch/CUDA toolchain is required. Install the bundled nearest-neighbor extension with:

```bash
python -m pip install ./third_party/simple-knn
```

Run Python entries from the repository root. The CUDA source in `gs_utils/discretize_grid.cu` is compiled when imported. Supply your own authorized dataset and update `img_path` in the chosen configuration. Some historical utilities require external baseline repositories or saved checkpoints that are not included.

## Licensing

Existing third-party notices are retained. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [Gaussian Splatting license](gs_utils/LICENSE.md), and [simple-knn license](third_party/simple-knn/LICENSE.md). The covered third-party code is restricted to non-commercial research and evaluation use. No new blanket license has been assigned to the original project code.

## Validation

The published Python source was checked for syntax errors. GPU training and the full test suite were not executed as part of this upload.

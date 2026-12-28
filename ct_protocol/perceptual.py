"""Optional AlexNet LPIPS for projections, following SAX-NeRF's evaluation."""
from __future__ import annotations

import numpy as np


class ProjectionLPIPS:
    def __init__(self, mode="auto", device="cpu"):
        if mode not in ("auto", "off", "required"):
            raise ValueError("LPIPS mode must be auto, off or required")
        self.model = None
        self.mode, self.device = mode, str(device)
        self.status = {"status": "disabled", "reason": "--lpips off", "network": "alex",
                       "normalization": "clamp raw projections to [0,1], map to [-1,1], repeat RGB"}
        if mode == "off":
            return
        try:
            import torch
            import lpips

            target = torch.device(device)
            devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == "cuda" else []
            # An evaluation metric must not change the reconstruction's RNG stream.
            with torch.random.fork_rng(devices=devices):
                self.model = lpips.LPIPS(net="alex").to(target).eval()
                for parameter in self.model.parameters():
                    parameter.requires_grad_(False)
        except (ImportError, OSError, RuntimeError) as exc:
            self.status.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
            if mode == "required":
                raise RuntimeError(f"LPIPS required but unavailable: {self.status['reason']}") from exc
        else:
            self.status.update(status="computed", reason=None)

    def __call__(self, prediction, ground_truth):
        if self.model is None:
            return None
        import torch

        pred, gt = np.asarray(prediction, dtype=np.float32), np.asarray(ground_truth, dtype=np.float32)
        if (pred.shape != gt.shape or pred.ndim != 3 or not np.isfinite(pred).all()
                or not np.isfinite(gt).all()):
            raise ValueError("LPIPS expects finite matching [view,H,W] projections")
        scores = []
        with torch.inference_mode():
            for start in range(0, len(pred), 8):
                pair = [torch.as_tensor(np.ascontiguousarray(array[start:start + 8]),
                                        device=self.device).unsqueeze(1).clamp(0, 1)
                        .mul(2).sub(1).repeat(1, 3, 1, 1) for array in (pred, gt)]
                scores.append(self.model(*pair).reshape(-1))
        score = float(torch.cat(scores).mean())
        if not np.isfinite(score):
            raise RuntimeError("Nonfinite LPIPS score")
        return score

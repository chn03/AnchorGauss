"""Per-row metadata, independent of the Gaussian parameterization and optimizer."""
import torch


class GaussianTracker:
    def __init__(self, positions, iteration=0, ema_decay=0.95, probation_iters=300):
        self.ema_decay = ema_decay
        self.probation_iters = probation_iters
        self.next_id = 0
        self.data = {}
        self.append(positions, iteration)

    def __len__(self):
        return len(self.data["gaussian_id"])

    @torch.no_grad()
    def append(self, positions, iteration):
        positions = positions.detach()
        n, device = len(positions), positions.device
        integer = lambda value: torch.full((n,), value, dtype=torch.long, device=device)
        scalar = lambda: torch.zeros(n, device=device, dtype=positions.dtype)
        new = {
            "gaussian_id": torch.arange(self.next_id, self.next_id + n, device=device),
            "birth_iteration": integer(iteration), "age": integer(0),
            "last_position": positions.clone(), "position_ema": positions.clone(),
            "movement_ema": scalar(), "gradient_ema": scalar(), "temporal_stability": scalar(),
            "semantic_score": scalar(), "structural_score": scalar(),
            "confidence_score": scalar(), "confidence_ema": scalar(),
            "allocation_priority": scalar(),
            "allocation_priority_base": scalar(), "allocation_priority_semantic": scalar(),
            "probation_state": torch.ones(n, dtype=torch.bool, device=device),
            "confidence_initialized": torch.zeros(n, dtype=torch.bool, device=device),
            "uncertain_since": integer(-1), "uncertain_windows": integer(0),
            "last_recycle_iteration": integer(-1), "recycle_count": integer(0),
        }
        self.data = {k: torch.cat((self.data[k], value)) if k in self.data else value for k, value in new.items()}
        self.next_id += n

    @torch.no_grad()
    def prune(self, keep):
        if len(keep) != len(self):
            raise ValueError("Tracker prune mask is not aligned")
        self.data = {k: v[keep] for k, v in self.data.items()}

    @torch.no_grad()
    def update(self, positions, iteration, gradients=None):
        if len(positions) != len(self):
            raise ValueError("Tracker lost Gaussian row alignment")
        d, decay = self.data, self.ema_decay
        positions = positions.detach()
        movement = torch.linalg.vector_norm(positions - d["last_position"], dim=-1)
        d["movement_ema"].mul_(decay).add_(movement, alpha=1 - decay)
        d["position_ema"].mul_(decay).add_(positions, alpha=1 - decay)
        d["last_position"].copy_(positions)
        d["age"] = iteration - d["birth_iteration"]
        d["probation_state"] = d["age"] < self.probation_iters
        if gradients is not None:
            values = torch.linalg.vector_norm(gradients.detach(), dim=-1)
            d["gradient_ema"].mul_(decay).add_(torch.nan_to_num(values), alpha=1 - decay)

    @torch.no_grad()
    def reset_slots(self, slots, positions, iteration):
        previous_count = self.data["recycle_count"][slots].clone()
        fresh = GaussianTracker(positions, iteration, self.ema_decay, self.probation_iters)
        fresh.data["gaussian_id"] += self.next_id
        for key in self.data:
            self.data[key][slots] = fresh.data[key]
        self.data["recycle_count"][slots] = previous_count + 1
        self.data["last_recycle_iteration"][slots] = iteration
        self.next_id += len(slots)

    def state_dict(self):
        return {"next_id": self.next_id, "data": {k: v.detach().cpu().clone() for k, v in self.data.items()}}

    def load_state_dict(self, state):
        device = self.data["last_position"].device
        if len(state["data"]["gaussian_id"]) != len(self):
            raise ValueError("Checkpoint tracker does not match Gaussian count")
        for key, value in state["data"].items():
            if key in self.data:
                if value.shape != self.data[key].shape:
                    raise ValueError(f'Checkpoint tracker field shape mismatch: {key}')
                self.data[key] = value.to(device)
        self.next_id = int(state["next_id"])

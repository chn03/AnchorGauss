"""Per-run patience, independent of the exact best-checkpoint selection."""
import math


class EarlyStopMonitor:
    def __init__(self, patience=20, min_delta=0.001, start_step=0):
        if patience < 0 or min_delta < 0 or start_step < 0:
            raise ValueError('Early-stop patience, min_delta and start_step must be nonnegative')
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.start_step = int(start_step)
        self.best_score = -math.inf
        self.bad_count = 0

    def update(self, score, step):
        if not math.isfinite(score):
            raise ValueError('Early-stop monitor requires finite full-volume PSNR')
        # Do not accumulate patience across the low/full resolution transition.
        # Exact best checkpoints are still saved throughout this warmup.
        if step < self.start_step:
            self.best_score, self.bad_count = -math.inf, 0
            return False
        if score > self.best_score + self.min_delta:
            self.best_score, self.bad_count = float(score), 0
        else:
            self.bad_count += 1
        return self.patience > 0 and self.bad_count >= self.patience

    def state_dict(self):
        return dict(best_score=self.best_score, bad_count=self.bad_count)

    def load_state_dict(self, state):
        self.best_score = float(state['best_score'])
        self.bad_count = int(state['bad_count'])

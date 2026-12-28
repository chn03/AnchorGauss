import json
from pathlib import Path


class GuidanceLogger:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def event(self, payload):
        with (self.directory / 'guidance.jsonl').open('a', encoding='utf-8') as output:
            output.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')

    def metrics(self, tracker, config, iteration, densify_counts, recycle_counts):
        d = tracker.data
        probation = (iteration - d['birth_iteration']) < config.probation_iters
        confirmed = (~probation) & d['confidence_initialized'] & (d['confidence_score'] >= config.confirm_threshold)
        n = len(tracker)
        mean = lambda field: float(d[field].mean()) if n else 0.
        payload = dict(event='allocation_metrics', iteration=iteration, completed_steps=iteration+1,
                       gaussian_count=n, candidate_gaussian_count=int(probation.sum()),
                       confirmed_gaussian_count=int(confirmed.sum()),
                       uncertain_gaussian_count=int((~probation & ~confirmed).sum()),
                       mean_confidence=mean('confidence_score'), mean_semantic_score=mean('semantic_score'),
                       mean_structural_score=mean('structural_score'), **densify_counts, **recycle_counts)
        self.event(payload)
        print('[Guidance] ' + json.dumps(payload, ensure_ascii=False))
        return payload

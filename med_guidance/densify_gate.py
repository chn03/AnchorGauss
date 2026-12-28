import torch


class DensifyGate:
    def __init__(self, config, tracker, max_gaussians):
        self.config, self.tracker, self.max_gaussians = config, tracker, max_gaussians
        self.last_budget = None
        if config.growth_budget_enabled:
            from .guidance_config import GuidanceConfig
            GuidanceConfig.from_dict(config.to_dict())
            if any(cap > max_gaussians for _, cap in config.growth_budget_knots):
                raise ValueError('growth_budget_knots cannot exceed max_gaussians')
        self.counters = dict(densify_candidates=0, densify_accepted_by_gate=0,
                             densify_rejected_by_gate=0, densify_rejected_by_budget=0,
                             densify_rejected_by_probation=0, densify_rejected_by_confidence=0,
                             budget_priority_changed_selection=0,
                             semantic_priority_changed_selection=0,
                             semantic_supported_candidates=0,
                             clone_candidates=0, clone_selected=0,
                             clone_rejected_by_budget=0,
                             clone_priority_changed_selection=0,
                             split_candidates=0, split_selected=0,
                             split_rejected_by_budget=0,
                             split_priority_changed_selection=0,
                             densify_selected=0)

    def budget_cap(self, iteration):
        """Monotone piecewise-linear row ceiling (integer floor, no overshoot)."""
        if self.config.full_budget_enabled:
            # Keep the P1 early capacity; do not reserve 10% for later.
            return self.max_gaussians
        if self.config.regional_budget_enabled:
            c = self.config
            reserve = int(self.max_gaussians * c.regional_reserve_fraction)
            elapsed = min(max(iteration - c.regional_start_iter, 0), c.regional_stop_iter - c.regional_start_iter)
            return self.max_gaussians - reserve + reserve * elapsed // (c.regional_stop_iter - c.regional_start_iter)
        if not self.config.growth_budget_enabled:
            return self.max_gaussians
        knots = self.config.growth_budget_knots
        if iteration <= knots[0][0]:
            return knots[0][1]
        for (t0, n0), (t1, n1) in zip(knots, knots[1:]):
            if iteration <= t1:
                return n0 + (n1 - n0) * (iteration - t0) // (t1 - t0)
        return knots[-1][1]

    def available_growth(self, iteration):
        """ONE shared net-row allowance for a complete clone/split event.

        Ordinary threshold pruning happens afterwards and cannot finance extra
        admissions within this event. Split replacement cost is handled by
        `cost` in filter; the combined planner uses the model's fixed N=2.
        """
        cap = self.budget_cap(iteration)
        count = len(self.tracker)
        if (self.config.growth_budget_enabled or self.config.regional_budget_enabled) and count > cap:
            raise ValueError(f'Current Gaussian count {count} exceeds scheduled cap {cap} at {iteration}; '
                             'start a fresh run or use a compatible growth schedule')
        free = max(0, cap - count)
        limit = self.config.growth_max_add_per_event if self.config.growth_budget_enabled else None
        if self.config.regional_budget_enabled and iteration >= self.config.regional_start_iter:
            limit = self.config.regional_max_add
        allowed = min(free, limit) if limit is not None else free
        self.last_budget = dict(count_before=count, scheduled_cap=cap, hard_cap=self.max_gaussians,
            max_add_per_event=limit, allowed_net_add=allowed)
        return allowed

    def _check_alignment(self, candidates):
        if len(candidates) != len(self.tracker):
            raise ValueError("Densify candidates and tracker are misaligned")

    def _apply_gate(self, candidates, iteration):
        c, d = self.config, self.tracker.data
        allowed = candidates.clone()
        if iteration >= c.gate_start_iter:
            if c.probation_enabled and c.phase >= 3:
                previous = int(allowed.sum())
                allowed &= (iteration - d["birth_iteration"]) >= c.probation_iters
                self.counters['densify_rejected_by_probation'] += previous - int(allowed.sum())
            if c.confidence_enabled and c.use_confidence_gate and c.phase >= 9:
                previous = int(allowed.sum())
                allowed &= d["confidence_initialized"] & (d["confidence_score"] >= c.confirm_threshold)
                self.counters['densify_rejected_by_confidence'] += previous - int(allowed.sum())
        return allowed

    def _select_budget(self, allowed, slots, use_priority):
        ids = allowed.nonzero(as_tuple=True)[0]
        semantic_active = use_priority and self.config.semantic_in_priority
        if semantic_active:
            self.counters['semantic_supported_candidates'] += int(
                (self.tracker.data['allocation_priority_semantic'][ids] > 0).sum())
        if len(ids) <= slots:
            return allowed, 0
        if use_priority:
            priority = self.tracker.data["allocation_priority"][ids]
            rank = torch.argsort(priority, descending=True, stable=True)
        else:
            rank = torch.arange(len(ids), device=ids.device)
        changed = int((rank[:slots] >= slots).sum())
        selected = torch.zeros_like(allowed)
        selected[ids[rank[:slots]]] = True
        if semantic_active and slots > 0:
            base_rank = torch.argsort(self.tracker.data['allocation_priority_base'][ids],
                                     descending=True, stable=True)
            base_selected = torch.zeros_like(allowed)
            base_selected[ids[base_rank[:slots]]] = True
            self.counters['semantic_priority_changed_selection'] += int((selected & ~base_selected).sum())
        return selected, changed

    def _operation_quotas(self, clone_count, split_count, slots):
        """Largest-remainder proportional allocation with a deterministic tie."""
        counts = (clone_count, split_count)
        total = sum(counts)
        if total <= slots:
            base = counts
        else:
            quotas = [slots * count // total for count in counts]
            remainders = [slots * count % total for count in counts]
            left = slots - sum(quotas)
            for index in sorted(range(2), key=lambda i: (-remainders[i], i)):
                if left and quotas[index] < counts[index]:
                    quotas[index] += 1
                    left -= 1
            base = tuple(quotas)

        split_quota = int(base[1] * self.config.split_quota_scale)
        # Give released split rows to clone. If there are not enough clone
        # candidates, leave capacity unused rather than violating the split cap.
        clone_quota = min(clone_count, slots - split_quota)
        return clone_quota, split_quota

    @torch.no_grad()
    def filter(self, candidates, iteration, cost=1):
        c = self.config
        self._check_alignment(candidates)
        allowed = self._apply_gate(candidates, iteration)
        before, gated = int(candidates.sum()), int(allowed.sum())
        if type(cost) is not int or cost < 1:
            raise ValueError('Densification cost must be a positive integer')
        slots = self.available_growth(iteration) // cost
        allowed, changed = self._select_budget(allowed, slots, c.budget_priority_enabled)
        self.counters['budget_priority_changed_selection'] += changed
        selected = int(allowed.sum())
        self.counters["densify_candidates"] += before
        self.counters["densify_accepted_by_gate"] += gated
        self.counters["densify_rejected_by_gate"] += before - gated
        self.counters["densify_rejected_by_budget"] += gated - selected
        self.counters["densify_selected"] += selected
        return allowed

    @torch.no_grad()
    def filter_operations(self, clone_candidates, split_candidates, iteration):
        """Gate and budget clone/split independently under one hard row cap."""
        self._check_alignment(clone_candidates)
        self._check_alignment(split_candidates)
        if bool((clone_candidates & split_candidates).any()):
            raise ValueError("Clone and split candidate masks must be disjoint")

        clone_allowed = self._apply_gate(clone_candidates, iteration)
        split_allowed = self._apply_gate(split_candidates, iteration)
        clone_before, split_before = int(clone_candidates.sum()), int(split_candidates.sum())
        clone_gated, split_gated = int(clone_allowed.sum()), int(split_allowed.sum())
        slots = self.available_growth(iteration)
        clone_slots, split_slots = self._operation_quotas(clone_gated, split_gated, slots)
        c = self.config
        clone_allowed, clone_changed = self._select_budget(
            clone_allowed, clone_slots,
            c.budget_priority_enabled and c.clone_budget_priority_enabled)
        split_allowed, split_changed = self._select_budget(
            split_allowed, split_slots,
            c.budget_priority_enabled and c.split_budget_priority_enabled)
        clone_selected, split_selected = int(clone_allowed.sum()), int(split_allowed.sum())
        before, gated = clone_before + split_before, clone_gated + split_gated
        selected = clone_selected + split_selected

        self.counters["densify_candidates"] += before
        self.counters["densify_accepted_by_gate"] += gated
        self.counters["densify_rejected_by_gate"] += before - gated
        self.counters["densify_rejected_by_budget"] += gated - selected
        self.counters["budget_priority_changed_selection"] += clone_changed + split_changed
        self.counters["densify_selected"] += selected
        self.counters["clone_candidates"] += clone_gated
        self.counters["clone_selected"] += clone_selected
        self.counters["clone_rejected_by_budget"] += clone_gated - clone_selected
        self.counters["clone_priority_changed_selection"] += clone_changed
        self.counters["split_candidates"] += split_gated
        self.counters["split_selected"] += split_selected
        self.counters["split_rejected_by_budget"] += split_gated - split_selected
        self.counters["split_priority_changed_selection"] += split_changed
        return clone_allowed | split_allowed

    def pop_counters(self):
        result = dict(self.counters)
        self.counters = dict.fromkeys(self.counters, 0)
        return result

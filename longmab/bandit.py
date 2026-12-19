"""Multi-Armed Bandit (UCB) chunk sampler for LongMab-PO."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


class UCBChunkSampler:
    """Upper Confidence Bound (UCB) chunk arm sampler (Paper Eq. 6-12).

    Each document chunk ``C_i`` is treated as a bandit arm initialized with
    ``mu_i(1) = init_scores[i]`` (e.g., probe-to-chunk cosine similarity).

    At rollout round ``t`` (1-indexed), the UCB score of arm ``i`` is::

        UCB_t(C_i) = mu_i(t) + alpha * sqrt(2 * ln(t) / (n_i(t) + eps))

    Notes on update rules:
      - ``update_rule="per_arm"`` (default, matching ``src/syn_po_data/rollout.py``):
        ``n_i <- n_i + 1`` and ``mu_i <- mu_i + (reward - mu_i) / (n_i + 1)``,
        treating the initialization prior as 1 pseudo-observation.
      - ``update_rule="paper_eq12"`` (optional, matching Paper Eq. 12):
        ``n_i <- n_i + 1`` and ``mu_i <- (mu_i * (t - 1) + reward) / t`` using
        the global round step ``t``.
    """

    def __init__(
        self,
        n_arms: int,
        init_scores: Sequence[float],
        alpha: float = 1.0,
        eps: float = 1e-6,
        sampling_strategy: str = "ucb",
        update_rule: str = "per_arm",
        seed: Optional[int] = None,
    ) -> None:
        if n_arms < 0:
            raise ValueError(f"n_arms must be non-negative, got {n_arms}")
        values = np.asarray(init_scores, dtype=np.float64)
        if values.ndim != 1 or len(values) != n_arms:
            raise ValueError(
                f"init_scores must be 1-D with length n_arms={n_arms}, got shape {values.shape}"
            )
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if eps <= 0:
            raise ValueError(f"eps must be strictly positive, got {eps}")
        if sampling_strategy not in {"ucb", "random"}:
            raise ValueError(
                f"sampling_strategy must be 'ucb' or 'random', got {sampling_strategy!r}"
            )
        if update_rule not in {"per_arm", "paper_eq12"}:
            raise ValueError(
                f"update_rule must be 'per_arm' or 'paper_eq12', got {update_rule!r}"
            )

        self.n = int(n_arms)
        self.counts = np.zeros(self.n, dtype=np.float64)
        self.values = values.copy()
        self.total_rounds = 0
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.sampling_strategy = sampling_strategy
        self.update_rule = update_rule
        self._rng = np.random.default_rng(seed)

    def compute_ucb_scores(self, round_num: Optional[int] = None) -> np.ndarray:
        """Compute UCB scores for all arms at ``round_num`` (default: current round)."""
        t = self.total_rounds if round_num is None else int(round_num)
        t_safe = max(t, 1)
        bonus = self.alpha * np.sqrt(2.0 * np.log(t_safe) / (self.counts + self.eps))
        return self.values + bonus

    def sample_k(self, k: int) -> np.ndarray:
        """Select up to ``k`` chunk arm indices for the next rollout round."""
        if k <= 0 or self.n == 0:
            return np.array([], dtype=np.int64)

        self.total_rounds += 1
        k_eff = min(int(k), self.n)

        if self.sampling_strategy == "random":
            return self._rng.choice(self.n, size=k_eff, replace=False).astype(np.int64)

        ucb_scores = self.compute_ucb_scores()
        # Stable descending argsort guarantees deterministic tie-breaking and
        # avoids argpartition edge cases when k_eff == self.n.
        top_k = np.argsort(-ucb_scores, kind="mergesort")[:k_eff]
        return top_k.astype(np.int64)

    def update(self, selected_indices: Sequence[int], reward: float) -> None:
        """Update visit counts and value estimates for the selected chunk arms."""
        reward_val = float(reward)
        for idx in selected_indices:
            i = int(idx)
            self.counts[i] += 1.0
            if self.update_rule == "paper_eq12":
                t = max(self.total_rounds, 1)
                lr = 1.0 / t
            else:
                lr = 1.0 / (self.counts[i] + 1.0)
            self.values[i] = self.values[i] + lr * (reward_val - self.values[i])


class RandomChunkSampler(UCBChunkSampler):
    """Uniform random chunk sampler for the ``w/o UCB`` ablation (Paper Table 2)."""

    def __init__(
        self,
        n_arms: int,
        init_scores: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        scores = np.zeros(n_arms, dtype=np.float64) if init_scores is None else init_scores
        super().__init__(
            n_arms=n_arms,
            init_scores=scores,
            alpha=0.0,
            sampling_strategy="random",
            seed=seed,
        )


def simulate_bandit_rollout(
    sampler: UCBChunkSampler,
    reward_fn: Callable[[List[int], int], float],
    *,
    rounds: int = 30,
    top_k: int = 4,
) -> List[Dict[str, object]]:
    """Run a pure-Python multi-round chunk rollout using ``sampler`` and ``reward_fn``.

    ``reward_fn(sorted_selected_indices, round_idx)`` returns a scalar reward.
    """
    history: List[Dict[str, object]] = []
    for round_idx in range(rounds):
        selected = sampler.sample_k(top_k)
        selected_sorted = sorted(int(i) for i in selected.tolist())
        reward = float(reward_fn(selected_sorted, round_idx))
        sampler.update(selected_sorted, reward)
        history.append(
            {
                "round": round_idx,
                "selected_indices": selected_sorted,
                "reward": reward,
                "values": sampler.values.tolist(),
                "counts": sampler.counts.tolist(),
            }
        )
    return history

"""
TraceMind v2 — OAPL-Inspired Advantage & KL-Regularized Scorer
(arXiv:2602.19362).

Provides:
  1. Groundedness reward computation against retrieved evidence
  2. Group baseline value V(x), advantage A(x, y) = R(x, y) - V(x), and
     (beta1, beta2) KL-regularized candidate selection
  3. Offline RRF channel-weight calibration over lagged off-policy trajectories
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.v2.learning.trajectory_store import TrajectoryRecord
from app.v2.retrieval.rerank_and_gate import RerankedCandidate
from app.v2.retrieval.rrf_fusion import DEFAULT_CHANNEL_WEIGHTS


@dataclass
class CandidateTrajectory:
    answer: str
    cited_titles: list[str] = field(default_factory=list)
    prior_confidence: float = 0.85


@dataclass
class OAPLSelectionResult:
    selected: CandidateTrajectory
    reward: float
    baseline_value: float
    advantage: float
    objective_score: float


def compute_groundedness_reward(
    answer: str,
    evidence: list[RerankedCandidate],
) -> float:
    """
    Score an answer in [0.0, 1.0] based on factual token overlap with retrieved
    evidence, citation presence, and absence of error/empty placeholders.
    """
    clean = (answer or "").strip()
    if not clean or "encountered an error" in clean.lower():
        return 0.05

    if not evidence:
        return 0.45 if len(clean) > 40 else 0.2

    answer_tokens = {t for t in re.findall(r"[a-z0-9_]{3,}", clean.lower())}
    if not answer_tokens:
        return 0.1

    ev_tokens: set[str] = set()
    ev_titles: set[str] = set()
    for item in evidence:
        ev_tokens.update(re.findall(r"[a-z0-9_]{3,}", item.candidate.text.lower()))
        if item.candidate.title:
            ev_titles.add(item.candidate.title.lower())

    grounding_precision = len(answer_tokens & ev_tokens) / max(1, min(len(answer_tokens), 60))
    citation_bonus = 0.0
    lower_ans = clean.lower()
    if "sources:" in lower_ans or any(t in lower_ans for t in ev_titles if len(t) >= 4):
        citation_bonus = 0.15

    length_bonus = 0.10 if 60 <= len(clean) <= 3000 else 0.05
    reward = 0.75 * min(1.0, grounding_precision * 1.4) + citation_bonus + length_bonus
    return round(max(0.0, min(1.0, reward)), 4)


def select_best_oapl_candidate(
    candidates: list[CandidateTrajectory],
    evidence: list[RerankedCandidate],
    *,
    beta1: float = 0.5,
    beta2: float = 0.1,
) -> OAPLSelectionResult:
    """
    Evaluate K candidate answers using OAPL's group-baseline advantage and
    explicit beta1/beta2 KL regularization against prior confidence:
      V(x) = mean(R(x, y_j))
      A(x, y_j) = R(x, y_j) - V(x)
      S(x, y_j) = A(x, y_j) / beta1 - beta2 * |1.0 - prior(y_j)|
    """
    if not candidates:
        fallback = CandidateTrajectory(answer="", prior_confidence=0.0)
        return OAPLSelectionResult(fallback, 0.0, 0.0, 0.0, 0.0)

    rewards = [compute_groundedness_reward(c.answer, evidence) for c in candidates]
    baseline_value = sum(rewards) / len(rewards)

    best_idx = 0
    best_obj = -1e9
    best_adv = 0.0
    safe_b1 = max(0.05, beta1)

    for idx, (cand, rew) in enumerate(zip(candidates, rewards)):
        adv = rew - baseline_value
        kl_proxy = abs(1.0 - max(0.0, min(1.0, cand.prior_confidence)))
        obj = (adv / safe_b1) - (beta2 * kl_proxy) + (0.25 * rew)
        if obj > best_obj:
            best_obj = obj
            best_idx = idx
            best_adv = adv

    return OAPLSelectionResult(
        selected=candidates[best_idx],
        reward=round(rewards[best_idx], 4),
        baseline_value=round(baseline_value, 4),
        advantage=round(best_adv, 4),
        objective_score=round(best_obj, 4),
    )


def calibrate_rrf_weights(
    trajectories: list[TrajectoryRecord],
    *,
    base_weights: dict[str, float] | None = None,
    learning_rate: float = 0.08,
) -> dict[str, float]:
    """
    Offline calibration of RRF channel weights from logged OAPL trajectories.
    Channels contributing to positive-reward / positive-feedback episodes get
    a bounded upward nudge while staying regularized around base_weights.
    """
    weights = dict(base_weights or DEFAULT_CHANNEL_WEIGHTS)
    if not trajectories:
        return weights

    channel_deltas: dict[str, list[float]] = {k: [] for k in weights}
    for traj in trajectories:
        # Combine groundedness reward and explicit user feedback (-1..+1)
        signal = (traj.groundedness_reward - 0.5) + (0.5 * traj.user_feedback)
        for ch in traj.channels:
            if ch in channel_deltas:
                channel_deltas[ch].append(signal)

    for ch, deltas in channel_deltas.items():
        if not deltas:
            continue
        mean_signal = sum(deltas) / len(deltas)
        updated = weights[ch] + learning_rate * mean_signal
        # Bounded regularization prevents channel collapse
        weights[ch] = round(max(0.6, min(1.8, updated)), 4)

    return weights

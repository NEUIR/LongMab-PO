"""Zero-GPU Multi-Armed Bandit chunk-sampling quickstart demo for LongMab-PO.

Models the 2-hop MuSiQue case study from Paper Table 12 (ACL 2026 Main Oral)
using the real ``UCBChunkSampler`` and ``evaluate_output`` reward pipeline with
pure-NumPy TF-IDF probe similarity and a deterministic multi-hop mock solver.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from longmab.bandit import UCBChunkSampler
from longmab.metrics import evaluate_output

CASE_STUDY_QUESTION = (
    "What province shares a border with the province where Lago District is located?"
)
CASE_STUDY_ANSWER = "Cabo Delgado Province"

CASE_STUDY_PROBE = (
    "Reasoning: From the document, Lago District is an administrative district located in "
    "Niassa Province in northern Mozambique. Another passage notes that the Niassa Reserve "
    "spans both Niassa Province and Cabo Delgado Province, showing that Cabo Delgado Province "
    "shares a border with Niassa Province. The answer is Cabo Delgado Province."
)

# 16 chunks simulating a long multi-passage context with two buried bridge-evidence
# chunks at indices 6 and 10 (Lost-in-the-Middle) plus red-herring distractors.
CASE_STUDY_CHUNKS: List[Tuple[str, str]] = [
    (
        "Passage 1 (Maputo Port)",
        "Maputo is the capital and most populous city of Mozambique, situated along "
        "Maputo Bay on the Indian Ocean coast with a major deep-water port serving regional trade.",
    ),
    (
        "Passage 2 (Zambezi River)",
        "The Zambezi River flows across central Mozambique from Zambia and Zimbabwe "
        "through Tete and Sofala regions before emptying into the Mozambique Channel.",
    ),
    (
        "Passage 3 (Gorongosa Park)",
        "Gorongosa National Park sits at the southern end of the Great African Rift Valley "
        "in central Mozambique and is renowned for savanna restoration and wildlife research.",
    ),
    (
        "Passage 4 (Lake Nyasa Distractor)",
        "Lake Nyasa, also known as Lake Malawi, is an African Great Lake bordered by "
        "Malawi, Tanzania, and western Mozambique, famous for endemic cichlid biodiversity.",
    ),
    (
        "Passage 5 (Beira Corridor)",
        "Beira is the coastal economic hub of Sofala, connected by railway and highway "
        "corridors to landlocked neighboring countries across southern Africa.",
    ),
    (
        "Passage 6 (Mozambique Island)",
        "The Island of Mozambique lies off the northern coast of Nampula and served as "
        "a historic maritime trading post and UNESCO World Heritage architectural site.",
    ),
    (
        "Passage 7 [Evidence Hop-1: Lago District]",
        "Lago District is a district of Niassa Province in northwestern Mozambique. "
        "Its administrative capital is Metangula, lying along the eastern shore of Lake Nyasa.",
    ),
    (
        "Passage 8 (Cahora Bassa)",
        "Cahora Bassa Dam on the Zambezi River is one of the largest hydroelectric "
        "installations in southern Africa, exporting electricity across regional grids.",
    ),
    (
        "Passage 9 (Bazaruto Archipelago)",
        "The Bazaruto Archipelago comprises sandy barrier islands off the coast of "
        "Inhambane, protecting coral reefs, seagrass beds, and dugong habitats.",
    ),
    (
        "Passage 10 (Malawi Border Distractor)",
        "Northern lakeside districts near Lake Nyasa maintain ferry routes with Malawi "
        "across the water, leading travelers to associate the western shoreline with Malawi.",
    ),
    (
        "Passage 11 [Evidence Hop-2: Niassa Reserve]",
        "The Niassa Special Reserve is a vast protected wildlife area spanning "
        "Cabo Delgado Province and Niassa Province in northern Mozambique, linking the "
        "two bordering provinces along the Rovuma River basin.",
    ),
    (
        "Passage 12 (Limpopo Basin)",
        "The Limpopo River enters southern Mozambique through Gaza before reaching "
        "the Indian Ocean near Xai-Xai, supporting alluvial agriculture along its floodplains.",
    ),
    (
        "Passage 13 (Nacala Logistics)",
        "Nacala is a deep natural harbor in northern Nampula that anchors coal and "
        "agricultural rail logistics extending inland toward northern mining basins.",
    ),
    (
        "Passage 14 (Quirimbas Coast)",
        "The Quirimbas Archipelago extends along the northern coastline and includes "
        "coral islands, mangrove estuaries, and historic Swahili trading settlements.",
    ),
    (
        "Passage 15 (Tete Plateau)",
        "The Tete region in northwestern Mozambique features semi-arid plateaus, "
        "coal deposits, and major highway crossings linking Zimbabwe and Zambia.",
    ),
    (
        "Passage 16 (Inhambane Tourism)",
        "Inhambane on the southern coast is known for palm-lined beaches, Tofo diving "
        "reefs, and seasonal whale shark migrations in the warm Agulhas current.",
    ),
]

EVIDENCE_INDICES = (6, 10)
DISTRACTOR_INDICES = (3, 9)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_probe_similarities(probe_text: str, chunks: Sequence[str]) -> np.ndarray:
    """Compute lightweight CPU TF-IDF cosine similarity between probe and chunks."""
    docs = [_tokenize(probe_text)] + [_tokenize(c) for c in chunks]
    vocab: Dict[str, int] = {}
    for tokens in docs:
        for tok in tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab)

    n_docs = len(docs)
    n_vocab = len(vocab)
    tf = np.zeros((n_docs, n_vocab), dtype=np.float64)
    for row, tokens in enumerate(docs):
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        for tok, cnt in counts.items():
            tf[row, vocab[tok]] = cnt / total

    df = np.count_nonzero(tf > 0, axis=0)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    tfidf = tf * idf

    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    normed = tfidf / norms

    sims = normed[1:] @ normed[0]
    return np.clip(sims, 0.0, 1.0)


def mock_multihop_solver(
    selected_indices: Sequence[int],
    rng: np.random.Generator,
) -> str:
    """Simulate an LLM multi-hop CoT response conditioned on selected chunks."""
    sel_set = set(int(i) for i in selected_indices)
    has_hop1 = EVIDENCE_INDICES[0] in sel_set
    has_hop2 = EVIDENCE_INDICES[1] in sel_set
    has_distractor = any(i in sel_set for i in DISTRACTOR_INDICES)

    if has_hop1 and has_hop2:
        # Both bridge passages recovered -> accurate 2-hop reasoning.
        return (
            "Reasoning: Passage 7 states that Lago District is located in Niassa Province. "
            "Passage 11 further specifies that the Niassa Special Reserve spans both "
            "Cabo Delgado Province and Niassa Province, confirming they share a border.\n"
            "Answer: Cabo Delgado Province"
        )
    if has_hop2 and not has_hop1:
        # Hop-2 chunk present: mentions Cabo Delgado Province in reasoning, but
        # without Hop-1 the model is unsure which province holds Lago District.
        if rng.random() < 0.25:
            return (
                "Reasoning: Passage 11 mentions Niassa Province and Cabo Delgado Province "
                "sharing the Niassa Special Reserve, though Lago District is not directly confirmed.\n"
                "Answer: Cabo Delgado"
            )
        return (
            "Reasoning: Passage 11 describes the Niassa Special Reserve across Cabo Delgado Province "
            "and Niassa Province, so the neighboring administrative area is likely Niassa Province.\n"
            "Answer: Niassa Province"
        )
    if has_hop1 and not has_hop2:
        # Hop-1 chunk present: correctly locates Lago District in Niassa Province,
        # but lacks the bordering province passage (partial 1-hop progress).
        if has_distractor and rng.random() < 0.35:
            return (
                "Reasoning: Passage 7 places Lago District in Niassa Province along Lake Nyasa, "
                "which borders Malawi across the lake.\n"
                "Answer: Malawi"
            )
        return (
            "Reasoning: Passage 7 states that Lago District is located in Niassa Province, "
            "a northern province of Mozambique, though the neighboring province is uncertain.\n"
            "Answer: Niassa Province"
        )
    if has_distractor:
        return (
            "Reasoning: Passages about Lake Nyasa highlight cross-lake routes connecting "
            "western lakeside districts directly with Malawi.\n"
            "Answer: Malawi"
        )
    return (
        "Reasoning: The retrieved passages cover Mozambican ports and river basins such as "
        "Maputo and Zambezi, without evidence for Lago District.\n"
        "Answer: Maputo"
    )


def _run_single_strategy(
    name: str,
    chunks: Sequence[str],
    init_scores: Sequence[float],
    *,
    sampling_strategy: str,
    rounds: int,
    top_k: int,
    alpha: float,
    seed: int,
) -> Dict[str, Any]:
    sampler = UCBChunkSampler(
        n_arms=len(chunks),
        init_scores=init_scores,
        alpha=alpha,
        sampling_strategy=sampling_strategy,
        seed=seed,
    )
    solver_rng = np.random.default_rng(seed + 1000)

    samples: List[Dict[str, Any]] = []
    both_hits_by_round: List[int] = []
    any_hits_by_round: List[int] = []
    rewards: List[float] = []

    for round_idx in range(rounds):
        selected = sampler.sample_k(top_k)
        selected_sorted = sorted(int(i) for i in selected.tolist())
        pred = mock_multihop_solver(selected_sorted, solver_rng)
        # Stage-2 rollout reward: Full-response SubEM + Extracted-answer F1 (Paper Eq. 4)
        reward = evaluate_output(pred, CASE_STUDY_ANSWER, full_response_subem=True)
        sampler.update(selected_sorted, reward)

        sel_set = set(selected_sorted)
        both_hit = int(all(e in sel_set for e in EVIDENCE_INDICES))
        any_hit = int(any(e in sel_set for e in EVIDENCE_INDICES))
        both_hits_by_round.append(both_hit)
        any_hits_by_round.append(any_hit)
        rewards.append(reward)

        samples.append(
            {
                "round": round_idx,
                "selected_indices": selected_sorted,
                "reward": round(reward, 4),
                "pred": pred,
                "both_evidence_hit": bool(both_hit),
            }
        )

    counts = sampler.counts.astype(int).tolist()
    total_pulls = max(sum(counts), 1)
    evidence_pull_share = sum(counts[i] for i in EVIDENCE_INDICES) / total_pulls
    top4_arms = np.argsort(-sampler.counts, kind="mergesort")[:4].tolist()

    # Stage-3 DPO pair construction (answer-only SubEM + F1, matching construct_po_data.py)
    stage3_scores = [
        evaluate_output(s["pred"], CASE_STUDY_ANSWER, full_response_subem=False)
        for s in samples
    ]
    max_s = max(stage3_scores)
    min_s = min(stage3_scores)
    dpo_pair: Optional[Dict[str, Any]] = None
    if max_s > min_s:
        chosen_idx = stage3_scores.index(max_s)
        rejected_idx = stage3_scores.index(min_s)
        dpo_pair = {
            "question": CASE_STUDY_QUESTION,
            "ground_truth": CASE_STUDY_ANSWER,
            "chosen": samples[chosen_idx]["pred"],
            "rejected": samples[rejected_idx]["pred"],
            "chosen_reward": round(max_s, 4),
            "rejected_reward": round(min_s, 4),
            "margin": round(max_s - min_s, 4),
            "chosen_round": chosen_idx,
            "rejected_round": rejected_idx,
        }

    cumulative_both_recall = [
        round(sum(both_hits_by_round[: i + 1]) / (i + 1), 4)
        for i in range(rounds)
    ]

    return {
        "name": name,
        "sampling_strategy": sampling_strategy,
        "rounds": rounds,
        "top_k": top_k,
        "alpha": alpha,
        "both_evidence_recall": round(float(np.mean(both_hits_by_round)), 4),
        "any_evidence_recall": round(float(np.mean(any_hits_by_round)), 4),
        "mean_rollout_reward": round(float(np.mean(rewards)), 4),
        "evidence_pull_share": round(evidence_pull_share, 4),
        "chunk_selection_counts": counts,
        "top4_selected_chunks": top4_arms,
        "final_arm_values": [round(float(v), 4) for v in sampler.values.tolist()],
        "cumulative_both_recall": cumulative_both_recall,
        "rewards_by_round": [round(r, 4) for r in rewards],
        "dpo_pair": dpo_pair,
        "samples": samples,
    }


def run_demo(
    *,
    rounds: int = 30,
    top_k: int = 4,
    alpha: float = 1.0,
    seed: int = 42,
    sweep_alpha: bool = False,
) -> Dict[str, Any]:
    """Run the zero-GPU LongMab-PO multi-hop rollout comparison and return metrics."""
    chunk_texts = [f"{title}: {body}" for title, body in CASE_STUDY_CHUNKS]
    probe_sims = compute_probe_similarities(CASE_STUDY_PROBE, chunk_texts)

    init_rng = np.random.default_rng(seed)
    random_init = init_rng.uniform(0.0, 1.0, size=len(chunk_texts))

    strategies = [
        _run_single_strategy(
            "LongMab (UCB + Probe Init)",
            chunk_texts,
            probe_sims,
            sampling_strategy="ucb",
            rounds=rounds,
            top_k=top_k,
            alpha=alpha,
            seed=seed,
        ),
        _run_single_strategy(
            "w/o Init. (UCB + Random Init)",
            chunk_texts,
            random_init,
            sampling_strategy="ucb",
            rounds=rounds,
            top_k=top_k,
            alpha=alpha,
            seed=seed,
        ),
        _run_single_strategy(
            "w/o UCB (Random Sampling)",
            chunk_texts,
            np.zeros(len(chunk_texts), dtype=np.float64),
            sampling_strategy="random",
            rounds=rounds,
            top_k=top_k,
            alpha=0.0,
            seed=seed,
        ),
    ]

    result: Dict[str, Any] = {
        "question": CASE_STUDY_QUESTION,
        "ground_truth": CASE_STUDY_ANSWER,
        "num_chunks": len(chunk_texts),
        "evidence_indices": list(EVIDENCE_INDICES),
        "probe_similarities": [round(float(s), 4) for s in probe_sims.tolist()],
        "config": {
            "rounds": rounds,
            "top_k": top_k,
            "alpha": alpha,
            "seed": seed,
        },
        "strategies": strategies,
    }

    if sweep_alpha:
        sweep_results = []
        for a in [0.2, 0.5, 1.0, 2.0, 5.0]:
            res_a = _run_single_strategy(
                f"LongMab (alpha={a})",
                chunk_texts,
                probe_sims,
                sampling_strategy="ucb",
                rounds=rounds,
                top_k=top_k,
                alpha=a,
                seed=seed,
            )
            sweep_results.append(
                {
                    "alpha": a,
                    "both_evidence_recall": res_a["both_evidence_recall"],
                    "mean_rollout_reward": res_a["mean_rollout_reward"],
                    "evidence_pull_share": res_a["evidence_pull_share"],
                }
            )
        result["alpha_sweep"] = sweep_results

    return result


def format_demo_report(result: Dict[str, Any]) -> str:
    """Format a human-readable CLI summary table from ``run_demo`` output."""
    cfg = result["config"]
    lines = [
        "=" * 84,
        "LongMab-PO Zero-GPU Multi-Armed Bandit Chunk-Sampling Demo (ACL 2026 Main Oral)",
        "=" * 84,
        f"Question       : {result['question']}",
        f"Ground Truth   : {result['ground_truth']}",
        f"Document Setup : {result['num_chunks']} chunks | Bridge evidence buried at arms {result['evidence_indices']}",
        f"Rollout Config : T={cfg['rounds']} rounds | K={cfg['top_k']} chunks/round | alpha={cfg['alpha']} | seed={cfg['seed']}",
        "-" * 84,
        f"{'Method':<32} | {'2-Hop Recall':>12} | {'Mean Reward':>11} | {'Evid. Share':>11} | {'Top-4 Arms'}",
        "-" * 84,
    ]
    for s in result["strategies"]:
        lines.append(
            f"{s['name']:<32} | {s['both_evidence_recall']*100:>11.1f}% | "
            f"{s['mean_rollout_reward']:>11.3f} | {s['evidence_pull_share']*100:>10.1f}% | "
            f"{s['top4_selected_chunks']}"
        )
    lines.append("-" * 84)

    longmab_res = result["strategies"][0]
    counts = longmab_res["chunk_selection_counts"]
    lines.append("LongMab Chunk Selection Distribution (arms 0..15; * = bridge evidence):")
    bar_parts = []
    for idx, cnt in enumerate(counts):
        tag = "*" if idx in result["evidence_indices"] else " "
        bar_parts.append(f"[{idx:02d}{tag}:{cnt:2d}]")
    lines.append("  " + " ".join(bar_parts[:8]))
    lines.append("  " + " ".join(bar_parts[8:]))

    if "alpha_sweep" in result:
        lines.append("-" * 84)
        lines.append("Exploration Factor (alpha) Sensitivity Sweep (mirrors Paper Table 8):")
        lines.append(f"  {'alpha':>6} | {'2-Hop Recall':>12} | {'Mean Reward':>11} | {'Evid. Share':>11}")
        for row in result["alpha_sweep"]:
            lines.append(
                f"  {row['alpha']:>6.1f} | {row['both_evidence_recall']*100:>11.1f}% | "
                f"{row['mean_rollout_reward']:>11.3f} | {row['evidence_pull_share']*100:>10.1f}%"
            )

    pair = longmab_res["dpo_pair"]
    if pair is not None:
        lines.append("-" * 84)
        lines.append(
            f"Constructed DPO Pair (Stage-3 margin = {pair['margin']:.2f} | "
            f"chosen={pair['chosen_reward']:.2f} vs rejected={pair['rejected_reward']:.2f}):"
        )
        lines.append("  [Chosen  ] " + pair["chosen"].replace("\n", " | "))
        lines.append("  [Rejected] " + pair["rejected"].replace("\n", " | "))
    lines.append("=" * 84)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-GPU Multi-Armed Bandit chunk-sampling quickstart demo for LongMab-PO."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Run CPU-only mock multi-hop simulation (default: True).",
    )
    parser.add_argument("--rounds", type=int, default=30, help="Number of rollout rounds T (default: 30).")
    parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, default=4, help="Chunks selected per round K (default: 4).")
    parser.add_argument("--alpha", type=float, default=1.0, help="UCB exploration coefficient alpha (default: 1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    parser.add_argument(
        "--sweep-alpha",
        action="store_true",
        help="Also run exploration factor sweep over alpha in {0.2, 0.5, 1.0, 2.0, 5.0}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to save structured demo results as JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_demo(
        rounds=args.rounds,
        top_k=args.top_k,
        alpha=args.alpha,
        seed=args.seed,
        sweep_alpha=args.sweep_alpha,
    )
    print(format_demo_report(result))

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON summary to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

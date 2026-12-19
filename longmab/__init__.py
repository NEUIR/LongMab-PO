"""LongMab-PO: Multi-Armed Bandit-Guided Sampling for Long-Context LLM Preference Optimization."""

from longmab.bandit import RandomChunkSampler, UCBChunkSampler, simulate_bandit_rollout
from longmab.chunking import DEFAULT_STOP_LIST, chunk_docs, middle_truncate
from longmab.metrics import (
    F1_scorer,
    ans_prefixes,
    drqa_exact_match_score,
    evaluate_output,
    extract_answer,
    is_valid_probe_answer,
    normalize_answer,
    qa_f1_score,
    substring_exact_match_score,
)
from longmab.prompts import PROMPT_DICT
from longmab.vllm_utils import build_sampling_params

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DEFAULT_STOP_LIST",
    "F1_scorer",
    "PROMPT_DICT",
    "RandomChunkSampler",
    "UCBChunkSampler",
    "ans_prefixes",
    "build_sampling_params",
    "chunk_docs",
    "drqa_exact_match_score",
    "evaluate_output",
    "extract_answer",
    "is_valid_probe_answer",
    "middle_truncate",
    "normalize_answer",
    "qa_f1_score",
    "simulate_bandit_rollout",
    "substring_exact_match_score",
]

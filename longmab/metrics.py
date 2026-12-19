"""Answer extraction, QA metrics, and rollout reward computation for LongMab-PO."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence, Tuple, Union

ans_prefixes = [
    "answer:",
    "the answer is:",
    "final answer is:",
]


def extract_answer(pred: str) -> Tuple[str, bool]:
    """Extract the final answer span after recognized answer prefixes.

    Returns ``(extracted_answer, found_flag)``. Continues checking remaining
    prefixes if an earlier prefix matches at the end of the string with an
    empty tail.
    """
    pred_lower = (pred or "").lower()
    flag = False
    for prefix in ans_prefixes:
        idx = pred_lower.rfind(prefix)
        if idx == -1:
            continue
        if len(pred_lower) < idx + len(prefix) + 1:
            continue
        ans = pred_lower[idx + len(prefix) :].strip()
        if not ans:
            continue
        flag = True
        return ans, flag
    return pred_lower.strip(), flag


def normalize_answer(s: str) -> str:
    """Lowercase and strip punctuation, English articles, and extra whitespace."""
    if s is None:
        return ""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(str(s)))))


def substring_exact_match_score(
    prediction: str,
    ground_truth: Union[str, Sequence[str]],
) -> float:
    """Return 1.0 if any non-empty normalized truth is a substring of prediction."""
    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]
    norm_prediction = normalize_answer(prediction)
    if not norm_prediction:
        return 0.0
    for truth in ground_truth:
        norm_truth = normalize_answer(truth)
        if norm_truth and norm_truth in norm_prediction:
            return 1.0
    return 0.0


def drqa_exact_match_score(
    prediction: str,
    ground_truth: Union[str, Sequence[str]],
) -> float:
    """Return 1.0 if normalized prediction exactly matches any normalized truth."""
    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]
    norm_prediction = normalize_answer(prediction)
    if not norm_prediction:
        return 0.0
    for truth in ground_truth:
        norm_truth = normalize_answer(truth)
        if norm_truth and norm_prediction == norm_truth:
            return 1.0
    return 0.0


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1 score between normalized prediction and ground truth."""
    norm_prediction = normalize_answer(prediction)
    norm_truth = normalize_answer(ground_truth)

    prediction_tokens = norm_prediction.split()
    ground_truth_tokens = norm_truth.split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def F1_scorer(
    prediction: str,
    ground_truths: Union[str, Sequence[str]],
) -> float:
    """Maximum token-level F1 score across one or more reference answers."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    score = 0.0
    for ground_truth in ground_truths:
        score = max(score, qa_f1_score(prediction, ground_truth))
    return score


def evaluate_output(
    output: str,
    ground_truth: Union[str, Sequence[str]],
    *,
    full_response_subem: bool = True,
) -> float:
    """Compute rollout or preference-pair reward ``(SubEM + F1) / 2``.

    - ``full_response_subem=True`` (default, Stage 2 rollout / Paper Eq. 4 &
      Table 5): computes SubEM over the full response ``output`` to encourage
      exploration, and F1 over the extracted answer span when an answer prefix
      is present.
    - ``full_response_subem=False`` (Stage 3 pair construction in
      ``construct_po_data.py``): requires an explicit answer prefix and computes
      both SubEM and F1 on the extracted answer span to enforce format compliance.
    """
    pred_ans, flag = extract_answer(output)
    if full_response_subem:
        f1_score = F1_scorer(pred_ans, ground_truth) if flag else 0.0
        subem_score = substring_exact_match_score(output, ground_truth)
        return (subem_score + f1_score) / 2.0

    f1_score = 0.0
    subem_score = 0.0
    if flag:
        f1_score = F1_scorer(pred_ans, ground_truth)
        subem_score = substring_exact_match_score(pred_ans, ground_truth)
    return (subem_score + f1_score) / 2.0


def is_valid_probe_answer(pred: str, answer: str) -> bool:
    """Check whether a generated probe CoT ends with a valid non-empty answer."""
    match = re.search(r"the answer is (.*)", (pred or "").lower())
    if match is None:
        return False
    norm_pred = normalize_answer(match.group(1))
    norm_ans = normalize_answer(answer)
    if not norm_pred or not norm_ans:
        return False
    return (norm_ans in norm_pred) or (norm_pred in norm_ans)

import argparse
import json
import os
import random
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from longmab.chunking import middle_truncate
from longmab.metrics import (
    F1_scorer,
    ans_prefixes,
    evaluate_output as _evaluate_output,
    extract_answer,
    normalize_answer,
    qa_f1_score,
    substring_exact_match_score,
)

try:
    from longmab.prompts import PROMPT_DICT
except ImportError:
    from template import PROMPT_DICT

random.seed(42)


def read_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def custom_json_decoder(obj):
    if "id" in obj:
        obj["id"] = str(obj["id"])
    return obj


def evaluate_output(output, ground_truth, full_response_subem=False):
    """Stage-3 preference-pair scoring (default: answer-only SubEM + F1)."""
    return _evaluate_output(
        output, ground_truth, full_response_subem=full_response_subem
    )


def filter_metric(args):
    from transformers import AutoTokenizer

    random.seed(getattr(args, "seed", 42))
    full_response_subem = getattr(args, "reward_mode", "answer") == "full"

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    with open(args.input_dir, "r", encoding="utf-8") as file:
        data = [json.loads(line, object_hook=custom_json_decoder) for line in file]
    print(len(data))

    out_dir = os.path.dirname(args.output_dir)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output_dir, "w", encoding="utf-8") as output_file:
        for index, example in enumerate(data):
            ground_truth = example["answer"]
            all_predictions = []

            if "samples" in example:
                mab_preds = [
                    example["samples"][rollout_idx]["pred"]
                    for rollout_idx in range(len(example["samples"]))
                ]
                all_predictions.extend(mab_preds)
            else:
                raise NotImplementedError("syn_po_data error!")

            if not all_predictions:
                continue

            scores = [
                evaluate_output(
                    pred, ground_truth, full_response_subem=full_response_subem
                )
                for pred in all_predictions
            ]

            max_score = max(scores)
            min_score = min(scores)

            if max_score == min_score:
                continue

            max_indices = [i for i, s in enumerate(scores) if s == max_score]
            min_indices = [i for i, s in enumerate(scores) if s == min_score]

            random.shuffle(max_indices)
            random.shuffle(min_indices)

            chosen = all_predictions[max_indices[0]]
            rejected = all_predictions[min_indices[0]]

            query = example["input"]
            token_query = tokenizer([query])
            query_length = len(token_query.input_ids[0])

            chosen_len = len(tokenizer([chosen]).input_ids[0])
            rejected_len = len(tokenizer([rejected]).input_ids[0])
            max_response_len = max(chosen_len, rejected_len)

            context = example["context"]
            token_context = tokenizer([context]).input_ids[0]
            context_len = len(token_context)

            budget = args.max_prompt_length - 32 - query_length - max_response_len
            if context_len > budget:
                token_context = middle_truncate(token_context, budget)
            new_context = tokenizer.decode(token_context, skip_special_tokens=True)
            input_data = PROMPT_DICT["cot_answer"].format(
                context=new_context, question=query
            )

            if index == 0:
                message = [
                    {"role": "user", "content": input_data},
                ]
                prompt = tokenizer.apply_chat_template(
                    message,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                print(prompt)

            dpo_example = {
                "id": example["id"],
                "input": example["input"],
                "answer": example["answer"],
                "prompt": input_data,
                "chosen": chosen,
                "rejected": rejected,
                "chosen_reward": max_score,
                "rejected_reward": min_score,
                "chosen_index": max_indices[0],
                "rejected_index": min_indices[0],
            }
            output_file.write(json.dumps(dpo_example, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--input_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--max_prompt_length", type=int, default=8 * 1024)
    parser.add_argument(
        "--reward_mode",
        type=str,
        choices=["answer", "full"],
        default="answer",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    filter_metric(args)

import argparse
import json
import os
import sys

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from longmab.bandit import UCBChunkSampler
from longmab.metrics import (
    F1_scorer,
    ans_prefixes,
    evaluate_output,
    extract_answer,
    normalize_answer,
    qa_f1_score,
    substring_exact_match_score,
)
from longmab.vllm_utils import build_sampling_params

try:
    from longmab.prompts import PROMPT_DICT
except ImportError:
    from template import PROMPT_DICT


def custom_json_decoder(obj):
    if "id" in obj:
        obj["id"] = str(obj["id"])
    return obj


def run_ucb_batch_sampling(
    llm,
    tokenizer,
    sampling_params,
    batch_data,
    rounds=30,
    k=1,
    method=None,
    alpha=1.0,
    eps=1e-6,
    sampling_strategy="ucb",
    seed=None,
):
    """Run Multi-Armed Bandit (UCB or random) chunk rollout + LLM inference + reward update."""
    rng = np.random.default_rng(seed)

    for idx, item in enumerate(batch_data):
        if method == "probe_similarity":
            if "probe_similarity" in item:
                scores = item["probe_similarity"]
            else:
                raise NotImplementedError("score field error!")
        elif method == "query_similarity":
            if "query_similarity" in item:
                scores = item["query_similarity"]
            else:
                raise NotImplementedError("score field error!")
        elif method == "random":
            scores = rng.uniform(0.0, 1.0, size=len(item["chunks"]))
        else:
            raise NotImplementedError("init score error!")

        item_seed = None if seed is None else int(seed) + idx
        item["sampler"] = UCBChunkSampler(
            len(item["chunks"]),
            scores,
            alpha=alpha,
            eps=eps,
            sampling_strategy=sampling_strategy,
            seed=item_seed,
        )
        item["samples"] = []

    for round_id in range(rounds):
        print(f"Round {round_id + 1}/{rounds}")

        batch_prompts = []
        meta_info = []

        for item in batch_data:
            sampler = item["sampler"]
            selected = sampler.sample_k(k)
            selected_chunks = [item["chunks"][i] for i in sorted(selected)]

            context = "\n".join(selected_chunks)
            template = PROMPT_DICT["cot_answer"].format(
                context=context,
                question=item["input"],
            )
            message = [{"role": "user", "content": template}]
            prompt = tokenizer.apply_chat_template(
                message, tokenize=False, add_generation_prompt=True
            )

            batch_prompts.append(prompt)
            meta_info.append(
                {
                    "selected": selected,
                    "sampler": sampler,
                    "ground_truth": item["answer"],
                }
            )

        outputs = llm.generate(batch_prompts, sampling_params)

        for i, output in enumerate(outputs):
            pred = output.outputs[0].text
            reward = evaluate_output(pred, meta_info[i]["ground_truth"])

            sampler = meta_info[i]["sampler"]
            sampler.update(meta_info[i]["selected"], reward)

            batch_data[i]["samples"].append(
                {
                    "round": round_id,
                    "selected_indices": meta_info[i]["selected"].tolist(),
                    "reward": reward,
                    "score": sampler.values.tolist(),
                    "pred": pred,
                }
            )

    for item in batch_data:
        if isinstance(item, dict) and "sampler" in item:
            item.pop("sampler", None)

    return batch_data


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(args.input_dir, "r", encoding="utf-8") as file:
        data = [json.loads(line, object_hook=custom_json_decoder) for line in file]

    print(len(data))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    params_dict = {
        "n": 1,
        "best_of": 1,
        "presence_penalty": 1.0,
        "frequency_penalty": 0.0,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "use_beam_search": False,
        "length_penalty": 1,
        "early_stopping": False,
        "stop": None,
        "stop_token_ids": None,
        "ignore_eos": False,
        "max_tokens": args.max_tokens,
        "logprobs": None,
        "prompt_logprobs": None,
        "skip_special_tokens": True,
    }
    sampling_params = build_sampling_params(SamplingParams, **params_dict)
    cuda_num = getattr(args, "tensor_parallel_size", 1)
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=cuda_num,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        max_model_len=args.max_model_len,
    )

    out_dir = os.path.dirname(args.output_dir)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_dir, "w", encoding="utf-8") as outfile:
        num_items = len(data)
        for start_idx in range(0, num_items, args.batch_size):
            end_idx = min(start_idx + args.batch_size, num_items)
            print(f"processing batch {end_idx}/{num_items}")
            batch_data = data[start_idx:end_idx]
            batch_seed = None if args.seed is None else args.seed + start_idx
            new_batch_data = run_ucb_batch_sampling(
                llm=llm,
                tokenizer=tokenizer,
                sampling_params=sampling_params,
                batch_data=batch_data,
                rounds=args.rounds,
                k=args.top_k,
                method=args.init_method,
                alpha=args.alpha,
                eps=args.eps,
                sampling_strategy=args.sampling_strategy,
                seed=batch_seed,
            )

            for item in new_batch_data:
                json_str = json.dumps(item, ensure_ascii=False)
                outfile.write(json_str + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--input_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--batch_size", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument(
        "--init_method",
        type=str,
        choices=["random", "probe_similarity", "query_similarity"],
        default="probe_similarity",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument(
        "--sampling_strategy",
        type=str,
        choices=["ucb", "random"],
        default="ucb",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_model_len", type=int, default=30000)
    parser.add_argument("--max_tokens", type=int, default=1024)
    args = parser.parse_args()

    print(args)
    main(args)

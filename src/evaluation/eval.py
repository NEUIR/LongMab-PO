import argparse
import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from longmab.chunking import middle_truncate
from longmab.metrics import (
    F1_scorer,
    ans_prefixes,
    drqa_exact_match_score,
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

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object

DEFAULT_DATASETS = [
    "musique",
    "2wikimqa",
    "multifieldqa_en",
    "narrativeqa",
    "longbook_qa_eng",
]


def custom_json_decoder(obj):
    if "id" in obj:
        obj["id"] = str(obj["id"])
    return obj


class llmDataset(_TorchDataset):
    def __init__(self, data, tokenizer, max_input_length):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length

    def process_prompt(self, item):
        question = item["input"]
        context = item["context"]

        template = PROMPT_DICT["cot_answer"].format(context=context, question=question)

        input_ids = self.tokenizer.encode(template)
        if len(input_ids) > self.max_input_length:
            input_ids = middle_truncate(input_ids, self.max_input_length)
            template = self.tokenizer.decode(input_ids, skip_special_tokens=True)

        message = [
            {"role": "user", "content": template},
        ]
        prompt = self.tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
        )

        item["input_prompt"] = prompt
        return item

    def __getitem__(self, index):
        item = self.data[index]
        item = self.process_prompt(item)

        if index == 0:
            print(item)

        return item

    def __len__(self):
        return len(self.data)

    def Collactor(self, batch):
        id_list = [f["id"] for f in batch]
        input_list = [f["input"] for f in batch]
        context_list = [f["context"] for f in batch]
        answers = [f["answers"] for f in batch]
        input_prompt = [f["input_prompt"] for f in batch]

        return {
            "id": id_list,
            "input": input_list,
            "context": context_list,
            "answers": answers,
            "input_prompt": input_prompt,
        }


def _write_running_summary(logfile, cnt, total_len, max_len, total_em, total_f1, total_subem, header=None):
    logfile.write("*" * 50 + "\n")
    if header:
        logfile.write(f"{header}\n")
    logfile.write(f"Samples Evaluated: {cnt}\n")
    logfile.write(f"Prompt Length: {total_len / cnt:.4f}\n")
    logfile.write(f"Max Prompt Length: {max_len}\n")
    logfile.write(f"Total QA EM: {total_em / cnt:.4f}\n")
    logfile.write(f"Total QA F1: {total_f1 / cnt:.4f}\n")
    logfile.write(f"Total QA SubEM: {total_subem / cnt:.4f}\n")
    logfile.write("*" * 50 + "\n")


def inference(args):
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_name = os.path.basename(args.model_path.rstrip("/")) or "model"
    base_path = args.input_dir
    dataname = list(getattr(args, "datasets", None) or DEFAULT_DATASETS)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    params_dict = {
        "n": 1,
        "best_of": 1,
        "presence_penalty": 1.0,
        "frequency_penalty": 0.0,
        "temperature": args.temperature,
        "top_p": 0.95,
        "top_k": -1,
        "use_beam_search": False,
        "length_penalty": 1,
        "early_stopping": False,
        "stop": None,
        "stop_token_ids": None,
        "ignore_eos": False,
        "max_tokens": args.max_output_len,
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
        max_model_len=args.max_input_len + 2000,
    )

    dataset_summaries = {}

    for d in dataname:
        path = os.path.join(base_path, f"{d}.jsonl")

        with open(path, "r", encoding="utf-8") as file:
            data = [json.loads(line, object_hook=custom_json_decoder) for line in file]
        for i in range(len(data)):
            if "id" not in data[i]:
                data[i]["id"] = str(i + 1)

        dataset = llmDataset(data, tokenizer, args.max_input_len)
        dataloader = DataLoader(
            dataset=dataset, batch_size=args.batch_size, collate_fn=dataset.Collactor
        )

        dataset_out_dir = os.path.join(args.output_dir, model_name, d)
        os.makedirs(dataset_out_dir, exist_ok=True)
        jsonl_output_path = os.path.join(dataset_out_dir, f"preds_{d}.jsonl")
        log_path = os.path.join(dataset_out_dir, f"logs_{d}.txt")

        cnt = 0
        total_subem = 0.0
        total_em = 0.0
        total_f1 = 0.0
        total_len = 0
        max_len = 0

        with (
            open(jsonl_output_path, "w", encoding="utf-8") as jsonl_outfile,
            open(log_path, "w", encoding="utf-8") as logfile,
        ):
            logfile.write(f"Model loaded from {args.model_path}\n")
            for batch in tqdm(dataloader):
                input_prompt = batch["input_prompt"]
                outputs = llm.generate(input_prompt, sampling_params)
                cleaned_outputs = [output.outputs[0].text for output in outputs]
                maxindex = len(batch["id"])
                for index in range(maxindex):
                    logfile.write(f"Sample {cnt + 1}\n")
                    item_id = batch["id"][index]
                    question = batch["input"][index]
                    prompt = input_prompt[index]
                    answers = batch["answers"][index]
                    pred = cleaned_outputs[index]

                    logfile.write(f"QA prompt: {prompt[:1000] + prompt[-1000:]}\n")
                    logfile.write(f"Ground truth answer: {answers}\n")
                    logfile.write(f"LLM QA Response: \n{pred}\n")

                    sample_em_score = 0.0
                    sample_f1_score = 0.0
                    sample_subem_score = 0.0

                    pred_ans, flag = extract_answer(pred)
                    if flag:
                        sample_em_score = drqa_exact_match_score(pred_ans, answers)
                        sample_f1_score = F1_scorer(pred_ans, answers)
                        sample_subem_score = substring_exact_match_score(
                            pred_ans, answers
                        )
                    else:
                        logfile.write("No answer found in the response\n")

                    logfile.write(f"QA EM score: {sample_em_score}\n")
                    logfile.write(f"QA F1 score: {sample_f1_score:.4f}\n")
                    logfile.write(f"QA SubEM score: {sample_subem_score}\n")

                    total_subem += sample_subem_score
                    total_em += sample_em_score
                    total_f1 += sample_f1_score
                    total_len += len(prompt)
                    max_len = max(max_len, len(prompt))

                    if (cnt + 1) % 50 == 0:
                        _write_running_summary(
                            logfile,
                            cnt + 1,
                            total_len,
                            max_len,
                            total_em,
                            total_f1,
                            total_subem,
                        )
                    else:
                        logfile.write("*" * 50 + "\n")

                    output_item = {
                        "id": item_id,
                        "input": question,
                        "answers": answers,
                        "pred": pred,
                        "metric": {
                            "em": sample_em_score,
                            "f1": sample_f1_score,
                            "subem": sample_subem_score,
                        },
                    }

                    json_str = json.dumps(output_item, ensure_ascii=False)
                    jsonl_outfile.write(json_str + "\n")
                    cnt += 1

            # Always log final dataset summary (ensures En.QA 351-sample and <50 runs are recorded).
            if cnt > 0:
                _write_running_summary(
                    logfile,
                    cnt,
                    total_len,
                    max_len,
                    total_em,
                    total_f1,
                    total_subem,
                    header=f"FINAL SUMMARY ({d})",
                )
                dataset_summaries[d] = {
                    "num_samples": cnt,
                    "em": round(total_em / cnt, 6),
                    "f1": round(total_f1 / cnt, 6),
                    "subem": round(total_subem / cnt, 6),
                    "avg_prompt_len": round(total_len / cnt, 2),
                    "max_prompt_len": max_len,
                }
            else:
                dataset_summaries[d] = {
                    "num_samples": 0,
                    "em": 0.0,
                    "f1": 0.0,
                    "subem": 0.0,
                    "avg_prompt_len": 0.0,
                    "max_prompt_len": 0,
                }

    summary_dir = os.path.join(args.output_dir, model_name)
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "summary.json")
    non_empty = [v for v in dataset_summaries.values() if v["num_samples"] > 0]
    macro_avg = {
        "em": round(sum(v["em"] for v in non_empty) / len(non_empty), 6) if non_empty else 0.0,
        "f1": round(sum(v["f1"] for v in non_empty) / len(non_empty), 6) if non_empty else 0.0,
        "subem": round(sum(v["subem"] for v in non_empty) / len(non_empty), 6) if non_empty else 0.0,
    }
    summary_payload = {
        "model_path": args.model_path,
        "model_name": model_name,
        "datasets": dataset_summaries,
        "macro_average": macro_avg,
    }
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary_payload, sf, ensure_ascii=False, indent=2)
    print(f"Saved evaluation summary to {summary_path}")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--input_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--max_input_len", type=int, default=100000)
    parser.add_argument("--max_output_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    args = parser.parse_args()
    inference(args)

import argparse
import gc
import importlib.util
import json
import os
import sys
from typing import Any

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from longmab.chunking import chunk_docs as _chunk_docs
from longmab.metrics import is_valid_probe_answer, normalize_answer
from longmab.vllm_utils import build_sampling_params

try:
    from longmab.prompts import PROMPT_DICT
except ImportError:
    from template import PROMPT_DICT

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object


def custom_json_decoder(obj):
    if "id" in obj:
        obj["id"] = str(obj["id"])
    return obj


class llmDataset(_TorchDataset):
    def __init__(self, data, tokenizer, chunk_size=1500):
        self.data = data
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size

    def process_prompt(self, item):
        question = item["input"]
        answer = item["answer"]
        context = item["context"]

        chunks = self.chunk_docs(content=context, chunk_size=self.chunk_size)

        template = PROMPT_DICT["gen_probe"].format(
            context=context, question=question, answer=answer
        )
        message = [
            {"role": "user", "content": template},
        ]
        prompt = self.tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
        )

        item["input_prompt"] = [prompt]
        item["chunks"] = chunks

        return item

    def __getitem__(self, index):
        item = self.data[index]
        item = self.process_prompt(item)
        if index == 0:
            print(item)
        return item

    def __len__(self):
        return len(self.data)

    def chunk_docs(self, content, chunk_size, min_sentence=2, overlap=2):
        """Split a long document into overlapping sentence-aware chunks."""
        return _chunk_docs(
            content=content,
            token_len_fn=self.get_prompt_length,
            chunk_size=chunk_size,
            min_sentence=min_sentence,
            overlap=overlap,
        )

    def get_prompt_length(self, text, **kwargs: Any):
        return len(self.tokenizer.encode(text, **kwargs))

    def Collactor(self, batch):
        id_list = [f["id"] for f in batch]
        input_list = [f["input"] for f in batch]
        context_list = [f["context"] for f in batch]
        chunks_list = [f["chunks"] for f in batch]
        input_prompt = [f["input_prompt"] for f in batch]
        answer_list = [f["answer"] for f in batch]
        num_tokens = [
            f.get("num_tokens", len(str(f["context"]).split())) for f in batch
        ]

        return {
            "id": id_list,
            "input": input_list,
            "context": context_list,
            "chunks": chunks_list,
            "input_prompt": input_prompt,
            "answer": answer_list,
            "num_tokens": num_tokens,
        }


def generate_probe(args):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(args.input_dir, "r", encoding="utf-8") as file:
        data = [json.loads(line, object_hook=custom_json_decoder) for line in file][
            args.start : args.end
        ]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    dataset = llmDataset(data, tokenizer, chunk_size=args.chunk_size)
    dataloader = DataLoader(
        dataset=dataset, batch_size=args.n, collate_fn=dataset.Collactor
    )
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

    probe_data = []
    try:
        for batch in tqdm(dataloader):
            input_prompt = batch["input_prompt"]
            flattened_input_prompt = [
                item for sublist in input_prompt for item in sublist
            ]
            outputs = llm.generate(flattened_input_prompt, sampling_params)
            cleaned_outputs = [output.outputs[0].text for output in outputs]
            maxindex = len(batch["id"])
            for index in range(maxindex):
                item_id = batch["id"][index]
                question = batch["input"][index]
                context = batch["context"][index]
                chunks = batch["chunks"][index]
                answer = batch["answer"][index]
                num_tokens = batch["num_tokens"][index]
                pred = cleaned_outputs[index]
                if is_valid_probe_answer(pred, answer):
                    output_item = {
                        "id": item_id,
                        "input": question,
                        "context": context,
                        "chunks": chunks,
                        "answer": answer,
                        "probe": pred,
                        "num_tokens": num_tokens,
                    }
                    probe_data.append(output_item)
    finally:
        # Release vLLM GPU memory before loading MiniCPM-Embedding in compute_score().
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return probe_data


def compute_score(args, probe_data):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    out_dir = os.path.dirname(args.output_dir)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    requested_device = getattr(args, "device", "auto")
    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested_device

    model_kwargs = {}
    if device.startswith("cuda"):
        model_kwargs["torch_dtype"] = torch.float16
        if importlib.util.find_spec("flash_attn") is not None:
            model_kwargs["attn_implementation"] = "flash_attention_2"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = SentenceTransformer(
        args.embedding_model_path,
        device=device,
        trust_remote_code=True,
        model_kwargs=model_kwargs,
    )

    with open(args.output_dir, "w", encoding="utf-8") as output_file:
        with tqdm(total=len(probe_data), desc="Processing COT Data") as pbar:
            for item in probe_data:
                probe = item["probe"]
                chunks = item["chunks"]

                probe_embedding = model.encode([probe]).tolist()
                chunk_embeddings = model.encode(chunks).tolist()

                probe_tensor = torch.tensor(
                    probe_embedding, dtype=torch.float32, device=device
                )
                chunks_tensor = torch.tensor(
                    chunk_embeddings, dtype=torch.float32, device=device
                )

                probe_tensor = F.normalize(probe_tensor, p=2, dim=1)
                chunks_tensor = F.normalize(chunks_tensor, p=2, dim=1)

                similarity_score = torch.matmul(probe_tensor, chunks_tensor.T)
                similarity_score = similarity_score.cpu().numpy().tolist()

                item["probe_similarity"] = similarity_score[0]
                json_str = json.dumps(item, ensure_ascii=False)
                output_file.write(json_str + "\n")
                pbar.update(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--embedding_model_path", type=str)
    parser.add_argument("--input_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--chunk_size", type=int, default=1500)
    parser.add_argument("--max_model_len", type=int, default=30000)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=2000)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    print(args)
    probe_data = generate_probe(args)
    compute_score(args, probe_data)

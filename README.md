<div align="center">

<h1>Chunks as Arms: Multi-Armed Bandit-Guided Sampling for Long-Context LLM Preference Optimization</h1>

<p>
  <strong>Shaohua Duan<sup>1*</sup>, Pengcheng Huang<sup>1*</sup>, Xinze Li<sup>1*</sup>, Zhenghao Liu<sup>1†</sup>, Xiaoyuan Yi<sup>2</sup>, Yukun Yan<sup>3</sup>, Shuo Wang<sup>3</sup>, Yu Gu<sup>1</sup>, Ge Yu<sup>1</sup>, Maosong Sun<sup>3</sup></strong><br>
  <sup>1</sup>Northeastern University &nbsp;&middot;&nbsp; <sup>2</sup>Microsoft Research Asia &nbsp;&middot;&nbsp; <sup>3</sup>Tsinghua University<br>
  <em>* Equal contribution &nbsp;&middot;&nbsp; † Corresponding author</em>
</p>

<p>
  <a href="https://aclanthology.org/2026.acl-long.161/"><img src="https://img.shields.io/badge/ACL%202026-Main%20(Oral)-b31b1b" alt="ACL 2026 Main Oral"></a>
  <a href="https://passionate11.github.io/LongMab-PO-project-page/"><img src="https://img.shields.io/badge/Project-Page-2563eb" alt="Project Page"></a>
  <a href="https://colab.research.google.com/github/NEUIR/LongMab-PO/blob/main/notebooks/LongMab_PO_Quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://doi.org/10.18653/v1/2026.acl-long.161"><img src="https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2026.acl--long.161-0ea5e9" alt="DOI"></a>
  <a href="https://arxiv.org/abs/2508.13993"><img src="https://img.shields.io/badge/arXiv-2508.13993-b31b1b" alt="arXiv"></a>
</p>
<p>
  <a href="https://huggingface.co/spaces/chengpingan/long-context-preference-optimization"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-Interactive%20Demo-f59e0b" alt="HF Space"></a>
  <a href="https://huggingface.co/collections/rocketduan/longmab-po-68a7241776ad26006038efa3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Models-Checkpoints-blue" alt="HF Checkpoints"></a>
  <a href="https://huggingface.co/datasets/chengpingan/long-context-dpo-bandit-sampling-results"><img src="https://img.shields.io/badge/HF%20Dataset-Results%20Tables-ff9d00?logo=huggingface&logoColor=white" alt="HF Result Dataset"></a>
  <a href="https://doi.org/10.5281/zenodo.25411818"><img src="https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25411818-1682d4?logo=zenodo&logoColor=white" alt="Zenodo DOI"></a>
</p>
<p>
  <a href="https://modelscope.cn/datasets/pingan1112321/long-context-dpo-bandit-sampling-results"><img src="https://img.shields.io/badge/ModelScope-Results%20Mirror-624aff" alt="ModelScope Mirror"></a>
  <a href="https://www.kaggle.com/datasets/burkina/longmab-po-long-context-dpo-results"><img src="https://img.shields.io/badge/Kaggle-Results%20Dataset-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle Dataset"></a>
  <a href="https://www.kaggle.com/code/burkina/starter-longmab-po-ucb-bandit-analysis"><img src="https://img.shields.io/badge/Kaggle-Starter%20Notebook-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle Starter Notebook"></a>
  <a href="https://github.com/NEUIR/LongMab-PO/actions/workflows/ci.yml"><img src="https://github.com/NEUIR/LongMab-PO/actions/workflows/ci.yml/badge.svg" alt="Zero-GPU CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
</p>

</div>

---

## ⚡ 30-Second One-Click Quickstart (Zero GPU)

Try the real Multi-Armed Bandit (`UCBChunkSampler`) rollout, probe-similarity initialization, reward shaping, and DPO preference-pair construction immediately on **CPU (<1s, zero downloads)**:

- **In browser (one click)**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEUIR/LongMab-PO/blob/main/notebooks/LongMab_PO_Quickstart.ipynb)
- **Locally (3 lines)**:

```bash
git clone https://github.com/NEUIR/LongMab-PO.git && cd LongMab-PO
pip install -e .
longmab-demo --mock
```

Pass `--sweep-alpha` to run the exploration-factor sensitivity sweep ($\alpha \in \{0.2, 0.5, 1.0, 2.0, 5.0\}$), or `--out demo_summary.json` to export structured rollout traces.

### Reproduction Recipes

| Goal | Hardware | Command | Expected Runtime / Output |
| :--- | :--- | :--- | :--- |
| **Zero-GPU MAB Rollout Demo** | CPU only | `pip install -e . && longmab-demo --mock` | `< 1s`; compares LongMab vs `w/o Init.` vs `w/o UCB` & prints DPO pair |
| **Unit & Smoke Test Suite** | CPU only | `pip install -e ".[dev]" && pytest -vv` | `< 5s`; verifies UCB Eq. (6), metrics, chunking, configs & scripts |
| **3-Stage Preference Data Synthesis** | 1× 80GB GPU | `bash scripts/gen_probe.sh && bash scripts/rollout.sh && bash scripts/construct_po_data.sh` | Generates `data/train_data/1500/step3_dpodata_prompt8192.jsonl` |
| **DPO LoRA Training (LLaMA-Factory)** | 4× 80GB GPU | `bash scripts/llama3_dpo.sh` (or `bash scripts/qwen2_dpo.sh`) | Saves LoRA adapter to `checkpoint/{llama3,qwen}_longmab_po_lora` |
| **Merge LoRA & 5-Task Evaluation** | 1× 80GB GPU | `llamafactory-cli export ...` → `MODEL_PATH=<merged> bash scripts/eval.sh` | Saves per-task predictions, logs & `result/<model>/summary.json` |

<details>
<summary><strong>🇨🇳 中文速览 &amp; 一键复现 (Chinese Quick Overview)</strong></summary>

- **核心思想**：**LongMab-PO**（**ACL 2026 Main Oral**）将长文本分块采样建模为**多臂老虎机（Multi-Armed Bandit, MAB）**问题：每个文本块作为一个臂，使用探针推理链（Probe CoT）与文本块的语义相似度初始化臂价值，并在 $T=30$ 轮 rollout 中通过 **UCB** 平衡探索与利用，动态选出 Top-$K$ 信息块采样高质量且多样化的推理轨迹，进而构造 DPO 偏好对训练长上下文大模型。
- **零 GPU 30 秒体验**：
  ```bash
  git clone https://github.com/NEUIR/LongMab-PO.git && cd LongMab-PO
  pip install -e .
  longmab-demo --mock --sweep-alpha
  ```
- **开箱即用模型权重**：已在 Hugging Face 发布合并后的完整权重 [`rocketduan/Llama-3.1-8B-Instruct-LongMab-PO`](https://huggingface.co/rocketduan/Llama-3.1-8B-Instruct-LongMab-PO) 和 [`rocketduan/Qwen-2.5-7B-Instruct-LongMab-PO`](https://huggingface.co/rocketduan/Qwen-2.5-7B-Instruct-LongMab-PO)，下载后可直接通过 `MODEL_PATH=... bash scripts/eval.sh` 评测。
- **全流程 GPU 复现**：按顺序执行 `bash scripts/gen_probe.sh` → `bash scripts/rollout.sh` → `bash scripts/construct_po_data.sh` → `bash scripts/llama3_dpo.sh`（或 `qwen2_dpo.sh`）→ `llamafactory-cli export` 合并 LoRA → `bash scripts/eval.sh`（脚本均支持在仓库根目录直接运行及环境变量覆写）。
- **直达入口**：[项目主页](https://passionate11.github.io/LongMab-PO-project-page/) · [交互式 HF Space](https://huggingface.co/spaces/chengpingan/long-context-preference-optimization) · [HF 结果数据集](https://huggingface.co/datasets/chengpingan/long-context-dpo-bandit-sampling-results) · [Zenodo 永久 DOI](https://doi.org/10.5281/zenodo.25411818) · [ModelScope 魔搭镜像](https://modelscope.cn/datasets/pingan1112321/long-context-dpo-bandit-sampling-results) · [Kaggle 数据集](https://www.kaggle.com/datasets/burkina/longmab-po-long-context-dpo-results) · [Kaggle 入门 Notebook](https://www.kaggle.com/code/burkina/starter-longmab-po-ucb-bandit-analysis)

</details>

---

## Overview

**LongMab-PO** leverages a Multi-Armed Bandit (MAB) rollout strategy to identify the most informative chunks from a long context, sampling high-quality and diverse reasoning responses to construct preference pairs for Direct Preference Optimization (DPO):

1. **Chunking & Probe Initialization**: Split long context $C$ into overlapping 1,500-token sentence-aware chunks $\{C_i\}_{i=1}^n$, generate a reference Probe CoT $y_{\text{Probe}}$, and initialize arm values via cosine similarity $\mu_i(1) = \cos(\text{Emb}(y_{\text{Probe}}), \text{Emb}(C_i))$ using `openbmb/MiniCPM-Embedding`.
2. **UCB-Guided Multi-Round Rollout**: Across $T=30$ rounds, select Top-$K$ chunks ($K=4$, $\alpha=1.0$, $\epsilon=10^{-6}$) via
   $$\text{UCB}_t(C_i) = \mu_i(t) + \alpha \sqrt{\frac{2 \ln t}{n_i(t) + \epsilon}}$$
   score each generated CoT response with $r(\tilde{y}) = \tfrac{1}{2}\big(\text{SubEM}(\tilde{y}, y^*) + \text{F1}(\text{Ans}(\tilde{y}), y^*)\big)$, and incrementally update selected chunk arms.
3. **Preference Construction & Full-Context DPO**: Pair highest- and lowest-reward trajectories $(y^+, y^-)$ with the full context $(C, q)$ and train via DPO.

![](fig/main.png)

---

## Main Results (ACL 2026 Table 1)

Evaluated across 5 long-context QA benchmarks (1,101 samples total: LongBench **MuSiQue**, **2WikiMultihopQA**, **MultiFieldQA-En**, **NarrativeQA**, and InfiniteBench **En.QA**):

| Backbone | Method | MuSiQue<br>SubEM / F1 | 2WikiMQA<br>SubEM / F1 | MFQA-En<br>SubEM / F1 | NarrativeQA<br>SubEM / F1 | En.QA<br>SubEM / F1 | **Avg.<br>SubEM / F1** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.1-8B-Instruct** | Vanilla LLM | 33.50 / 36.56 | 69.50 / 65.45 | 18.66 / 44.34 | 18.00 / 26.61 | 26.49 / 32.19 | 33.23 / 41.03 |
| | LongAlpaca (SFT) | 34.00 / 38.36 | 69.50 / 63.64 | 16.66 / 40.67 | 16.50 / 26.88 | 27.35 / 30.58 | 32.80 / 40.03 |
| | LongAlign (SFT) | 36.50 / 37.62 | 69.00 / 59.35 | 22.00 / 48.49 | 18.50 / 26.38 | 23.93 / 24.85 | 33.99 / 39.34 |
| | LongMab-SFT | 35.00 / 39.60 | 69.00 / 65.45 | 21.33 / 45.03 | 15.50 / 24.98 | 23.93 / 27.33 | 32.95 / 40.48 |
| | LongReward-PO | 40.50 / 41.41 | 68.50 / 63.23 | 20.00 / 44.70 | 16.50 / 25.92 | 26.21 / 24.20 | 34.34 / 39.89 |
| | SeaLong-PO | 37.50 / 40.52 | 68.00 / 67.07 | 19.33 / 44.12 | 16.00 / 26.45 | 27.06 / 32.06 | 33.58 / 42.04 |
| | Logo-PO | 43.50 / 46.58 | 63.00 / 61.74 | 19.00 / 44.39 | 18.50 / 28.05 | 26.67 / 32.69 | 34.13 / 42.69 |
| | LongFaith-PO | 44.00 / 49.23 | 75.50 / **72.80** | 20.66 / 48.10 | 9.50 / 23.26 | 24.30 / 22.35 | 34.79 / 43.15 |
| | **LongMab-PO (Ours)** | **50.00 / 52.15** | **76.00** / 68.60 | **26.00 / 51.26** | **20.00 / 28.61** | **32.76 / 36.55** | **40.95 / 47.43** |
| **Qwen-2.5-7B-Instruct** | Vanilla LLM | 33.50 / 30.52 | 58.00 / 50.14 | 28.00 / 45.12 | 15.00 / 18.29 | 25.64 / 22.38 | 32.03 / 33.29 |
| | LongAlpaca (SFT) | 32.50 / 33.90 | 55.50 / 50.75 | 24.66 / 45.88 | 17.50 / 19.72 | 29.34 / 23.82 | 31.90 / 34.81 |
| | LongAlign (SFT) | 28.50 / 31.09 | 52.00 / 52.02 | 23.33 / **49.76** | 15.50 / 21.98 | 25.07 / 25.61 | 28.88 / 36.09 |
| | LongMab-SFT | 36.50 / 39.32 | 59.50 / 58.34 | 21.33 / 44.06 | 15.50 / 22.17 | 26.29 / 28.01 | 31.82 / 38.38 |
| | LongReward-PO | 37.50 / 33.37 | 62.00 / 50.75 | **29.33** / 44.89 | 15.50 / 17.67 | 28.20 / 21.77 | 34.51 / 33.69 |
| | SeaLong-PO | 43.00 / 22.09 | 67.00 / 36.39 | 27.33 / 41.08 | **18.00** / 16.27 | 28.20 / 16.95 | 36.71 / 26.56 |
| | Logo-PO | 41.00 / 36.48 | 63.00 / 57.20 | 24.67 / 49.18 | 15.50 / 18.28 | 28.00 / 28.47 | 34.43 / 37.92 |
| | LongFaith-PO | **48.50 / 43.38** | 66.00 / 53.93 | 24.67 / 38.08 | 12.00 / 17.03 | 23.07 / 18.55 | 34.85 / 34.19 |
| | **LongMab-PO (Ours)** | 44.00 / 43.25 | **67.50 / 62.97** | 25.33 / 48.07 | **18.00 / 25.14** | **30.48 / 31.88** | **37.06 / 42.26** |

- **Highlights**: **+7.72 SubEM / +6.40 F1** over Vanilla on Llama-3.1-8B-Instruct (**+6.16 / +4.28** over best baseline LongFaith-PO), and **+5.03 SubEM / +8.97 F1** over Vanilla on Qwen-2.5-7B-Instruct.
- **Scaling & Extrapolation (Tables 9–11)**: Consistently generalizes to `Qwen2.5-14B-Instruct` (**42.15 / 45.84**, +6.27 F1 vs Vanilla), `Qwen3-8B` (**39.75 / 46.82**), and 16k→128k LV-Eval HotPotWikiQA-mixup (**29.58 / 26.28** vs Vanilla 22.71 / 22.03).

---

## Released Resources & Mirrors

All verified ACL 2026 benchmark result tables (Tables 1–3, 5–11 CSVs + synthetic UCB bandit fixture, MIT licensed; no raw third-party benchmark data redistributed), interactive demos, and released checkpoints are available across multiple permanent mirrors:

| Resource | Description | Link |
| :--- | :--- | :--- |
| **Hugging Face Result Dataset** | Verified ACL 2026 CSV result tables & synthetic bandit analysis fixture (`MIT`). | [🤗 long-context-dpo-bandit-sampling-results](https://huggingface.co/datasets/chengpingan/long-context-dpo-bandit-sampling-results) |
| **Zenodo Permanent Archive** | Archival snapshot with citable persistent DOI (`10.5281/zenodo.25411818`). | [Zenodo DOI](https://doi.org/10.5281/zenodo.25411818) |
| **ModelScope (魔搭) Mirror** | Public China mirror of the verified result tables & bandit fixture. | [ModelScope Dataset](https://modelscope.cn/datasets/pingan1112321/long-context-dpo-bandit-sampling-results) |
| **Kaggle Dataset & Notebook** | Public Kaggle result dataset plus an executable UCB bandit analysis starter notebook. | [Kaggle Dataset](https://www.kaggle.com/datasets/burkina/longmab-po-long-context-dpo-results) · [Starter Notebook](https://www.kaggle.com/code/burkina/starter-longmab-po-ucb-bandit-analysis) |
| **Interactive Demos & Models** | Live zero-GPU browser Space, Colab quickstart, project page, and merged DPO checkpoints. | [🤗 HF Space](https://huggingface.co/spaces/chengpingan/long-context-preference-optimization) · [🤗 HF Models](https://huggingface.co/collections/rocketduan/longmab-po-68a7241776ad26006038efa3) · [Project Page](https://passionate11.github.io/LongMab-PO-project-page/) |

---

## Setup

Clone the repository:

```bash
git clone https://github.com/NEUIR/LongMab-PO.git
cd LongMab-PO
```

### Option A: CPU-Only Core (Demo, Library & Unit Tests)

```bash
pip install -e ".[dev]"
pytest -vv
```

### Option B: Full GPU Environment (Data Synthesis, DPO Training & Evaluation)

Requires Python >= 3.10 (tested on Python 3.10.15) and CUDA GPUs:

```bash
conda create -n longmab python=3.10 -y
conda activate longmab
pip install -r requirements.txt
pip install -e .
# Optional (accelerates MiniCPM-Embedding on CUDA GPUs; automatically falls back if absent):
# pip install flash-attn --no-build-isolation
```

---

## Training LongMab-PO

> **Skip training?** Download our released merged checkpoints directly from the [Hugging Face Collection](https://huggingface.co/collections/rocketduan/longmab-po-68a7241776ad26006038efa3) (`rocketduan/Llama-3.1-8B-Instruct-LongMab-PO`, `rocketduan/Qwen-2.5-7B-Instruct-LongMab-PO`) and jump to [Evaluation](#evaluation).
>
> **Use pre-built preference data?** Download ready-to-use raw/synthetic preference data and evaluation sets from [Google Drive](https://drive.google.com/drive/folders/1Mgqx54ZarGC5UR4CL4uRaoMBTq3VQKOf?ths=true) and jump to [3. DPO Training](#3-dpo-training).

### 1. Prepare the Training Data

Follow [SeaLong](https://github.com/SihengLi99/SEALONG/tree/main) to synthesize raw long-context training data or download it from [Google Drive](https://drive.google.com/drive/folders/1Mgqx54ZarGC5UR4CL4uRaoMBTq3VQKOf?ths=true) and place it in `data/train_data/`.

Each JSONL line requires four fields (`num_tokens` is optional and computed automatically if omitted):

```json
{
  "id": 1,
  "input": "The input question (str)",
  "answer": "The ground truth answer to the question (str)",
  "context": "The synthesized long context (str)"
}
```

### 2. Run the 3-Stage LongMab-PO Data Synthesis Pipeline

All scripts work from **either** the repository root (`bash scripts/<name>.sh`) or inside `scripts/`, and support environment variable overrides (`MODEL_PATH`, `CUDA_VISIBLE_DEVICES`, `ALPHA`, `SAMPLING_STRATEGY`, `TENSOR_PARALLEL_SIZE`, etc.):

**(1) Generate Probe CoT & Chunk Similarities** (requires [`openbmb/MiniCPM-Embedding`](https://huggingface.co/openbmb/MiniCPM-Embedding)):
```bash
bash scripts/gen_probe.sh
```

**(2) Run Multi-Armed Bandit Rollout** (default: UCB with `ALPHA=1.0`, `ROUNDS=30`, `TOP_K=4`):
```bash
bash scripts/rollout.sh
# Ablation example (Table 2 `w/o UCB`):
# SAMPLING_STRATEGY=random bash scripts/rollout.sh
```

**(3) Construct Preference Data Pairs**:
```bash
bash scripts/construct_po_data.sh
```

This writes `data/train_data/1500/step3_dpodata_prompt8192.jsonl`, already registered under both `llama3_longmab_dpo_data` and `qwen_longmab_dpo_data` in `data/data_info.json`.

### 3. DPO Training (LLaMA-Factory)

Install [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) (`llamafactory-cli`). Our provided configs (`scripts/llama3_qlora_dpo.yaml`, `scripts/qwen2_qlora_dpo.yaml`) train bf16 LoRA adapters matching Paper §4 (`lora_target: all`, `lr=2e-5`, `2 epochs`, `pref_beta=0.1`, `cutoff_len=8500`) using the included DeepSpeed ZeRO-2 config (`scripts/ds_z2_config.json`):

```bash
bash scripts/llama3_dpo.sh
# or for Qwen2.5-7B-Instruct:
bash scripts/qwen2_dpo.sh
```

*(Note: Filenames `*_qlora_dpo.yaml` are preserved for backwards compatibility; neither sets `quantization_bit` so they perform standard bf16 LoRA DPO as reported in the paper.)*

### 4. Merge LoRA Adapter before vLLM Evaluation

Before running `scripts/eval.sh` with vLLM, merge the trained LoRA adapter into the base model using `llamafactory-cli export`:

```bash
llamafactory-cli export \
  --model_name_or_path meta-llama/Llama-3.1-8B-Instruct \
  --adapter_name_or_path checkpoint/llama3_longmab_po_lora \
  --template llama3 \
  --finetuning_type lora \
  --export_dir checkpoint/llama3_longmab_po_merged \
  --export_size 4 \
  --export_legacy_format false
```

---

## Evaluation

Download the 5 evaluation datasets from [Google Drive](https://drive.google.com/drive/folders/1Mgqx54ZarGC5UR4CL4uRaoMBTq3VQKOf?ths=true) (or [LongBench](https://huggingface.co/datasets/zai-org/LongBench) and [InfiniteBench](https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench)) into `data/test_data/` (`musique.jsonl`, `2wikimqa.jsonl`, `multifieldqa_en.jsonl`, `narrativeqa.jsonl`, `longbook_qa_eng.jsonl`):

```bash
MODEL_PATH="rocketduan/Llama-3.1-8B-Instruct-LongMab-PO" bash scripts/eval.sh
# Evaluate a subset of benchmarks:
MODEL_PATH="rocketduan/Llama-3.1-8B-Instruct-LongMab-PO" bash scripts/eval.sh --datasets musique 2wikimqa
```

Evaluation writes per-dataset predictions (`preds_<dataset>.jsonl`), full logs (`logs_<dataset>.txt`, including final summary metrics across all samples including 351-sample `En.QA`), and an aggregated `result/<model_name>/summary.json` with macro-averaged EM / F1 / SubEM.

---

## Acknowledgement

We gratefully acknowledge the open-source projects and benchmarks that LongMab-PO builds upon:
- [**MuSiQue**](https://github.com/StonyBrookNLP/musique) (CC-BY-4.0)
- [**LongBench**](https://github.com/THUDM/LongBench) (Apache-2.0) & [**InfiniteBench**](https://github.com/OpenBMB/InfiniteBench) (MIT)
- [**LLaMA-Factory**](https://github.com/hiyouga/LLaMA-Factory) & [**vLLM**](https://github.com/vllm-project/vllm)

---

## Citation

If you find LongMab-PO helpful in your research, please cite our **ACL 2026 Main (Oral)** paper:

```bibtex
@inproceedings{duan-etal-2026-chunks,
    title = "Chunks as Arms: Multi-Armed Bandit-Guided Sampling for Long-Context {LLM} Preference Optimization",
    author = "Duan, Shaohua  and
      Huang, Pengcheng  and
      Li, Xinze  and
      Liu, Zhenghao  and
      Yi, Xiaoyuan  and
      Yan, Yukun  and
      Wang, Shuo  and
      Gu, Yu  and
      Yu, Ge  and
      Sun, Maosong",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.161/",
    doi = "10.18653/v1/2026.acl-long.161",
    pages = "3559--3575",
    ISBN = "979-8-89176-390-6"
}
```

---

## License

This repository's source code is released under the [MIT License](LICENSE). Downstream benchmarks follow their respective upstream licenses (MuSiQue: CC-BY-4.0; LongBench: Apache-2.0; InfiniteBench: MIT).

## Contact Us

If you have questions, suggestions, or bug reports, please open a [GitHub Issue](https://github.com/NEUIR/LongMab-PO/issues) or email us:

```text
2471995@stu.neu.edu.cn
```

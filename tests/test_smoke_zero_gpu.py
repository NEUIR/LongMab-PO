"""Comprehensive zero-GPU smoke & unit tests for LongMab-PO."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from longmab.bandit import RandomChunkSampler, UCBChunkSampler, simulate_bandit_rollout
from longmab.chunking import chunk_docs, middle_truncate
from longmab.demo import run_demo
from longmab.metrics import (
    F1_scorer,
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

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module_from_path(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. UCBChunkSampler math, edge cases & convergence
# ---------------------------------------------------------------------------


def test_ucb_eq6_exact_math() -> None:
    init_scores = [0.2, 0.8, 0.5, 0.1]
    alpha = 1.5
    eps = 1e-6
    sampler = UCBChunkSampler(len(init_scores), init_scores, alpha=alpha, eps=eps)

    # Round t = 1: ln(1) = 0 -> bonus is 0 -> selects strictly by init_scores
    sel_t1 = sampler.sample_k(2)
    assert sampler.total_rounds == 1
    assert sel_t1.tolist() == [1, 2]
    np.testing.assert_allclose(sampler.compute_ucb_scores(), np.array(init_scores), atol=1e-12)

    # Update arm 1 and 2 with reward 0.6 -> per-arm lr = 1 / (counts[i] + 1) = 1/2
    sampler.update(sel_t1, reward=0.6)
    expected_values = np.array([0.2, 0.7, 0.55, 0.1], dtype=np.float64)
    expected_counts = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    np.testing.assert_allclose(sampler.values, expected_values, atol=1e-12)
    np.testing.assert_allclose(sampler.counts, expected_counts, atol=1e-12)

    # Round t = 2: verify exact Eq. (6) formula
    expected_ucb_t2 = expected_values + alpha * np.sqrt(
        2.0 * math.log(2.0) / (expected_counts + eps)
    )
    np.testing.assert_allclose(
        sampler.compute_ucb_scores(round_num=2), expected_ucb_t2, atol=1e-12
    )
    # Unvisited arms 0 and 3 receive huge exploration bonus and must be selected next
    sel_t2 = sampler.sample_k(2)
    assert set(sel_t2.tolist()) == {0, 3}


def test_ucb_alpha_sensitivity_ordering() -> None:
    counts_state = [0.0, 5.0]
    values_state = [0.4, 0.6]

    s_low = UCBChunkSampler(2, values_state, alpha=0.2)
    s_high = UCBChunkSampler(2, values_state, alpha=2.0)
    s_low.counts = np.array(counts_state, dtype=np.float64)
    s_high.counts = np.array(counts_state, dtype=np.float64)
    s_low.total_rounds = 10
    s_high.total_rounds = 10

    diff_low = s_low.compute_ucb_scores()[0] - s_low.values[0]
    diff_high = s_high.compute_ucb_scores()[0] - s_high.values[0]
    assert diff_high == pytest.approx(diff_low * 10.0, rel=1e-12)


def test_ucb_float64_dtype_and_k_guards() -> None:
    # Integer init_scores must NOT truncate subsequent float updates to int
    sampler = UCBChunkSampler(3, [0, 1, 0])
    assert sampler.values.dtype == np.float64
    sampler.update([0], reward=0.5)
    assert sampler.values[0] == pytest.approx(0.25, abs=1e-12)

    # k <= 0 must return empty array (not all arms via [-0:])
    empty_zero = sampler.sample_k(0)
    empty_neg = sampler.sample_k(-2)
    assert empty_zero.size == 0
    assert empty_neg.size == 0
    assert sampler.total_rounds == 0

    # k > n_arms clamps cleanly to n_arms
    all_arms = sampler.sample_k(10)
    assert len(all_arms) == 3
    assert set(all_arms.tolist()) == {0, 1, 2}


def test_ucb_paper_eq12_update_rule() -> None:
    sampler = UCBChunkSampler(2, [0.2, 0.8], update_rule="paper_eq12")
    sampler.total_rounds = 4
    sampler.update([0], reward=1.0)
    # (0.2 * 3 + 1.0) / 4 = 0.4
    assert sampler.values[0] == pytest.approx(0.4, abs=1e-12)
    assert sampler.counts[0] == 1.0


def test_ucb_vs_random_convergence_and_simulate_helper() -> None:
    res = run_demo(rounds=30, top_k=4, alpha=1.0, seed=42)
    longmab_stats = res["strategies"][0]
    random_stats = res["strategies"][2]

    assert longmab_stats["both_evidence_recall"] > random_stats["both_evidence_recall"]
    assert longmab_stats["mean_rollout_reward"] > random_stats["mean_rollout_reward"]
    assert longmab_stats["evidence_pull_share"] > random_stats["evidence_pull_share"]
    assert longmab_stats["dpo_pair"] is not None
    assert longmab_stats["dpo_pair"]["margin"] > 0.0

    # Also verify RandomChunkSampler & simulate_bandit_rollout directly
    rs = RandomChunkSampler(n_arms=6, seed=7)
    hist = simulate_bandit_rollout(
        rs,
        reward_fn=lambda idxs, _r: 1.0 if 2 in idxs else 0.0,
        rounds=5,
        top_k=2,
    )
    assert len(hist) == 5
    assert all(len(step["selected_indices"]) == 2 for step in hist)


# ---------------------------------------------------------------------------
# 2. QA metrics & probe answer filtering
# ---------------------------------------------------------------------------


def test_qa_metrics_and_empty_guards() -> None:
    assert normalize_answer("The Cabo-Delgado, Province!") == "cabodelgado province"

    # All three prefixes
    assert extract_answer("Reasoning...\nAnswer: Paris") == ("paris", True)
    assert extract_answer("Step 1. The answer is: 42") == ("42", True)
    assert extract_answer("Final answer is: Niassa Province") == (
        "niassa province",
        True,
    )
    # Trailing empty prefix must not crash or return flag=True with empty string
    ans, flag = extract_answer("Reasoning: done. Answer:")
    assert flag is False
    # Missing prefix
    assert extract_answer("Just plain text without prefix")[1] is False
    # Trailing empty earlier prefix falls through to valid later prefix
    ans2, flag2 = extract_answer("Final answer is: Paris\nAnswer:   ")
    assert flag2 is True and "paris" in ans2

    # SubEM empty truth & empty prediction guards
    assert substring_exact_match_score("Cabo Delgado Province", "Cabo Delgado") == 1.0
    assert substring_exact_match_score("anything", "") == 0.0
    assert substring_exact_match_score("anything", "...") == 0.0
    assert substring_exact_match_score("", "Cabo Delgado") == 0.0
    assert substring_exact_match_score("the a.", "Cabo Delgado") == 0.0

    # EM & F1
    assert drqa_exact_match_score("The Cabo Delgado!", "cabo delgado") == 1.0
    assert drqa_exact_match_score("", "") == 0.0
    assert qa_f1_score("Cabo Delgado", "Cabo Delgado Province") == pytest.approx(
        2 * (2 / 2) * (2 / 3) / (1.0 + 2 / 3)
    )
    assert F1_scorer("Cabo Delgado", ["Malawi", "Cabo Delgado"]) == 1.0

    # Full-response SubEM vs answer-only SubEM
    text_no_prefix = "The bordering province is Cabo Delgado Province."
    assert evaluate_output(text_no_prefix, "Cabo Delgado Province", full_response_subem=True) == 0.5
    assert evaluate_output(text_no_prefix, "Cabo Delgado Province", full_response_subem=False) == 0.0

    # Probe filter rejects empty normalized prediction
    assert is_valid_probe_answer("Step 1. The answer is Cabo Delgado.", "Cabo Delgado") is True
    assert is_valid_probe_answer("Step 1. The answer is ...", "Cabo Delgado") is False
    assert is_valid_probe_answer("Step 1. The answer is the a.", "Cabo Delgado") is False
    assert is_valid_probe_answer("No marker here.", "Cabo Delgado") is False


# ---------------------------------------------------------------------------
# 3. Chunking & safe middle truncation
# ---------------------------------------------------------------------------


def test_chunk_docs_preserves_trailing_unpunctuated_text() -> None:
    text = "First sentence. Second sentence. Third trailing clause without period"
    chunks = chunk_docs(text, token_len_fn=lambda s: len(s.split()), chunk_size=50)
    joined = "".join(chunks)
    assert "Third trailing clause without period" in joined

    # Also test multi-chunk splitting with overlap
    long_text = " ".join(f"Sentence number {i} has several words." for i in range(12))
    multi = chunk_docs(
        long_text, token_len_fn=lambda s: len(s.split()), chunk_size=15, overlap=2
    )
    assert len(multi) >= 2
    assert "Sentence number 11 has several words." in multi[-1]


def test_middle_truncate_guards_small_budgets() -> None:
    tokens = list(range(20))
    assert middle_truncate(tokens, -5) == []
    assert middle_truncate(tokens, 0) == []
    # Must NOT return all 20 tokens via [-0:]!
    assert middle_truncate(tokens, 1) == [0]
    assert middle_truncate(tokens, 2) == [0, 19]
    assert middle_truncate(tokens, 5) == [0, 1, 17, 18, 19]
    assert middle_truncate(tokens, 6) == [0, 1, 2, 17, 18, 19]
    assert middle_truncate(tokens, 25) == tokens


# ---------------------------------------------------------------------------
# 4. Version-safe vLLM SamplingParams helper
# ---------------------------------------------------------------------------


def test_build_sampling_params_v0_and_v1() -> None:
    class MockSamplingParamsV0:
        def __init__(self, n=1, best_of=1, use_beam_search=False, max_tokens=16):
            self.n = n
            self.best_of = best_of
            self.use_beam_search = use_beam_search
            self.max_tokens = max_tokens

    class MockSamplingParamsV1:
        def __init__(self, n=1, temperature=1.0, max_tokens=16):
            self.n = n
            self.temperature = temperature
            self.max_tokens = max_tokens

    kwargs = {
        "n": 1,
        "best_of": 1,
        "use_beam_search": False,
        "length_penalty": 1,
        "early_stopping": False,
        "temperature": 0.7,
        "max_tokens": 128,
    }
    p0 = build_sampling_params(MockSamplingParamsV0, **kwargs)
    assert p0.best_of == 1 and p0.max_tokens == 128

    p1 = build_sampling_params(MockSamplingParamsV1, **kwargs)
    assert p1.temperature == 0.7 and p1.max_tokens == 128


# ---------------------------------------------------------------------------
# 5. Repository hygiene, configs, scripts & CPU imports of src/*
# ---------------------------------------------------------------------------


def test_repo_configs_metadata_and_scripts() -> None:
    # data/data_info.json
    data_info = json.loads((REPO_ROOT / "data" / "data_info.json").read_text(encoding="utf-8"))
    assert "llama3_longmab_dpo_data" in data_info
    assert "qwen_longmab_dpo_data" in data_info
    for key in ("llama3_longmab_dpo_data", "qwen_longmab_dpo_data"):
        assert "train_data/" in data_info[key]["file_name"]
        assert data_info[key]["ranking"] is True

    # DeepSpeed ZeRO-2 config & training YAMLs
    ds_cfg = json.loads((REPO_ROOT / "scripts" / "ds_z2_config.json").read_text(encoding="utf-8"))
    assert ds_cfg["zero_optimization"]["stage"] == 2

    for yaml_name, expected_ds in [
        ("llama3_qlora_dpo.yaml", "llama3_longmab_dpo_data"),
        ("qwen2_qlora_dpo.yaml", "qwen_longmab_dpo_data"),
    ]:
        cfg = yaml.safe_load((REPO_ROOT / "scripts" / yaml_name).read_text(encoding="utf-8"))
        assert cfg["dataset"] == expected_ds
        assert cfg["deepspeed"] == "ds_z2_config.json"

    # requirements.txt has no bogus Python== line and includes numpy
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    req_lines = [ln.strip() for ln in req_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert not any(ln.lower().startswith("python==") for ln in req_lines)
    assert any(ln.lower().startswith("numpy") for ln in req_lines)

    # LICENSE & CITATION.cff
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    cff = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["license"] == "MIT"
    assert len(cff["authors"]) == 10
    assert any(
        a.get("family-names") == "Huang"
        and a.get("orcid") == "https://orcid.org/0009-0006-1236-5500"
        for a in cff["authors"]
    )
    assert cff["preferred-citation"]["doi"] == "10.18653/v1/2026.acl-long.161"

    # All 6 shell scripts pass bash -n
    sh_files = sorted((REPO_ROOT / "scripts").glob("*.sh"))
    assert len(sh_files) == 6
    for sh_path in sh_files:
        proc = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed for {sh_path}: {proc.stderr}"


def test_cpu_imports_of_src_without_vllm() -> None:
    gen_probe = _load_module_from_path(
        "longmab_src_gen_probe", REPO_ROOT / "src" / "syn_po_data" / "gen_probe.py"
    )
    rollout = _load_module_from_path(
        "longmab_src_rollout", REPO_ROOT / "src" / "syn_po_data" / "rollout.py"
    )
    construct = _load_module_from_path(
        "longmab_src_construct", REPO_ROOT / "src" / "syn_po_data" / "construct_po_data.py"
    )
    eval_mod = _load_module_from_path(
        "longmab_src_eval", REPO_ROOT / "src" / "evaluation" / "eval.py"
    )

    # Verify gen_probe.llmDataset works without global `args` and without `num_tokens` field!
    class DummyTokenizer:
        def encode(self, text: str, **_kw: Any) -> list[str]:
            return text.split()

        def decode(self, ids: list[str], **_kw: Any) -> str:
            return " ".join(ids)

        def apply_chat_template(self, messages: list[dict[str, str]], **_kw: Any) -> str:
            return messages[0]["content"]

    sample_4field = [
        {
            "id": "1",
            "input": "Where is Lago District?",
            "answer": "Niassa Province",
            "context": "Lago District is in Niassa Province. Trailing clause without period",
        }
    ]
    ds = gen_probe.llmDataset(sample_4field, DummyTokenizer(), chunk_size=128)
    item = ds[0]
    assert "Trailing clause without period" in "".join(item["chunks"])
    batch = ds.Collactor([item])
    assert batch["num_tokens"] == [len(sample_4field[0]["context"].split())]

    # Verify rollout & construct & eval functions
    assert rollout.UCBChunkSampler is UCBChunkSampler
    assert construct.evaluate_output("Answer: Paris", "Paris") == 1.0
    assert eval_mod.PROMPT_DICT == PROMPT_DICT
    eval_ds = eval_mod.llmDataset(
        [{"id": "1", "input": "Q?", "context": "A B C D E F", "answers": ["A"]}],
        DummyTokenizer(),
        max_input_length=1,
    )
    _ = eval_ds[0]


def test_eval_final_summary_and_dpo_scripts_cwd_independent(tmp_path: Path) -> None:
    eval_mod = _load_module_from_path(
        "longmab_src_eval_summary", REPO_ROOT / "src" / "evaluation" / "eval.py"
    )
    log_file = tmp_path / "logs_longbook_qa_eng.txt"
    with open(log_file, "w", encoding="utf-8") as f:
        eval_mod._write_running_summary(
            f,
            cnt=351,
            total_len=351 * 1000,
            max_len=1200,
            total_em=100.0,
            total_f1=128.0,
            total_subem=115.0,
            header="FINAL SUMMARY (longbook_qa_eng)",
        )
    content = log_file.read_text(encoding="utf-8")
    assert "FINAL SUMMARY (longbook_qa_eng)" in content
    assert "Samples Evaluated: 351" in content
    assert "Total QA SubEM:" in content

    # Verify DPO launch scripts run cleanly from BOTH repo root and scripts/ with custom command
    for script_name, expected_yaml in [
        ("llama3_dpo.sh", "llama3_qlora_dpo.yaml"),
        ("qwen2_dpo.sh", "qwen2_qlora_dpo.yaml"),
    ]:
        env = {"PATH": "/usr/bin:/bin", "LLAMAFACTORY_TRAIN_CMD": "echo DRYRUN"}
        proc_root = subprocess.run(
            ["bash", f"scripts/{script_name}"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"DRYRUN {REPO_ROOT / 'scripts' / expected_yaml}" in proc_root.stdout

        proc_scripts = subprocess.run(
            ["bash", script_name],
            cwd=str(REPO_ROOT / "scripts"),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"DRYRUN {REPO_ROOT / 'scripts' / expected_yaml}" in proc_scripts.stdout


def test_cli_demo_and_notebook_validity(tmp_path: Path) -> None:
    out_json = tmp_path / "demo_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "quickstart_mab_sampling.py"),
            "--mock",
            "--sweep-alpha",
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LongMab (UCB + Probe Init)" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["strategies"]) == 3
    assert len(data["alpha_sweep"]) == 5

    # Installed console entrypoint longmab-demo (works even when venv bin is not on PATH)
    cli_cmd = (
        shutil.which("longmab-demo", path=str(Path(sys.executable).parent))
        or shutil.which("longmab-demo")
        or "longmab-demo"
    )
    proc2 = subprocess.run(
        [cli_cmd, "--mock", "--rounds", "10"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Constructed DPO Pair" in proc2.stdout

    # Colab notebook valid nbformat 4 and valid Python AST in all code cells
    nb_path = REPO_ROOT / "notebooks" / "LongMab_PO_Quickstart.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        src = "".join(cell["source"])
        # Filter shell magic lines (e.g. %matplotlib inline or !pip) before AST check
        py_lines = [
            ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))
        ]
        ast.parse("\n".join(py_lines))

"""Compare Hybrid-128M Stage 3A Final against local HF arena models on 4 full public benchmarks
(ARC-Easy, ARC-Challenge, WinoGrande, BoolQ) + OOD-48 Bilingual BPB, and render a publication-grade chart.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("E:/cnn-llm")
ARENA = ROOT / "arena"
OURS_JSON = ROOT / "checkpoints_128m_stage3a_dpo/bench_public_full.json"
OUT_JSON = ROOT / "checkpoints_128m_stage3a_dpo/bench_arena_comparison.json"
OUT_PNG = ROOT / "figures/stage3a_benchmark_comparison.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def score_hf_batched(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 32,
) -> list[tuple[float, float]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    max_pos = getattr(model.config, "max_position_embeddings", 2048) or 2048
    max_ctx = min(2048, max_pos)

    encoded = []
    for p, c in pairs:
        p_ids = tokenizer.encode(p, add_special_tokens=True)
        c_ids = tokenizer.encode(c, add_special_tokens=False)
        if not c_ids:
            c_ids = [pad_id]
        if len(p_ids) + len(c_ids) > max_ctx:
            p_ids = p_ids[-(max_ctx - len(c_ids)) :]
        if not p_ids:
            p_ids = [pad_id]
        encoded.append((p_ids, c_ids))

    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
    results: list[tuple[float, float]] = [(0.0, 0.0)] * len(encoded)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [encoded[i][0] + encoded[i][1] for i in idxs]
        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        x = torch.full((B, max_len - 1), pad_id, dtype=torch.long)
        y = torch.full((B, max_len - 1), -100, dtype=torch.long)
        spans = []
        for row, (i, s) in enumerate(zip(idxs, seqs)):
            L = len(s)
            p_len = len(encoded[i][0])
            c_len = len(encoded[i][1])
            x[row, : L - 1] = torch.tensor(s[:-1], dtype=torch.long)
            y[row, : L - 1] = torch.tensor(s[1:], dtype=torch.long)
            spans.append((p_len - 1, p_len - 1 + c_len, c_len))

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
            logits = out.logits
        logp = F.log_softmax(logits.float(), dim=-1)
        for row, (i, (s0, s1, clen)) in enumerate(zip(idxs, spans)):
            tok_lp = logp[row, s0:s1].gather(1, y[row, s0:s1].unsqueeze(1)).squeeze(1)
            tot = float(tok_lp.sum().item())
            results[i] = (tot, tot / max(1, clen))
    return results


def eval_hf_model(name: str, model_dir: Path, datasets_cache: dict, device: torch.device) -> dict:
    t0 = time.perf_counter()
    print(f"\n[EVAL] Loading {name} from {model_dir}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    res = {}

    for bname, data in datasets_cache.items():
        bs = 16 if bname == "BoolQ" else 32
        scores = score_hf_batched(model, tok, data["pairs"], device, batch_size=bs)
        raw_ok, norm_ok = 0, 0
        for start, n_c, gold in data["meta"]:
            sl = scores[start : start + n_c]
            if max(range(n_c), key=lambda k: sl[k][0]) == gold:
                raw_ok += 1
            if max(range(n_c), key=lambda k: sl[k][1]) == gold:
                norm_ok += 1
        n = len(data["meta"])
        res[bname] = {"acc_raw": round(100.0 * raw_ok / n, 2), "acc_norm": round(100.0 * norm_ok / n, 2)}
        print(f"  {bname}: raw={res[bname]['acc_raw']}%, norm={res[bname]['acc_norm']}%", flush=True)

    del model
    torch.cuda.empty_cache()
    res["sec"] = round(time.perf_counter() - t0, 1)
    return res


def prepare_datasets() -> dict:
    cache = {}
    for subset in ("ARC-Easy", "ARC-Challenge"):
        ds = load_dataset("allenai/ai2_arc", subset, split="test")
        pairs, meta = [], []
        for row in ds:
            labels, texts, ans = row["choices"]["label"], row["choices"]["text"], row["answerKey"]
            if ans not in labels:
                continue
            prompt = f"Question: {row['question'].strip()}\nAnswer:"
            s = len(pairs)
            for t in texts:
                pairs.append((prompt, " " + t.strip()))
            meta.append((s, len(texts), labels.index(ans)))
        cache[subset] = {"pairs": pairs, "meta": meta}

    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    pairs, meta = [], []
    for row in ds:
        sent = row["sentence"]
        idx = sent.find("_")
        if idx == -1:
            continue
        s = len(pairs)
        pairs.append((sent[:idx] + row["option1"].strip(), sent[idx + 1 :]))
        pairs.append((sent[:idx] + row["option2"].strip(), sent[idx + 1 :]))
        meta.append((s, 2, 0 if row["answer"] == "1" else 1))
    cache["WinoGrande"] = {"pairs": pairs, "meta": meta}

    ds = load_dataset("google/boolq", split="validation")
    pairs, meta = [], []
    for row in ds:
        prompt = f"{row['passage'].strip()}\nQuestion: {row['question'].strip()}?\nAnswer:"
        s = len(pairs)
        pairs.append((prompt, " yes"))
        pairs.append((prompt, " no"))
        meta.append((s, 2, 0 if row["answer"] else 1))
    cache["BoolQ"] = {"pairs": pairs, "meta": meta}
    return cache


def plot_comparison(results: dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#0f172a")

    # Left panel: 4 Public Full Benchmarks (grouped bars, using acc_raw for ARC-Easy/WinoGrande and acc_norm for ARC-C/BoolQ)
    benchmarks = ["ARC-Easy\n(2,376)", "ARC-Challenge\n(1,172)", "WinoGrande\n(1,267)", "BoolQ\n(3,270)"]
    keys_metric = [
        ("ARC-Easy", "acc_raw"),
        ("ARC-Challenge", "acc_norm"),
        ("WinoGrande", "acc_raw"),
        ("BoolQ", "acc_norm"),
    ]
    model_order = [
        ("Ours: Hybrid-128M\n(128.7M, 2.9B tok)", "#38bdf8"),
        ("MiniMind2\n(104M, Bilingual)", "#94a3b8"),
        ("GPT-2\n(124M, EN)", "#a78bfa"),
        ("SmolLM2-135M\n(135M, EN 2T)", "#fbbf24"),
        ("LFM2-350M\n(355M, 2.75x)", "#f472b6"),
    ]

    x = np.arange(len(benchmarks))
    w = 0.155
    ax1.set_facecolor("#1e293b")
    for idx, (mname, color) in enumerate(model_order):
        vals = [results[mname][k][m] for k, m in keys_metric]
        offset = (idx - (len(model_order) - 1) / 2) * w
        bars = ax1.bar(
            x + offset, vals, width=w * 0.92, label=mname.replace("\n", " "),
            color=color, edgecolor="#0f172a", linewidth=0.8, zorder=3,
            alpha=1.0 if idx == 0 else 0.85,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.5, color="#f8fafc",
                fontweight="bold" if idx == 0 else "normal",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(benchmarks, color="#e2e8f0", fontsize=10, fontweight="bold")
    ax1.set_ylabel("0-Shot Accuracy (%)", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 78)
    ax1.set_title("4 Public Full Benchmarks (8,085 Questions, 0-Shot)", color="#f8fafc", fontsize=13, fontweight="bold", pad=12)
    ax1.grid(axis="y", color="#334155", linestyle="--", alpha=0.6, zorder=0)
    ax1.tick_params(colors="#cbd5e1")
    for sp in ax1.spines.values():
        sp.set_color("#475569")
    ax1.legend(loc="upper left", fontsize=8.2, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", ncol=2)

    # Right panel: OOD-48 Bilingual Mean BPB (lower is better!)
    ood_models = [
        ("Qwen3.5-0.8B (752M)", 1.0598, "#64748b"),
        ("Qwen2.5-0.5B (494M)", 1.1899, "#64748b"),
        ("LFM2-350M (355M)", 1.2898, "#f472b6"),
        ("Ours: Hybrid-128M S2 (129M)", 1.4677, "#0ea5e9"),
        ("Ours: Hybrid-128M S3A (129M)", 1.4810, "#38bdf8"),
        ("LFM2.5-350M (355M, 28T)", 1.6009, "#94a3b8"),
        ("SmolLM2-360M (362M, 4T)", 1.7011, "#fbbf24"),
        ("Mamba-130M (129M)", 1.7530, "#a78bfa"),
        ("MiniMind2 (104M)", 1.8881, "#94a3b8"),
    ]
    y_pos = np.arange(len(ood_models))
    ax2.set_facecolor("#1e293b")
    bars2 = ax2.barh(
        y_pos, [v for _, v, _ in ood_models],
        color=[c for _, _, c in ood_models], edgecolor="#0f172a", height=0.65, zorder=3,
    )
    ax2.invert_yaxis()
    for b, (lbl, v, _) in zip(bars2, ood_models):
        is_ours = lbl.startswith("Ours:")
        ax2.text(
            v + 0.025, b.get_y() + b.get_height() / 2, f"{v:.4f}",
            va="center", ha="left", fontsize=8.8,
            color="#38bdf8" if is_ours else "#e2e8f0",
            fontweight="bold" if is_ours else "normal",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _, _ in ood_models], color="#e2e8f0", fontsize=9)
    for tick, (lbl, _, _) in zip(ax2.get_yticklabels(), ood_models):
        if lbl.startswith("Ours:"):
            tick.set_color("#38bdf8")
            tick.set_fontweight("bold")
    ax2.set_xlabel("OOD-48 Bilingual Mean BPB (Lower is Better ↓)", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax2.set_xlim(0.8, 2.15)
    ax2.set_title("OOD-48 Bilingual Ladder (Zh + En, 24 Domains)", color="#f8fafc", fontsize=13, fontweight="bold", pad=12)
    ax2.grid(axis="x", color="#334155", linestyle="--", alpha=0.6, zorder=0)
    ax2.tick_params(colors="#cbd5e1")
    for sp in ax2.spines.values():
        sp.set_color("#475569")

    fig.suptitle(
        "Hybrid-128M (Stage 3A Final) vs. Open-Source Small LLMs — Full Benchmark & Bilingual Efficiency",
        color="#f8fafc", fontsize=15, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=180, facecolor=fig.get_facecolor())
    print(f"[PLOT] Saved visualization to {OUT_PNG}", flush=True)


def main() -> None:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    ours = json.loads(OURS_JSON.read_text(encoding="utf-8"))

    results = {
        "Ours: Hybrid-128M\n(128.7M, 2.9B tok)": {
            "ARC-Easy": ours["ARC-Easy"],
            "ARC-Challenge": ours["ARC-Challenge"],
            "WinoGrande": ours["WinoGrande"],
            "BoolQ": ours["BoolQ"],
        }
    }

    ds_cache = prepare_datasets()
    competitors = [
        ("MiniMind2\n(104M, Bilingual)", ARENA / "minimind2"),
        ("GPT-2\n(124M, EN)", ARENA / "gpt2_124m"),
        ("SmolLM2-135M\n(135M, EN 2T)", ARENA / "smollm2_135m_instruct"),
        ("LFM2-350M\n(355M, 2.75x)", ARENA / "lfm2_350m"),
    ]
    for name, path in competitors:
        results[name] = eval_hf_model(name.replace("\n", " "), path, ds_cache, device)

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_comparison(results)


if __name__ == "__main__":
    main()

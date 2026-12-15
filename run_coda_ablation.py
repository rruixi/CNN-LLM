"""P1-2: Coda Internal Ablation (Full Coda vs Coda-INS-Only vs Coda-VOC-Only) on top of Assistant A2.
Answers the reviewer's exact question: how much does Coda's built-in global `voc` contribute to
style adaptation and anti-collapse retention?
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM
from train_stage3a_sft import collate_pad, load_encoded_jsonl, set_lr
from train_stage3b_cartridge import eval_nll, export_cartridge

ROOT = Path("E:/cnn-llm")
BASE_A2 = ROOT / "checkpoints_128m_stage3a_v2/assistant_a2.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
DATA_DIR = ROOT / "data_stage3"
OUT_DIR = ROOT / "checkpoints_128m_stage3b_ablation"


def run_ablation(mode: str, style_tr, style_va, retain_tr, base_ckpt: Path, tok: Tokenizer, device: torch.device) -> dict:
    """mode in ('full_coda', 'ins_only', 'voc_only')."""
    torch.manual_seed(42)
    rng = random.Random(42)
    pad_id = tok.token_to_id("<|endoftext|>")

    ckpt = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = True
    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)

    trainable_params = []
    for name, p in model.named_parameters():
        if mode == "full_coda":
            req = name.startswith("coda.")
        elif mode == "ins_only":
            req = name.startswith(("coda.0.", "coda.1.", "coda.2."))
        elif mode == "voc_only":
            req = name.startswith("coda.3.")
        else:
            raise ValueError(mode)
        p.requires_grad_(req)
        if req:
            trainable_params.append(p)

    n_train = sum(p.numel() for p in trainable_params)
    opt = torch.optim.AdamW([{"params": trainable_params, "lr": 2.0e-5, "base_lr": 2.0e-5, "weight_decay": 0.01}], betas=(0.9, 0.95), fused=True)

    init_val = eval_nll(model, style_va, pad_id, device)
    steps = 120
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        set_lr(opt, step, steps, warmup_steps=10, min_ratio=0.10)
        opt.zero_grad(set_to_none=True)
        sx, sy, _, _ = collate_pad(rng.sample(style_tr, 6), pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sl, _ = model(sx, targets=None, n_loops=3)
            (0.60 * F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100)).backward()
        rx, ry, _, _ = collate_pad(rng.sample(retain_tr, 4), pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl, _ = model(rx, targets=None, n_loops=3)
            (0.40 * F.cross_entropy(rl.view(-1, rl.size(-1)), ry.view(-1), ignore_index=-100)).backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 0.8)
        opt.step()

    final_val = eval_nll(model, style_va, pad_id, device)
    if mode == "full_coda":
        export_cartridge(model, base_ckpt, OUT_DIR / "cartridge_mygo_a2_full.pt", step=steps)

    # Evaluate on 20-group disjoint P1 conditional test (100 items)
    cond_te = [json.loads(l) for l in open(DATA_DIR / "test_p1_conditional_100.jsonl", "r", encoding="utf-8")]
    bos_id, eos_id = tok.token_to_id("<|bos|>"), tok.token_to_id("<|endoftext|>")
    model.eval()
    j_tot = j_parse = j_exact = p_tot = p_exact = 0
    with torch.no_grad():
        for r in cond_te:
            ids = [bos_id] + tok.encode(f"User: {r['messages'][0]['content']}\nAssistant: ").ids
            x = torch.tensor([ids], dtype=torch.long, device=device)
            gen = []
            for _ in range(96):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, targets=None, n_loops=3)
                nxt = int(logits[0, -1].argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                gen.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            pred = tok.decode(gen).strip()
            gold = r["messages"][1]["content"]
            if r["meta"]["expected_json"]:
                j_tot += 1
                try:
                    po, go = json.loads(pred), json.loads(gold)
                    j_parse += 1
                    if po == go:
                        j_exact += 1
                except Exception:
                    pass
            else:
                p_tot += 1
                nj = not (pred.lstrip().startswith("{") or pred.lstrip().startswith("["))
                if nj and all(v in pred for v in r["meta"]["key_vals"]):
                    p_exact += 1

    res = {
        "mode": mode,
        "trainable_M": round(n_train / 1e6, 2),
        "style_val_init": round(init_val, 4),
        "style_val_final": round(final_val, 4),
        "style_nll_drop": round(init_val - final_val, 4),
        "json_parse_rate": round(100.0 * j_parse / j_tot, 2),
        "json_exact_rate": round(100.0 * j_exact / j_tot, 2),
        "plain_text_exact_rate": round(100.0 * p_exact / p_tot, 2),
        "sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[ABLATION {mode:9s}]", res, flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizer.from_file(str(TOK_PATH))
    bos_id, eos_id = tok.token_to_id("<|bos|>"), tok.token_to_id("<|endoftext|>")

    style_tr = load_encoded_jsonl(DATA_DIR / "track_b_style_train.jsonl", tok, bos_id, eos_id)
    style_va = load_encoded_jsonl(DATA_DIR / "track_b_style_val.jsonl", tok, bos_id, eos_id)
    retain_tr = load_encoded_jsonl(DATA_DIR / "track_b_retain_train.jsonl", tok, bos_id, eos_id)

    results = {}
    for mode in ("full_coda", "ins_only", "voc_only"):
        results[mode] = run_ablation(mode, style_tr, style_va, retain_tr, BASE_A2, tok, device)

    out_json = OUT_DIR / "coda_ablation_report.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()

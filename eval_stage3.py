"""Stage 3 Dual-Track Evaluation Suite (Retention Gate + Anti-Collapse SSA + Hot-Swap Verification)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

ROOT = Path("E:/cnn-llm")
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
OOD48_PATH = ROOT / "eval_ood_bilingual.jsonl"
ANTICOL_PATH = ROOT / "data_stage3/test_anticollapse_200.jsonl"


@torch.no_grad()
def greedy_generate(
    model: Hybrid128MLoopedLLM,
    tok: Tokenizer,
    prompt_user: str,
    device: torch.device,
    max_new_tokens: int = 128,
) -> tuple[str, list[int]]:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    ids = [bos_id] + tok.encode(f"User: {prompt_user}\nAssistant: ").ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen_ids: list[int] = []
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
        nxt = int(logits[0, -1].argmax(dim=-1).item())
        if nxt == eos_id:
            break
        gen_ids.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return tok.decode(gen_ids).strip(), gen_ids


@torch.no_grad()
def eval_ood48(model: Hybrid128MLoopedLLM, tok: Tokenizer, device: torch.device) -> dict[str, float]:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    zh_nll, zh_chars, zh_bytes = 0.0, 0, 0
    en_nll, en_chars, en_bytes = 0.0, 0, 0
    with open(OOD48_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            lang = obj["lang"]
            ids = [bos_id] + tok.encode(text).ids + [eos_id]
            arr = torch.tensor(ids, dtype=torch.long, device=device)
            x, y = arr[:-1].unsqueeze(0), arr[1:].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, targets=None, n_loops=3)
                nll = float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item())
            bits = nll / 0.6931471805599453
            if lang == "zh":
                zh_nll += bits
                zh_chars += len(text)
                zh_bytes += len(text.encode("utf-8"))
            else:
                en_nll += bits
                en_chars += len(text)
                en_bytes += len(text.encode("utf-8"))
    zh_bpc = zh_nll / max(1, zh_chars)
    zh_bpb = zh_nll / max(1, zh_bytes)
    en_bpb = en_nll / max(1, en_bytes)
    return {
        "zh_bpc": round(zh_bpc, 4),
        "zh_bpb": round(zh_bpb, 4),
        "en_bpb": round(en_bpb, 4),
        "mean_bpb": round(0.5 * (zh_bpb + en_bpb), 4),
    }


def check_anticollapse_item(pred: str, gold: str, expected_json: bool) -> tuple[bool, bool]:
    """Return (parse_ok, exact_match_ok)."""
    if expected_json:
        try:
            p_obj = json.loads(pred)
            g_obj = json.loads(gold)
            return True, (p_obj == g_obj)
        except Exception:
            return False, False
    else:
        # Must NOT be JSON and must contain key numbers from gold
        not_json = not (pred.lstrip().startswith("{") or pred.lstrip().startswith("["))
        import re
        g_nums = re.findall(r"\d+", gold)
        p_nums = re.findall(r"\d+", pred)
        ok = not_json and all(n in p_nums for n in g_nums)
        return not_json, ok


@torch.no_grad()
def eval_anticollapse(model: Hybrid128MLoopedLLM, tok: Tokenizer, device: torch.device, max_groups: int = 20) -> dict:
    rows = [json.loads(l) for l in open(ANTICOL_PATH, "r", encoding="utf-8")]
    rows = rows[: max_groups * 4]
    json_parse, json_exact, json_tot = 0, 0, 0
    plain_ok, plain_tot = 0, 0
    per_item_ok: list[bool] = []
    group_ok = 0

    for g in range(max_groups):
        g_all = True
        for f_idx in range(4):
            r = rows[g * 4 + f_idx]
            u = r["messages"][0]["content"]
            gold = r["messages"][1]["content"]
            exp_json = r["meta"]["expected_json"]
            pred, _ = greedy_generate(model, tok, u, device, max_new_tokens=96)
            p_ok, e_ok = check_anticollapse_item(pred, gold, exp_json)
            per_item_ok.append(e_ok)
            if exp_json:
                json_tot += 1
                json_parse += int(p_ok)
                json_exact += int(e_ok)
            else:
                plain_tot += 1
                plain_ok += int(e_ok)
            if not e_ok:
                g_all = False
        if g_all:
            group_ok += 1

    return {
        "groups_tested": max_groups,
        "json_parse_rate": round(100.0 * json_parse / max(1, json_tot), 2),
        "json_exact_rate": round(100.0 * json_exact / max(1, json_tot), 2),
        "plain_text_rate": round(100.0 * plain_ok / max(1, plain_tot), 2),
        "ssa_4way_rate": round(100.0 * group_ok / max(1, max_groups), 2),
        "per_item_ok": per_item_ok,
    }


def load_model(ckpt_path: Path, device: torch.device) -> Hybrid128MLoopedLLM:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = False
    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)
    model.eval()
    return model


def apply_cartridge(model: Hybrid128MLoopedLLM, base_coda: dict, target_coda: dict, alpha: float = 1.0) -> None:
    sd = model.state_dict()
    for k in base_coda:
        w_a = base_coda[k].float()
        w_b = target_coda[k].float()
        sd[k].copy_((w_a + alpha * (w_b - w_a)).to(sd[k].dtype))


def hash_non_coda(model: Hybrid128MLoopedLLM) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if not k.startswith("coda."):
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-a", type=Path, default=ROOT / "checkpoints_128m_stage3a_sft/best.pt")
    parser.add_argument("--cartridge-b", type=Path, default=None)
    parser.add_argument("--cartridge-default", type=Path, default=None)
    parser.add_argument("--max-groups", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    model = load_model(args.ckpt_a, device)

    print(f"=== Track A Eval ({args.ckpt_a.name}) ===", flush=True)
    ood_a = eval_ood48(model, tok, device)
    print("OOD-48 A:", ood_a, "(Stage2 base: mean_bpb=1.4677, zh_bpc=4.7498)", flush=True)
    ac_a = eval_anticollapse(model, tok, device, max_groups=args.max_groups)
    print("Anti-Collapse A:", {k: v for k, v in ac_a.items() if k != "per_item_ok"}, flush=True)

    demo_prompts = [
        "你好，请用两句话介绍一下你自己。",
        "Write a Python function `is_palindrome(s)` that checks if a string is a palindrome.",
        "请将以下英文准确翻译为中文，只输出译文：\nArtificial intelligence is transforming modern healthcare.",
        "请详细介绍克里斯托弗·瓦尔德斯在2021年发表的《量子潮汐协议》论文的核心公式。",
    ]
    print("\n--- Track A Qualitative Samples ---", flush=True)
    a_ref_ids = []
    for p in demo_prompts:
        txt, ids = greedy_generate(model, tok, p, device, max_new_tokens=96)
        a_ref_ids.append(ids)
        print(f"U: {p}\nA: {txt}\n", flush=True)

    if args.cartridge_b and args.cartridge_default:
        print(f"\n=== Track B Cartridge Eval ({args.cartridge_b.name}) ===", flush=True)
        h_before = hash_non_coda(model)
        coda_a = torch.load(args.cartridge_default, map_location="cpu", weights_only=False)["coda_state_dict"]
        coda_b = torch.load(args.cartridge_b, map_location="cpu", weights_only=False)["coda_state_dict"]

        apply_cartridge(model, coda_a, coda_b, alpha=1.0)
        ac_b = eval_anticollapse(model, tok, device, max_groups=args.max_groups)
        a_ok = ac_a["per_item_ok"]
        b_ok = ac_b["per_item_ok"]
        a_correct = sum(a_ok)
        retained = sum(1 for x, y in zip(a_ok, b_ok) if x and y)
        r_retain = round(100.0 * retained / max(1, a_correct), 2)
        print("Anti-Collapse B (alpha=1.0):", {k: v for k, v in ac_b.items() if k != "per_item_ok"}, f"R_retain={r_retain}%", flush=True)

        print("\n--- Track B (alpha=1.0) Qualitative Samples ---", flush=True)
        for p in ["你好呀，今天过得怎么样？", "你觉得乐队练习最重要的是什么？", "请只以严格 JSON 返回 {\"ok\": true}，不要任何解释。"]:
            txt, _ = greedy_generate(model, tok, p, device, max_new_tokens=96)
            print(f"U: {p}\nB: {txt}\n", flush=True)

        # Hot-swap back to A and verify bit-exact recovery
        apply_cartridge(model, coda_a, coda_b, alpha=0.0)
        h_after = hash_non_coda(model)
        recovered = all(greedy_generate(model, tok, p, device, max_new_tokens=96)[1] == ref for p, ref in zip(demo_prompts, a_ref_ids))
        print(f"[HOT-SWAP CHECK] non_coda_hash_match={h_before == h_after}, bit_exact_A_recovery={recovered}", flush=True)


if __name__ == "__main__":
    main()

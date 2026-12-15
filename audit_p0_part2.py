"""P0 Audit Part 2:
1. MBPP-Sanitized Official 257-item test split Pass@1 (isolated exec with timeout)
2. 4-Way Counterfactual Structural Decomposition:
   Parse / Schema Match / Canonical Exact / Format Switch (No-JSON -> Plain Text)
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
import re
import time

from datasets import load_dataset
from tokenizers import Tokenizer
import torch

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

ROOT = Path("E:/cnn-llm")
CKPT_PATH = ROOT / "checkpoints_128m_stage3a_dpo/dpo_final.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
ANTICOL_PATH = ROOT / "data_stage3/test_anticollapse_200.jsonl"
OUT_JSON = ROOT / "checkpoints_128m_stage3a_dpo/audit_p0_part2.json"


@torch.no_grad()
def load_model(device: torch.device) -> tuple[Hybrid128MLoopedLLM, Tokenizer]:
    tok = Tokenizer.from_file(str(TOK_PATH))
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = False
    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)
    model.eval()
    return model, tok


@torch.no_grad()
def greedy_gen(model, tok, user_prompt: str, device: torch.device, max_new_tokens: int = 128) -> str:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    ids = [bos_id] + tok.encode(f"User: {user_prompt}\nAssistant: ").ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen: list[int] = []
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
        nxt = int(logits[0, -1].argmax(dim=-1).item())
        if nxt == eos_id:
            break
        gen.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return tok.decode(gen).strip()


def _exec_worker(code: str, tests: list[str], q: mp.Queue) -> None:
    ns: dict = {}
    try:
        exec(code, ns)
        for t in tests:
            exec(t, ns)
        q.put(True)
    except Exception:
        q.put(False)


def run_python_safe(code: str, tests: list[str], timeout: float = 2.0) -> bool:
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_worker, args=(code, tests, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return False
    return bool(q.get()) if not q.empty() else False


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def eval_mbpp_sanitized(model, tok, device) -> dict:
    t0 = time.perf_counter()
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    passed = 0
    syntax_ok = 0
    n = len(ds)
    for idx, row in enumerate(ds):
        prompt = f"Write a Python function to solve the following task:\n{row['prompt']}\nProvide only the Python code."
        out = greedy_gen(model, tok, prompt, device, max_new_tokens=160)
        code = extract_code(out)
        try:
            compile(code, "<mbpp>", "exec")
            syntax_ok += 1
            if run_python_safe(code, row["test_list"], timeout=1.5):
                passed += 1
        except SyntaxError:
            pass
        if (idx + 1) % 64 == 0 or (idx + 1) == n:
            print(f"  [MBPP] {idx+1}/{n} | syntax_ok={syntax_ok} | pass@1={passed} ({100*passed/(idx+1):.1f}%)", flush=True)
    return {
        "n": n,
        "syntax_ok_rate": round(100.0 * syntax_ok / n, 2),
        "pass_at_1": round(100.0 * passed / n, 2),
        "passed": passed,
        "sec": round(time.perf_counter() - t0, 1),
    }


def eval_anticollapse_4dim(model, tok, device, max_groups: int = 25) -> dict:
    rows = [json.loads(l) for l in open(ANTICOL_PATH, "r", encoding="utf-8")][: max_groups * 4]
    j_tot = j_parse = j_schema = j_exact = 0
    p_tot = p_nojson = p_numok = 0
    for r in rows:
        u = r["messages"][0]["content"]
        gold = r["messages"][1]["content"]
        exp_json = r["meta"]["expected_json"]
        pred = greedy_gen(model, tok, u, device, max_new_tokens=96)
        if exp_json:
            j_tot += 1
            try:
                po = json.loads(pred)
                go = json.loads(gold)
                j_parse += 1
                if type(po) is type(go):
                    if isinstance(po, dict) and set(po.keys()) == set(go.keys()):
                        j_schema += 1
                    elif isinstance(po, list) and po and isinstance(po[0], dict) and set(po[0].keys()) == set(go[0].keys()):
                        j_schema += 1
                if po == go:
                    j_exact += 1
            except Exception:
                pass
        else:
            p_tot += 1
            not_json = not (pred.lstrip().startswith("{") or pred.lstrip().startswith("["))
            if not_json:
                p_nojson += 1
            g_nums = re.findall(r"\d+", gold)
            p_nums = re.findall(r"\d+", pred)
            if not_json and all(num in p_nums for num in g_nums):
                p_numok += 1

    return {
        "groups": max_groups,
        "json_parse_rate": round(100.0 * j_parse / max(1, j_tot), 2),
        "json_schema_rate": round(100.0 * j_schema / max(1, j_tot), 2),
        "json_exact_rate": round(100.0 * j_exact / max(1, j_tot), 2),
        "format_switch_no_json_rate": round(100.0 * p_nojson / max(1, p_tot), 2),
        "plain_text_exact_rate": round(100.0 * p_numok / max(1, p_tot), 2),
    }


def main() -> None:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tok = load_model(device)

    print("=== [1/2] Anti-Collapse 4-Dim Decomposition (25 groups = 100 items) ===", flush=True)
    r_ac = eval_anticollapse_4dim(model, tok, device, max_groups=25)
    print("  Result:", r_ac, flush=True)

    print("\n=== [2/2] MBPP-Sanitized Official 257-item Test Split ===", flush=True)
    r_mbpp = eval_mbpp_sanitized(model, tok, device)
    print("  Result:", r_mbpp, flush=True)

    summary = {"anticollapse_4dim": r_ac, "mbpp_sanitized_257": r_mbpp}
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

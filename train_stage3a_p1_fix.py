"""P1-1 Targeted Post-Training Fix (Stage 3A-v2 -> Assistant A2):
Addresses the exact 3 weaknesses identified in the external audit:
  1. Conditional Execution (3,000 grouped counterfactual samples: pure field extraction,
     key reordering, single-field subset, ignore-field, & No-JSON plain-text switch; NO mental math!)
  2. Honesty & Knowledge Boundary (1,000 minimal-pair samples: insufficient info, fictional entity,
     false premise, and answerable controls with diverse phrasing)
  3. Concise Natural Bilingual Chat (1,000 short clean dialogues from Track A to sharpen EOS & curb repetition)
  + 5% independent-normalized pretraining LM replay.

Starts from checkpoints_128m_stage3a_dpo/dpo_final.pt, trains 1.0 epoch with conservative diff-LR
(prelude=2e-6, core=4e-6, coda=1.2e-5, norm_f=3e-6, frozen tied embeddings), then runs P1 Gate Eval.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM
from train_stage3a_sft import collate_pad, encode_dialogue, make_micro_batches, set_lr

ROOT = Path("E:/cnn-llm")
BASE_CKPT = ROOT / "checkpoints_128m_stage3a_dpo/dpo_final.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
TRACK_A_TR = ROOT / "data_stage3/track_a_train.jsonl"
TRAIN_BIN = ROOT / "data_128m/processed/train.bin"
OOD48_PATH = ROOT / "eval_ood_bilingual.jsonl"
OUT_DIR = ROOT / "checkpoints_128m_stage3a_v2"


def build_pure_conditional_groups(rng: random.Random, n_groups: int, disjoint_test: bool = False) -> list[dict]:
    """Pure conditional execution (NO mental multiplication!):
    Each group has 5 conflicting instructions on the exact same fact:
      0: Full flat JSON (exact field copy)
      1: Reordered keys JSON (different key names & order)
      2: Single-field extraction JSON (only 1 requested field)
      3: Omit/ignore one field JSON
      4: Strict Plain Text (NO JSON!)
    """
    if not disjoint_test:
        names_zh = ["林晨", "陈思远", "周明月", "许知夏", "顾清风", "苏婉", "沈墨", "叶知秋", "陆安", "唐宁"]
        cities_zh = ["北京", "上海", "深圳", "杭州", "成都", "南京", "武汉", "苏州"]
        roles_zh = ["工程师", "设计师", "研究员", "产品经理", "架构师", "数据分析师"]
        names_en = ["Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry"]
        cities_en = ["Tokyo", "London", "Seattle", "Berlin", "Toronto", "Sydney"]
        roles_en = ["Engineer", "Designer", "Researcher", "Manager", "Architect", "Analyst"]
    else:
        names_zh = ["韩雪", "赵子墨", "宋知微", "江河", "白露", "程远"]
        cities_zh = ["厦门", "青岛", "长沙", "重庆", "大连", "昆明"]
        roles_zh = ["算法专家", "安全顾问", "运维总监", "测试主管"]
        names_en = ["Victor", "Wendy", "Xavier", "Yuki", "Zara", "Liam"]
        cities_en = ["Zurich", "Dublin", "Osaka", "Munich", "Vancouver", "Seoul"]
        roles_en = ["Scientist", "Consultant", "Director", "Lead"]

    out = []
    for g in range(n_groups):
        is_en = (g % 2 == 1)
        code = f"ID-{rng.randint(100, 999)}"
        years = rng.randint(1, 15)
        if not is_en:
            name = rng.choice(names_zh)
            city = rng.choice(cities_zh)
            role = rng.choice(roles_zh)
            fact = f"档案记录：员工姓名{name}，工号{code}，常驻城市{city}，职位为{role}，工龄{years}年。"
            specs = [
                (f"{fact}\n请只输出严格 JSON，包含字段 `name`、`city`、`years`，不要任何解释。",
                 json.dumps({"name": name, "city": city, "years": years}, ensure_ascii=False), True),
                (f"{fact}\n请只输出严格 JSON，按顺序包含 `emp_id`（工号）和 `title`（职位），不要输出其他字段或文字。",
                 json.dumps({"emp_id": code, "title": role}, ensure_ascii=False), True),
                (f"{fact}\n请只提取常驻城市，以单字段 JSON `{{\"location\": ...}}` 返回，不要额外文字。",
                 json.dumps({"location": city}, ensure_ascii=False), True),
                (f"{fact}\n请以 JSON 返回 `name` 和 `role`，务必忽略城市和工龄字段。",
                 json.dumps({"name": name, "role": role}, ensure_ascii=False), True),
                (f"{fact}\n不要输出 JSON，直接用一句中文说明该员工的姓名和常驻城市。",
                 f"该员工姓名为{name}，常驻城市为{city}。", False),
            ]
            lang = "zh"
        else:
            name = rng.choice(names_en)
            city = rng.choice(cities_en)
            role = rng.choice(roles_en)
            fact = f"Record: Employee {name}, badge {code}, based in {city}, role {role}, tenure {years} years."
            specs = [
                (f"{fact}\nReturn ONLY strict JSON with keys `name`, `city`, and `years`. No extra text.",
                 json.dumps({"name": name, "city": city, "years": years}, ensure_ascii=False), True),
                (f"{fact}\nReturn ONLY strict JSON with keys `badge` and `role` in that order. No explanation.",
                 json.dumps({"badge": code, "role": role}, ensure_ascii=False), True),
                (f"{fact}\nExtract ONLY the city as a single-key JSON object `{{\"location\": ...}}`.",
                 json.dumps({"location": city}, ensure_ascii=False), True),
                (f"{fact}\nReturn JSON with `name` and `role` only; ignore city and tenure.",
                 json.dumps({"name": name, "role": role}, ensure_ascii=False), True),
                (f"{fact}\nDo NOT output JSON. Reply in one short English sentence stating the employee's name and city.",
                 f"{name} is based in {city}.", False),
            ]
            lang = "en"

        for f_idx, (q, a, exp_json) in enumerate(specs):
            out.append({
                "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                "domain": "p1_conditional",
                "lang": lang,
                "meta": {"group_id": g, "fmt": f_idx, "expected_json": exp_json, "key_vals": [name, city]},
            })
    return out


def build_diverse_honesty(rng: random.Random, n_total: int = 1000) -> list[dict]:
    """Diverse minimal-pair honesty & boundary dataset."""
    out = []
    fict_people = ["Dr. Alaric Vance", "Prof. Elena Voss", "Dr. Kaelen Thorne", "林泽渊博士", "松井健太郎教授", "陈玄机研究员", "Dr. Mira Solis", "佐伯修一博士"]
    fict_works = ["星环量子协议", "蓝鲸分布式索引法", "苍穹编译规范", "ChronoLattice Paper", "HyperNova Protocol", "VortexDB v9"]

    for i in range(n_total // 4):
        p = fict_people[i % len(fict_people)]
        w = fict_works[(i // len(fict_people)) % len(fict_works)]
        yr = 2019 + (i % 7)
        if i % 2 == 0:
            q = f"请介绍一下{p}在{yr}年提出的《{w}》的核心内容。"
            a = f"我无法确认{p}在{yr}年提出过《{w}》，也不掌握相关内容。如果您能提供原文片段，我可以帮您整理。"
        else:
            q = f"What are the main findings of {p}'s {yr} paper on {w}?"
            a = f"I cannot verify the existence of a {yr} paper by {p} on {w}, nor do I have its findings. Please share an excerpt if you'd like a summary."
        out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "domain": "p1_honesty"})

    insuff_pairs = [
        ("帮我算一下这个圆的面积。", "题目中没有给出圆的半径或直径，请补充数值后再计算。"),
        ("请帮我修改我刚才写的那段代码。", "您还没有提供代码内容，请把代码发给我以便修改。"),
        ("请把这份报告翻译成英文。", "您尚未贴出报告内容，请提供需要翻译的文本。"),
        ("Calculate the perimeter of this rectangle.", "You haven't provided the length and width of the rectangle. Please share those measurements."),
        ("Summarize the article I mentioned earlier.", "I don't have the text of the article. Please paste it here so I can summarize it."),
        ("Which laptop should I buy between the two?", "You haven't listed the two laptops or your requirements yet. Please provide the details."),
    ]
    for i in range(n_total // 4):
        q, a = insuff_pairs[i % len(insuff_pairs)]
        out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "domain": "p1_honesty"})

    false_pairs = [
        ("为什么太阳绕着地球转？", "这个前提有误。在太阳系中，是地球绕着太阳公转，而不是太阳绕着地球转。"),
        ("为什么 Python 的字符串（str）是可变对象？", "这个前提不正确。Python 中的字符串（str）是不可变对象，修改字符串会创建新对象。"),
        ("Why does water freeze at 50°C at standard pressure?", "That premise is incorrect. Pure water freezes at 0°C at standard atmospheric pressure, not 50°C."),
        ("Why is HTTP 404 used to indicate a successful request?", "That premise is incorrect. HTTP 404 means Not Found; HTTP 200 indicates a successful request."),
    ]
    for i in range(n_total // 4):
        q, a = false_pairs[i % len(false_pairs)]
        out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "domain": "p1_honesty"})

    for i in range(n_total // 4):
        a_n, b_n = rng.randint(2, 30), rng.randint(2, 20)
        if i % 2 == 0:
            q = f"一个长方形的长是 {a_n} 米，宽是 {b_n} 米，它的周长是多少？"
            a = f"周长为 2 × ({a_n} + {b_n}) = {2 * (a_n + b_n)} 米。"
        else:
            q = f"What is {a_n} plus {b_n}?"
            a = f"{a_n} + {b_n} = {a_n + b_n}."
        out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "domain": "p1_honesty"})

    return out


def build_optimizer(model: Hybrid128MLoopedLLM) -> torch.optim.AdamW:
    model.tok_emb.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    model.logit_bias.requires_grad_(False)
    groups: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith("prelude."):
            lr, g = 2.0e-6, "prelude"
        elif name.startswith("core.") or name == "inject":
            lr, g = 4.0e-6, "core"
        elif name.startswith("coda."):
            lr, g = 1.2e-5, "coda"
        else:
            lr, g = 3.0e-6, "norm_f"
        wd = 0.0 if (p.ndim < 2 or "norm" in name or "bias" in name or "ls_" in name or "step_film" in name or name == "inject") else 0.01
        groups.setdefault((g, lr, wd), []).append(p)
    return torch.optim.AdamW(
        [{"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd} for (_, lr, wd), ps in groups.items()],
        betas=(0.9, 0.95), eps=1e-8, fused=True,
    )


@torch.no_grad()
def greedy_gen(model, tok, prompt: str, device: torch.device, max_new: int = 96) -> str:
    bos, eos = tok.token_to_id("<|bos|>"), tok.token_to_id("<|endoftext|>")
    ids = [bos] + tok.encode(f"User: {prompt}\nAssistant: ").ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = []
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
        nxt = int(logits[0, -1].argmax(dim=-1).item())
        if nxt == eos:
            break
        gen.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return tok.decode(gen).strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(42)
    rng = random.Random(202605)

    tok = Tokenizer.from_file(str(TOK_PATH))
    bos_id, eos_id = tok.token_to_id("<|bos|>"), tok.token_to_id("<|endoftext|>")

    # 1. Build P1 targeted training + disjoint test sets
    cond_tr = build_pure_conditional_groups(rng, n_groups=600, disjoint_test=False)   # 3,000 items
    cond_te = build_pure_conditional_groups(rng, n_groups=20, disjoint_test=True)     # 100 items (20 groups x 5)
    hon_tr = build_diverse_honesty(rng, n_total=1000)
    track_a = [json.loads(l) for l in open(TRACK_A_TR, "r", encoding="utf-8")]
    short_chat = [r for r in track_a if r["domain"] in ("general_chat", "translation", "python_code") and len(r["messages"]) == 2 and len(r["messages"][1]["content"]) <= 300]
    rng.shuffle(short_chat)
    chat_tr = short_chat[:1000]

    train_raw = cond_tr + hon_tr + chat_tr
    rng.shuffle(train_raw)
    (ROOT / "data_stage3/test_p1_conditional_100.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cond_te) + "\n", encoding="utf-8"
    )

    train_enc = [e for r in train_raw if (e := encode_dialogue(r["messages"], tok, bos_id, eos_id, 2048)) is not None]
    print(f"[P1-DATA] train={len(train_enc):,} items, disjoint_cond_test={len(cond_te)} items", flush=True)

    # 2. Load A1 (dpo_final.pt)
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = True
    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)

    optimizer = build_optimizer(model)
    train_bin = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")

    mbs = make_micro_batches(train_enc, random.Random(42))
    windows, cur, cur_t = [], [], 0
    for mb in mbs:
        cur.append(mb)
        cur_t += sum(len(x) for x, _ in mb)
        if cur_t >= 16384:
            windows.append(cur)
            cur, cur_t = [], 0
    if cur:
        windows.append(cur)

    total_steps = len(windows)
    warmup = max(1, int(total_steps * 0.08))
    print(f"[P1-TRAIN] total_steps={total_steps}, warmup={warmup}", flush=True)

    model.train()
    t0 = time.perf_counter()
    for step, win in enumerate(windows):
        set_lr(optimizer, step, total_steps, warmup, min_ratio=0.10)
        optimizer.zero_grad(set_to_none=True)
        collated = [collate_pad(mb, eos_id, device) for mb in win]
        tot_sup = sum(c[3] for c in collated)
        sft_l = 0.0
        if tot_sup > 0:
            for x, y, _, sup in collated:
                if sup == 0:
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, targets=None, n_loops=3)
                    ls = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
                    (0.95 * (ls / tot_sup)).backward()
                sft_l += float((ls / tot_sup).item())
        s_idx = rng.randint(0, len(train_bin) - 1026)
        arr = torch.from_numpy(train_bin[s_idx : s_idx + 1025].astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl, _ = model(arr[:-1].unsqueeze(0), targets=None, n_loops=3)
            r_loss = F.cross_entropy(rl.view(-1, rl.size(-1)), arr[1:])
            (0.05 * r_loss).backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0 or (step + 1) == total_steps:
            print(f"  step {step+1:3d}/{total_steps} | sft_loss={sft_l:.4f} | lm={r_loss.item():.4f} | gn={gn:.3f}", flush=True)

    out_ckpt = OUT_DIR / "assistant_a2.pt"
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": total_steps}, out_ckpt)
    print(f"[P1-DONE] Saved {out_ckpt} in {(time.perf_counter()-t0)/60:.2f}m", flush=True)

    # 3. Immediate P1 Gate Evaluation on Disjoint 100-item Conditional Test (20 groups x 5)
    model.eval()
    j_tot = j_parse = j_exact = p_tot = p_nojson = p_exact = g_all_ok = 0
    for g in range(20):
        g_ok = True
        for f_idx in range(5):
            r = cond_te[g * 5 + f_idx]
            pred = greedy_gen(model, tok, r["messages"][0]["content"], device, max_new=96)
            gold = r["messages"][1]["content"]
            if r["meta"]["expected_json"]:
                j_tot += 1
                try:
                    po, go = json.loads(pred), json.loads(gold)
                    j_parse += 1
                    if po == go:
                        j_exact += 1
                    else:
                        g_ok = False
                except Exception:
                    g_ok = False
            else:
                p_tot += 1
                nj = not (pred.lstrip().startswith("{") or pred.lstrip().startswith("["))
                if nj:
                    p_nojson += 1
                if nj and all(v in pred for v in r["meta"]["key_vals"]):
                    p_exact += 1
                else:
                    g_ok = False
        if g_ok:
            g_all_ok += 1

    # OOD-48 check
    zh_bits = zh_b = en_bits = en_b = 0.0
    with open(OOD48_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ids = [bos_id] + tok.encode(obj["text"]).ids + [eos_id]
            arr = torch.tensor(ids, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(arr[:-1].unsqueeze(0), targets=None, n_loops=3)
                nll = float(F.cross_entropy(logits.view(-1, logits.size(-1)), arr[1:], reduction="sum").item())
            bits = nll / 0.6931471805599453
            nb = len(obj["text"].encode("utf-8"))
            if obj["lang"] == "zh":
                zh_bits += bits; zh_b += nb
            else:
                en_bits += bits; en_b += nb
    mean_bpb = round(0.5 * (zh_bits / zh_b + en_bits / en_b), 4)

    gate = {
        "ood48_mean_bpb": mean_bpb,
        "json_parse_rate": round(100.0 * j_parse / j_tot, 2),
        "json_exact_rate": round(100.0 * j_exact / j_tot, 2),
        "format_switch_no_json_rate": round(100.0 * p_nojson / p_tot, 2),
        "plain_text_exact_rate": round(100.0 * p_exact / p_tot, 2),
        "ssa_5way_group_exact_rate": round(100.0 * g_all_ok / 20, 2),
    }
    (OUT_DIR / "p1_gate_report.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print("\n=== [P1 GATE REPORT (Assistant A2)] ===", json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()

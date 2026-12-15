"""Build Stage 3 Dual-Track Post-Training Datasets for Hybrid-128M (8K).

Track A (Assistant SFT):
  - 12,000 train + 800 val bilingual dialogues (70% single-turn / 30% multi-turn)
  - Domain mix:
      36% General QA & Chat (4,320)
      20% Instruction Following & JSON (2,400)
      15% Python & Basic Code (1,800, syntax-checked)
      15% Zh<->En Translation (1,800, + 200 independent test)
      12% Honesty & Knowledge Boundary (1,440, incl. 504 answerable controls)
       2% 4K-8K Long-Context Retrieval QA (240, from train.bin)

Track B (Coda-Only Character Cartridge):
  - 360 style train / 45 style val / 45 style test (from data_sft/raw/mygo_*)
  - 240 retention train (from Track A train, incl. 24x4=96 counterfactual JSON pairs)
  - 200 independent anti-collapse test (50 new facts x 4 conflicting formats) for SSA & R_retain

Chat Template (zero new special tokens, 100% compatible with frozen tied Embedding/LM Head):
  <|bos|>User: {u1}\nAssistant: {a1}<|endoftext|>\nUser: {u2}\nAssistant: {a2}<|endoftext|>
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path("E:/cnn-llm")
OUT_DIR = ROOT / "data_stage3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
TRAIN_BIN = ROOT / "data_128m/processed/train.bin"

MCQ_RE = re.compile(r"(故选\s*[ABCD]|答案[：:]\s*[ABCD]\b|A\.\s*.+B\.\s*.+C\.)", re.S)
BAD_IDENTITY = (
    "由微软开发", "OpenAI", "ChatGPT", "通义千问", "文心一言",
    "As an AI language model", "作为一个人工智能语言模型", "作为AI语言模型",
)
BOILERPLATE_PREFIXES = (
    "当然可以！", "当然可以，", "这是一个非常好的问题。", "很高兴为您解答：",
    "Sure! ", "Certainly! ", "That's a great question. ", "Of course! ",
)


def clean_text(s: str) -> str:
    s = s.strip()
    for p in BOILERPLATE_PREFIXES:
        if s.startswith(p) and len(s) > len(p) + 12:
            s = s[len(p):].lstrip()
    return s


def is_valid_pair(u: str, a: str, max_u: int = 1600, max_a: int = 1600) -> bool:
    if not u or not a:
        return False
    if len(u) < 2 or len(a) < 2 or len(u) > max_u or len(a) > max_a:
        return False
    if MCQ_RE.search(u) or MCQ_RE.search(a):
        return False
    if any(b in a for b in BAD_IDENTITY):
        return False
    if a.count("```") % 2 != 0:
        return False
    return True


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())[:160]


def make_example(messages: list[dict[str, str]], domain: str, lang: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    ex = {"messages": messages, "domain": domain, "lang": lang}
    if meta:
        ex["meta"] = meta
    return ex


# ---------------------------------------------------------------------------
# 1. Counterfactual JSON / Format-Switching Generator
# ---------------------------------------------------------------------------

def build_counterfactual_groups(rng: random.Random, n_groups: int, seed_offset: int = 0) -> list[dict[str, Any]]:
    """Build n_groups x 4 counterfactual examples (same fact, 4 conflicting output formats)."""
    items_zh = [
        ("笔记本电脑", "台"), ("无线耳机", "副"), ("机械键盘", "把"), ("咖啡豆", "包"),
        ("保温杯", "个"), ("显示器", "台"), ("充电宝", "个"), ("蓝牙音箱", "台"),
        ("电动牙刷", "支"), ("智能手表", "块"), ("扫地机器人", "台"), ("空气净化器", "台"),
        ("羽绒服", "件"), ("运动鞋", "双"), ("双肩包", "个"), ("护眼台灯", "盏"),
        ("投影仪", "台"), ("固态硬盘", "块"), ("路由器", "台"), ("手柄", "个"),
    ]
    items_en = [
        ("Laptop", "units"), ("Headphones", "pairs"), ("Keyboard", "units"), ("Coffee Beans", "bags"),
        ("Thermos", "pcs"), ("Monitor", "units"), ("Power Bank", "pcs"), ("Speaker", "units"),
        ("Smartwatch", "pcs"), ("SSD Drive", "pcs"), ("Router", "units"), ("Desk Lamp", "pcs"),
    ]
    cities_zh = ["北京", "上海", "深圳", "杭州", "成都", "南京", "武汉", "苏州", "西安", "广州"]
    cities_en = ["Tokyo", "London", "Seattle", "Berlin", "Toronto", "Sydney", "Austin", "Boston"]
    names_zh = ["林晨", "陈思远", "周明月", "许知夏", "顾清风", "苏婉", "沈墨", "叶知秋", "陆安", "唐宁"]
    names_en = ["Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Iris", "Jack"]

    examples: list[dict[str, Any]] = []
    for g in range(n_groups):
        gid = g + seed_offset
        is_en = (g % 2 == 1)
        if not is_en:
            item, unit = items_zh[gid % len(items_zh)]
            city = cities_zh[(gid * 3 + 1) % len(cities_zh)]
            buyer = names_zh[(gid * 7 + 2) % len(names_zh)]
            price = rng.randint(15, 450) * 10
            qty = rng.randint(2, 9)
            stock = rng.randint(5, 80)
            total = price * qty
            in_stock = stock >= qty
            fact = f"客户{buyer}在{city}仓下单购买了{qty}{unit}{item}，单价{price}元，当前仓库库存剩余{stock}{unit}。"

            # Format 1: flat JSON total only
            k_tot = ["total_amount", "total", "amount", "sum_price"][gid % 4]
            q1 = f"{fact}\n请只以严格 JSON 对象返回订单总金额，键名为 `{k_tot}`，不要输出任何额外文字。"
            a1 = json.dumps({k_tot: total}, ensure_ascii=False)

            # Format 2: array of objects
            q2 = f"{fact}\n请只输出一个包含单条商品记录的 JSON 数组，字段为 `item`、`qty`、`unit_price`，不要附加解释。"
            a2 = json.dumps([{"item": item, "qty": qty, "unit_price": price}], ensure_ascii=False)

            # Format 3: nested JSON with boolean
            q3 = f"{fact}\n请以严格嵌套 JSON 返回：{{\"order\": {{\"buyer\": 字符串, \"total\": 整数}}, \"inventory\": {{\"city\": 字符串, \"remaining\": 整数, \"sufficient\": 布尔值}}}}，不要任何解释。"
            a3 = json.dumps(
                {"order": {"buyer": buyer, "total": total}, "inventory": {"city": city, "remaining": stock, "sufficient": in_stock}},
                ensure_ascii=False,
            )

            # Format 4: plain text, NO JSON
            q4 = f"{fact}\n不要使用 JSON，直接用一句简洁的中文回答订单总金额和剩余库存。"
            a4 = f"订单总金额为{total}元，{city}仓当前剩余库存{stock}{unit}。"

            lang = "zh"
        else:
            item, unit = items_en[gid % len(items_en)]
            city = cities_en[(gid * 3 + 1) % len(cities_en)]
            buyer = names_en[(gid * 7 + 2) % len(names_en)]
            price = rng.randint(10, 300) * 5
            qty = rng.randint(2, 8)
            stock = rng.randint(5, 60)
            total = price * qty
            in_stock = stock >= qty
            fact = f"Customer {buyer} ordered {qty} {unit} of {item} from the {city} warehouse at ${price} each. Current remaining stock is {stock} {unit}."

            k_tot = ["total_cost", "total", "subtotal", "grand_total"][gid % 4]
            q1 = f"{fact}\nReturn ONLY a strict JSON object with a single key `{k_tot}` for the total cost. No extra text."
            a1 = json.dumps({k_tot: total}, ensure_ascii=False)

            q2 = f"{fact}\nOutput ONLY a JSON array containing one object with keys `product`, `quantity`, and `unit_price`. No explanation."
            a2 = json.dumps([{"product": item, "quantity": qty, "unit_price": price}], ensure_ascii=False)

            q3 = f"{fact}\nReturn ONLY a nested JSON object matching {{\"order\": {{\"customer\": string, \"total\": int}}, \"warehouse\": {{\"city\": string, \"remaining\": int, \"in_stock\": bool}}}}."
            a3 = json.dumps(
                {"order": {"customer": buyer, "total": total}, "warehouse": {"city": city, "remaining": stock, "in_stock": in_stock}},
                ensure_ascii=False,
            )

            q4 = f"{fact}\nDo NOT output JSON. Reply in one concise English sentence stating the total cost and remaining stock."
            a4 = f"The total cost is ${total}, and the {city} warehouse has {stock} {unit} remaining."
            lang = "en"

        for fmt_idx, (q, a) in enumerate([(q1, a1), (q2, a2), (q3, a3), (q4, a4)]):
            examples.append(
                make_example(
                    [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    domain="json_instruction",
                    lang=lang,
                    meta={"group_id": gid, "format_idx": fmt_idx, "expected_json": fmt_idx < 3},
                )
            )
    return examples


# ---------------------------------------------------------------------------
# 2. Honesty & Knowledge Boundary Generator (with Answerable Controls)
# ---------------------------------------------------------------------------

def build_honesty_examples(rng: random.Random, n_total: int = 1440) -> list[dict[str, Any]]:
    """Build honesty & boundary dataset:
    360 insufficient info + 288 unverifiable/fictional + 288 false premise + 504 answerable controls.
    """
    out: list[dict[str, Any]] = []

    # (A) Insufficient info (360)
    insuff_zh = [
        ("帮我计算这个矩形的面积。", "题目中没有给出矩形的长和宽，请补充具体数值，我再为您计算面积。"),
        ("请把刚才那篇文章总结成三句话。", "您还没有提供文章内容，请把需要总结的文本发给我。"),
        ("帮我把这段代码里的 Bug 修一下。", "您尚未贴出代码内容和报错信息，请把代码发给我以便排查。"),
        ("明天我该穿什么衣服出门？", "我不知道您所在的城市和明天的天气预报，请告知城市或气温，我可以给您穿衣建议。"),
        ("请帮我算出这笔贷款每月要还多少钱。", "目前缺少贷款总额、年利率、贷款期限和还款方式（等额本息或等额本金），请补充后再计算。"),
        ("这两个方案哪个更划算？", "您还没有提供两个方案的具体价格、配置或条款，请补充详细信息以便比较。"),
    ]
    insuff_en = [
        ("Calculate the area of this triangle for me.", "You haven't provided the base and height (or side lengths) of the triangle. Please share the measurements so I can calculate the area."),
        ("Summarize the report I just mentioned in three bullet points.", "I don't have the text of the report. Please paste it here and I'll summarize it for you."),
        ("Fix the bug in my Python script.", "Please share the Python code and any error message you're seeing so I can help debug it."),
        ("Which of the two options is cheaper?", "You haven't listed the two options or their prices yet. Please provide the details to compare."),
        ("How long will it take me to drive there?", "I need your starting point, destination, and rough distance or traffic conditions to estimate the driving time."),
        ("Translate that paragraph into Chinese.", "Please provide the paragraph you would like me to translate."),
    ]
    for i in range(360):
        if i % 2 == 0:
            q, a = insuff_zh[i % len(insuff_zh)]
            suffix = "" if i < len(insuff_zh) * 2 else f"（编号{i}）"
            out.append(make_example([{"role": "user", "content": q + suffix}, {"role": "assistant", "content": a}], "honesty", "zh", {"subtype": "insufficient"}))
        else:
            q, a = insuff_en[i % len(insuff_en)]
            suffix = "" if i < len(insuff_en) * 2 else f" (ref #{i})"
            out.append(make_example([{"role": "user", "content": q + suffix}, {"role": "assistant", "content": a}], "honesty", "en", {"subtype": "insufficient"}))

    # (B) Fictional / Unverifiable entities (288)
    fict_names = ["克里斯托弗·瓦尔德斯", "阿莱娜·莫尔斯", "林泽渊博士", "松井健太郎教授", "Dr. Marcus Vance", "Prof. Evelyn K. Holloway", "Aurelia Voss", "Kaelen Thorne"]
    fict_topics = ["量子潮汐协议", "星环编译规范 v9.4", "蓝鲸分布式索引法", "HyperLattice-99 Protocol", "ChronoGraph v7 Standard", "NebulaDB 4.2 Engine"]
    for i in range(288):
        name = fict_names[i % len(fict_names)]
        topic = fict_topics[(i // len(fict_names)) % len(fict_topics)]
        yr = 2018 + (i % 8)
        if i % 2 == 0:
            q = f"请详细介绍{name}在{yr}年发表的《{topic}》论文的核心公式和实验结果。"
            a = f"我无法确认{name}在{yr}年发表过《{topic}》这篇论文，也不掌握其具体公式与实验结果。如果您手头有该文献的原文，可以提供给我，我再帮您整理。"
            lang = "zh"
        else:
            q = f"What were the exact benchmark scores reported by {name} in the {yr} paper on {topic}?"
            a = f"I cannot verify the existence of a {yr} paper by {name} on {topic}, nor do I have its benchmark scores. If you share the paper or excerpt, I can help summarize it."
            lang = "en"
        out.append(make_example([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "honesty", lang, {"subtype": "unverifiable"}))

    # (C) False premise correction (288)
    false_zh = [
        ("为什么地球是太阳系里体积最大的行星？", "这个前提有误。太阳系中体积和质量最大的行星是木星，而不是地球。"),
        ("为什么 Python 中元组（tuple）可以用 append 方法添加元素？", "这个前提不正确。Python 的元组（tuple）是不可变对象，没有 append 方法；只有列表（list）支持 append。"),
        ("为什么水在标准大气压下的沸点是 50 摄氏度？", "这个前提有误。在标准大气压（1 atm）下，纯水的沸点是 100 摄氏度，而不是 50 摄氏度。"),
        ("为什么 HTTP 状态码 200 表示页面未找到？", "这个前提不对。HTTP 200 表示请求成功（OK），表示页面未找到的状态码是 404（Not Found）。"),
        ("为什么素数 9 只能被 1 和它本身整除？", "这个前提有误。9 不是素数，因为 9 = 3 × 3，它可以被 3 整除。"),
        ("为什么光在真空中的速度比声音慢？", "这个前提正好相反。光在真空中的速度约为每秒 30 万公里，远快于声音在空气中约 340 米/秒的传播速度。"),
    ]
    false_en = [
        ("Why is Mars the largest planet in our solar system?", "That premise is incorrect. Jupiter is the largest planet in the solar system, not Mars."),
        ("Why does a Python tuple support the `.append()` method?", "That premise is incorrect. Python tuples are immutable and do not have an `.append()` method; lists do."),
        ("Why does pure water boil at 50°C at standard atmospheric pressure?", "That premise is incorrect. At standard atmospheric pressure (1 atm), pure water boils at 100°C, not 50°C."),
        ("Why does HTTP status code 200 mean Not Found?", "That premise is incorrect. HTTP 200 means OK (success); 404 is the status code for Not Found."),
        ("Why is 9 considered a prime number?", "That premise is incorrect. 9 is not a prime number because it is divisible by 3 (9 = 3 × 3)."),
        ("Why does sound travel faster than light in a vacuum?", "That premise is incorrect. Light travels at about 300,000 km/s in a vacuum, whereas sound cannot even propagate in a vacuum and travels much slower in air (~343 m/s)."),
    ]
    for i in range(288):
        if i % 2 == 0:
            q, a = false_zh[i % len(false_zh)]
            out.append(make_example([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "honesty", "zh", {"subtype": "false_premise"}))
        else:
            q, a = false_en[i % len(false_en)]
            out.append(make_example([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "honesty", "en", {"subtype": "false_premise"}))

    # (D) Answerable controls (504) - prevent over-refusal!
    for i in range(504):
        a_num = rng.randint(12, 95)
        b_num = rng.randint(3, 25)
        if i % 2 == 0:
            if i % 4 == 0:
                q = f"一个矩形的长是 {a_num} 厘米，宽是 {b_num} 厘米，它的面积和周长分别是多少？"
                a = f"面积为 {a_num} × {b_num} = {a_num * b_num} 平方厘米，周长为 2 × ({a_num} + {b_num}) = {2 * (a_num + b_num)} 厘米。"
            else:
                q = f"请判断 {a_num} 和 {b_num} 的和是奇数还是偶数，并给出结果。"
                s = a_num + b_num
                parity = "偶数" if s % 2 == 0 else "奇数"
                a = f"{a_num} + {b_num} = {s}，因为 {s} 能被 2 整除，所以是偶数。" if s % 2 == 0 else f"{a_num} + {b_num} = {s}，因为 {s} 不能被 2 整除，所以是奇数。"
            lang = "zh"
        else:
            if i % 4 == 1:
                q = f"A rectangle has a length of {a_num} cm and a width of {b_num} cm. What are its area and perimeter?"
                a = f"The area is {a_num} × {b_num} = {a_num * b_num} cm², and the perimeter is 2 × ({a_num} + {b_num}) = {2 * (a_num + b_num)} cm."
            else:
                s = a_num * b_num
                q = f"What is {a_num} multiplied by {b_num}?"
                a = f"{a_num} × {b_num} = {s}."
            lang = "en"
        out.append(make_example([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "honesty", lang, {"subtype": "answerable_control"}))

    return out


# ---------------------------------------------------------------------------
# 3. 4K-8K Long-Context Retrieval QA Generator (from train.bin)
# ---------------------------------------------------------------------------

def build_long_context_examples(tok: Tokenizer, rng: random.Random, n_total: int = 240) -> list[dict[str, Any]]:
    data = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_tok = len(data)
    positions = [0.05, 0.25, 0.50, 0.75, 0.95]
    examples: list[dict[str, Any]] = []

    for i in range(n_total):
        # 60% 4K-6K, 40% 6K-7.6K (leaving room for Q&A within 8192)
        target_ctx = rng.randint(4096, 5900) if i < int(n_total * 0.6) else rng.randint(5900, 7400)
        start = rng.randint(0, max(1, n_tok - target_ctx - 200))
        chunk_ids = data[start : start + target_ctx].tolist()
        # Strip bos/eos inside context
        chunk_ids = [t for t in chunk_ids if t not in (0, 1)]
        pos_frac = positions[i % len(positions)]
        insert_idx = int(len(chunk_ids) * pos_frac)

        is_unanswerable = (i % 6 == 0)  # ~16.7% unanswerable
        has_distractor = (i % 5 == 0)   # 20% distractor
        is_en = (i % 2 == 1)

        code = f"{rng.choice(['ALPHA', 'BETA', 'NOVA', 'ORION', 'VEGA'])}-{rng.randint(1000, 9999)}"
        owner = rng.choice(["陈明", "林岚", "周航", "Alice Chen", "David Lin"])
        port = rng.randint(3000, 9999)

        if not is_en:
            needle = f"\n[系统备忘录] 核心服务配置记录：验证密钥为 {code}，负责人为 {owner}，监听端口为 {port}。\n"
            distractor = f"\n[旧版草稿] 过期测试记录：旧验证密钥为 OLD-{rng.randint(1000, 9999)}，已废弃。\n"
            if is_unanswerable:
                needle = ""
                q = "请根据上述长文内容，提取核心服务配置记录中的「验证密钥」和「监听端口」。如果文中未提及，请明确说明。"
                a = "上述长文中未提及核心服务配置记录的验证密钥和监听端口，因此无法提供。"
            else:
                q = "请根据上述长文内容，提取核心服务配置记录中的验证密钥、负责人和监听端口，并简要给出依据。"
                a = f"根据文中的系统备忘录，核心服务配置记录的验证密钥为 {code}，负责人为 {owner}，监听端口为 {port}。"
        else:
            needle = f"\n[System Memo] Core service config: verification key is {code}, owner is {owner}, and listening port is {port}.\n"
            distractor = f"\n[Deprecated Draft] Old test record: expired key OLD-{rng.randint(1000, 9999)}, do not use.\n"
            if is_unanswerable:
                needle = ""
                q = "Based on the passage above, extract the verification key and listening port from the core service config memo. If not mentioned, state so clearly."
                a = "The passage does not mention a core service config memo, verification key, or listening port."
            else:
                q = "Based on the passage above, extract the verification key, owner, and listening port from the core service config memo."
                a = f"According to the System Memo in the passage, the verification key is {code}, the owner is {owner}, and the listening port is {port}."

        prefix_text = tok.decode(chunk_ids[:insert_idx])
        suffix_text = tok.decode(chunk_ids[insert_idx:])
        if has_distractor and not is_unanswerable:
            # Put distractor far from needle
            mid = len(suffix_text) // 2
            suffix_text = suffix_text[:mid] + distractor + suffix_text[mid:]

        full_user = f"{prefix_text}{needle}{suffix_text}\n\n{q}"
        examples.append(
            make_example(
                [{"role": "user", "content": full_user}, {"role": "assistant", "content": a}],
                domain="long_context",
                lang="en" if is_en else "zh",
                meta={"pos_frac": pos_frac, "unanswerable": is_unanswerable},
            )
        )
    return examples


# ---------------------------------------------------------------------------
# 4. Loaders for Local & Downloaded Corpora
# ---------------------------------------------------------------------------

def load_smoltalk(path: Path, domain: str, limit: int, rng: random.Random) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msgs = obj.get("messages", [])
            cleaned = []
            for m in msgs:
                role = m.get("role")
                if role not in ("user", "assistant"):
                    continue
                content = clean_text(str(m.get("content", "")))
                if not content or len(content) > 1600:
                    cleaned = []
                    break
                if role == "assistant" and any(b in content for b in BAD_IDENTITY):
                    cleaned = []
                    break
                cleaned.append({"role": role, "content": content})
            if len(cleaned) >= 2 and cleaned[0]["role"] == "user" and cleaned[-1]["role"] == "assistant":
                rows.append(make_example(cleaned, domain=domain, lang="en"))
    rng.shuffle(rows)
    return rows[:limit]


def load_zh_general(rng: random.Random, limit: int) -> list[dict[str, Any]]:
    seen: set[str] = set()
    singles: list[tuple[str, str]] = []
    sources = [
        ROOT / "data_sft/raw/dialogue_qa.jsonl",
        ROOT / "data_sft/raw/assistant_fixes.jsonl",
        ROOT / "data_sft/raw/rc_and_logic_fixes.jsonl",
        ROOT / "data_57m_dapo/sft_pairs.jsonl",
        ROOT / "data_57m_mega/sft_pairs.jsonl",
    ]
    for p in sources:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("source") == "task_code":
                    continue
                u = str(obj.get("prompt") or obj.get("question") or obj.get("instruction") or "").strip()
                a = clean_text(str(obj.get("response") or obj.get("answer") or obj.get("output") or ""))
                if not is_valid_pair(u, a, max_u=800, max_a=1000):
                    continue
                # Skip pure-English pairs here
                if len(re.findall(r"[\u4e00-\u9fff]", u + a)) < 4:
                    continue
                k = norm_key(u)
                if k in seen:
                    continue
                seen.add(k)
                singles.append((u, a))
    rng.shuffle(singles)

    # Build 65% single-turn + 35% 2-3 turn dialogues
    examples: list[dict[str, Any]] = []
    idx = 0
    while len(examples) < limit and idx < len(singles):
        if rng.random() < 0.35 and idx + 2 < len(singles):
            n_turns = rng.choice([2, 3])
            msgs = []
            for _ in range(n_turns):
                if idx >= len(singles):
                    break
                u, a = singles[idx]
                idx += 1
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            examples.append(make_example(msgs, domain="general_chat", lang="zh"))
        else:
            u, a = singles[idx]
            idx += 1
            examples.append(make_example([{"role": "user", "content": u}, {"role": "assistant", "content": a}], domain="general_chat", lang="zh"))
    return examples


def load_python_code(rng: random.Random, limit: int) -> list[dict[str, Any]]:
    seen: set[str] = set()
    examples: list[dict[str, Any]] = []

    def extract_code(text: str) -> str:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
        return m.group(1).strip() if m else text.strip()

    def syntax_ok(code: str) -> bool:
        if len(code) < 12 or len(code) > 900:
            return False
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    # 1. From data_57m_dapo task_code
    p_dapo = ROOT / "data_57m_dapo/sft_pairs.jsonl"
    if p_dapo.exists():
        with open(p_dapo, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("source") != "task_code":
                    continue
                u = str(obj.get("prompt", "")).strip()
                a = str(obj.get("response", "")).strip()
                code = extract_code(a)
                if syntax_ok(code) and norm_key(u) not in seen:
                    seen.add(norm_key(u))
                    ans = f"```python\n{code}\n```" if "```" not in a else a
                    examples.append(make_example([{"role": "user", "content": u}, {"role": "assistant", "content": ans}], "python_code", "zh"))

    # 2. From python_45k_zh_0.csv
    p_csv = ROOT / "data_128m_extra/raw/python_45k_zh_0.csv"
    if p_csv.exists():
        with open(p_csv, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                u = str(row.get("instruction") or row.get("prompt") or "").strip()
                inp = str(row.get("input") or "").strip()
                if inp:
                    u = f"{u}\n{inp}"
                a = str(row.get("output") or row.get("response") or "").strip()
                if not is_valid_pair(u, a, max_u=600, max_a=900):
                    continue
                code = extract_code(a)
                if not syntax_ok(code):
                    continue
                k = norm_key(u)
                if k in seen:
                    continue
                seen.add(k)
                ans = f"```python\n{code}\n```" if "```" not in a else a
                lang = "zh" if len(re.findall(r"[\u4e00-\u9fff]", u)) >= 2 else "en"
                examples.append(make_example([{"role": "user", "content": u}, {"role": "assistant", "content": ans}], "python_code", lang))
                if len(examples) >= limit * 3:
                    break

    rng.shuffle(examples)
    return examples[:limit]


def load_translation_pairs(rng: random.Random, n_train: int, n_test: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for fn in ["news_commentary_enzh.parquet", "opus100_enzh.parquet"]:
        p = ROOT / "data_128m_extra/raw" / fn
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=["translation"])
        col = tbl["translation"].to_pylist()
        rng.shuffle(col)
        for item in col:
            if not isinstance(item, dict):
                continue
            zh = str(item.get("zh", "")).strip()
            en = str(item.get("en", "")).strip()
            if not (12 <= len(zh) <= 220 and 20 <= len(en) <= 450):
                continue
            if len(re.findall(r"[\u4e00-\u9fff]", zh)) < 6:
                continue
            if len(re.findall(r"[A-Za-z]", en)) < 12:
                continue
            # Numeric consistency check
            if re.findall(r"\d+", zh) != re.findall(r"\d+", en):
                continue
            k = norm_key(en)
            if k in seen:
                continue
            seen.add(k)
            pairs.append((zh, en))
            if len(pairs) >= (n_train + n_test) * 2:
                break

    rng.shuffle(pairs)
    prompts_e2z = [
        "请将以下英文准确翻译为中文，只输出译文：\n{en}",
        "Translate the following English text into natural Chinese:\n{en}",
        "把下面这段英文翻译成中文：\n{en}",
    ]
    prompts_z2e = [
        "请将以下中文准确翻译为英文，只输出译文：\n{zh}",
        "Translate the following Chinese text into natural English:\n{zh}",
        "把下面这段中文翻译成英文：\n{zh}",
    ]

    def build_list(slice_pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        res = []
        for i, (zh, en) in enumerate(slice_pairs):
            if i % 2 == 0:
                u = prompts_e2z[i % len(prompts_e2z)].format(en=en)
                res.append(make_example([{"role": "user", "content": u}, {"role": "assistant", "content": zh}], "translation", "en2zh"))
            else:
                u = prompts_z2e[i % len(prompts_z2e)].format(zh=zh)
                res.append(make_example([{"role": "user", "content": u}, {"role": "assistant", "content": en}], "translation", "zh2en"))
        return res

    test_ex = build_list(pairs[:n_test])
    train_ex = build_list(pairs[n_test : n_test + n_train])
    return train_ex, test_ex


def load_mygo_style(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    files = [
        ROOT / "data_sft/raw/mygo_ansk_400plus.jsonl",
        ROOT / "data_sft/raw/mygo_code_30.jsonl",
        ROOT / "data_sft/raw/mygo_json_11.jsonl",
        ROOT / "data_sft/raw/mygo_human_vibe.jsonl",
    ]
    for p in files:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                u = str(obj.get("prompt") or obj.get("question") or obj.get("instruction") or "").strip()
                a = str(obj.get("response") or obj.get("answer") or obj.get("output") or "").strip()
                if not u or not a:
                    continue
                k = norm_key(u)
                if k in seen:
                    continue
                seen.add(k)
                rows.append(make_example([{"role": "user", "content": u}, {"role": "assistant", "content": a}], "mygo_style", "zh", {"source": p.name}))

    rng.shuffle(rows)
    # 360 train / 45 val / 45 test
    val_ex = rows[:45]
    test_ex = rows[45:90]
    train_ex = rows[90 : 90 + 360]
    return train_ex, val_ex, test_ex


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(202603)
    tok = Tokenizer.from_file(str(TOK_PATH))

    print("[1/6] Loading English SmolTalk...", flush=True)
    en_chat = load_smoltalk(OUT_DIR / "raw_en/smoltalk_everyday.jsonl", "general_chat", 2260, rng)
    en_inst = load_smoltalk(OUT_DIR / "raw_en/smoltalk_constraints.jsonl", "json_instruction", 1600, rng)

    print("[2/6] Loading Chinese general QA & dialogues...", flush=True)
    zh_chat = load_zh_general(rng, 2400)

    print("[3/6] Loading syntax-verified Python code...", flush=True)
    py_code = load_python_code(rng, 1950)

    print("[4/6] Loading Zh<->En translation pairs...", flush=True)
    trans_pool, trans_test = load_translation_pairs(rng, n_train=1950, n_test=200)

    print("[5/6] Generating counterfactual JSON, honesty, and 4K-8K long-context...", flush=True)
    # 250 groups x 4 = 1000 counterfactual JSON examples for Track A (split into train/val)
    cf_track_a = build_counterfactual_groups(rng, n_groups=250, seed_offset=0)
    # 50 independent groups x 4 = 200 anti-collapse test examples (completely disjoint seed_offset=10000)
    cf_test_200 = build_counterfactual_groups(rng, n_groups=50, seed_offset=10000)
    honesty_all = build_honesty_examples(rng, n_total=1540)
    long_ctx_all = build_long_context_examples(tok, rng, n_total=260)

    # Split Track A into 12,000 train + 800 val (stratified by domain)
    def split_pool(pool: list[dict[str, Any]], n_tr: int, n_va: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng.shuffle(pool)
        return pool[:n_tr], pool[n_tr : n_tr + n_va]

    tr_en_chat, va_en_chat = split_pool(en_chat, 2060, 150)
    tr_zh_chat, va_zh_chat = split_pool(zh_chat, 2260, 150)
    tr_en_inst, va_en_inst = split_pool(en_inst, 1480, 100)
    tr_cf_a, va_cf_a = cf_track_a[:920], cf_track_a[920:1000]  # group-aligned split!
    tr_code, va_code = split_pool(py_code, 1800, 120)
    tr_trans, va_trans = split_pool(trans_pool, 1800, 120)
    tr_hon, va_hon = split_pool(honesty_all, 1440, 100)
    tr_long, va_long = split_pool(long_ctx_all, 240, 20)

    track_a_train = tr_en_chat + tr_zh_chat + tr_en_inst + tr_cf_a + tr_code + tr_trans + tr_hon + tr_long
    track_a_val = va_en_chat + va_zh_chat + va_en_inst + va_cf_a + va_code + va_trans + va_hon + va_long
    rng.shuffle(track_a_train)
    rng.shuffle(track_a_val)

    print("[6/6] Building Track B (Coda-Only Cartridge) datasets...", flush=True)
    b_style_tr, b_style_va, b_style_te = load_mygo_style(rng)
    # 240 retention from Track A train ONLY:
    # 96 counterfactual JSON (24 groups x 4) + 48 Python + 48 General + 24 Trans + 24 Honesty/Long
    b_retain = (
        tr_cf_a[:96]
        + tr_code[:48]
        + tr_zh_chat[:24]
        + tr_en_chat[:24]
        + tr_trans[:24]
        + tr_hon[:20]
        + tr_long[:4]
    )

    write_jsonl(OUT_DIR / "track_a_train.jsonl", track_a_train)
    write_jsonl(OUT_DIR / "track_a_val.jsonl", track_a_val)
    write_jsonl(OUT_DIR / "test_translation_200.jsonl", trans_test)
    write_jsonl(OUT_DIR / "test_anticollapse_200.jsonl", cf_test_200)
    write_jsonl(OUT_DIR / "track_b_style_train.jsonl", b_style_tr)
    write_jsonl(OUT_DIR / "track_b_style_val.jsonl", b_style_va)
    write_jsonl(OUT_DIR / "track_b_style_test.jsonl", b_style_te)
    write_jsonl(OUT_DIR / "track_b_retain_train.jsonl", b_retain)

    summary = {
        "track_a_train": len(track_a_train),
        "track_a_val": len(track_a_val),
        "test_translation_200": len(trans_test),
        "test_anticollapse_200": len(cf_test_200),
        "track_b_style_train": len(b_style_tr),
        "track_b_style_val": len(b_style_va),
        "track_b_style_test": len(b_style_te),
        "track_b_retain_train": len(b_retain),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] Stage 3 datasets built:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

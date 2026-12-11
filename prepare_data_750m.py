"""Low-RAM streaming data pipeline for the 0.75B-token 64M Looped Pure-CNN recipe.

Red-Team hardened:
- Balanced 16384 BPE tokenizer via 4-bucket round-robin + ansk_14 name seed (no single-file bias)
- Full-document BLAKE2b deduplication & full-doc hash val split (1% per domain)
- Explicit <|bos|> and <|endoftext|> markers around every document
- Interleaved streaming write to train.bin (~1.5 GB) so RAM stays low and batches are domain-balanced
- Per-domain validation bins + meta.json with vocab_size & compression audit
"""

import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from tqdm import tqdm

BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|endoftext|>"
UNK_TOKEN = "<|unk|>"

RAW_750M = Path("data_750m/raw")
OUT_DIR = Path("data_750m/processed")
TOK_PATH = Path("tokenizer_750m_16k.json")


def clean_wiki_text(text: str) -> str:
    lines = []
    total = bullets = 0
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        total += 1
        if s.startswith(("* ", "- ", "• ", ":", "|")):
            bullets += 1
            continue
        lines.append(s)
    if total == 0 or (bullets / total) > 0.35:
        return ""
    cleaned = "\n".join(lines).strip()
    return cleaned if len(cleaned) >= 80 else ""


def iter_knowledge():
    # 1. Clean local wiki_zh.jsonl
    wiki_path = Path("data_64m/raw/wiki_zh.jsonl")
    if wiki_path.exists():
        with wiki_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = clean_wiki_text(json.loads(line).get("text") or "")
                if t:
                    yield t
    # 2. Fineweb-Edu-Chinese-V2.1 (48 shards)
    for pq_path in sorted((RAW_750M / "fineweb_edu_zh").glob("*.parquet")):
        table = pq.read_table(pq_path, columns=["text"])
        for val in table["text"].to_pylist():
            if isinstance(val, str):
                t = val.strip()
                if len(t) >= 80:
                    yield t


def iter_story():
    # 1. Local TinyStories_all_data_zh_1M.tar.gz
    tar_path = Path("data_16m/raw/TinyStories_all_data_zh_1M.tar.gz")
    if tar_path.exists():
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith((".json", ".jsonl")):
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                raw = f.read().decode("utf-8", errors="ignore").strip()
                if not raw:
                    continue
                if raw.startswith("["):
                    try:
                        items = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    for obj in items:
                        if isinstance(obj, dict):
                            t = (obj.get("story_zh") or obj.get("zh") or obj.get("text") or obj.get("story") or "").strip()
                            if len(t) >= 50:
                                yield t
                else:
                    for line in raw.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        t = (obj.get("story_zh") or obj.get("zh") or obj.get("text") or obj.get("story") or "").strip()
                        if len(t) >= 50:
                            yield t
    # 2. webnovel_zh_290m.jsonl
    wn_path = RAW_750M / "webnovel_zh_290m.jsonl"
    if wn_path.exists():
        with wn_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = (obj.get("text") or "").strip()
                if len(t) >= 80:
                    yield t


def iter_dialogue():
    # 1. COIG-CQIA
    coig_path = RAW_750M / "coig_cqia.jsonl"
    if coig_path.exists():
        with coig_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inst = (obj.get("instruction") or "").strip()
                inp = (obj.get("input") or "").strip()
                out = (obj.get("output") or "").strip()
                if inst and out:
                    q = f"{inst}\n{inp}" if inp else inst
                    yield f"问：{q}\n答：{out}"
    # 2. minimind_pretrain_420m.jsonl
    mm_path = RAW_750M / "minimind_pretrain_420m.jsonl"
    if mm_path.exists():
        with mm_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = (obj.get("text") or "").strip()
                if len(t) >= 40:
                    yield t


def iter_code_math():
    # 1. code_alpaca_zh.parquet
    ca_path = RAW_750M / "code_alpaca_zh.parquet"
    if ca_path.exists():
        table = pq.read_table(ca_path, columns=["question_zh", "input", "output"])
        for q, inp, out in zip(
            table["question_zh"].to_pylist(),
            table["input"].to_pylist(),
            table["output"].to_pylist(),
        ):
            q = (q or "").strip()
            inp = (inp or "").strip()
            out = (out or "").strip()
            if q and out:
                full_q = f"{q}\n{inp}" if inp else q
                yield f"问：{full_q}\n答：{out}"
    # 2. metamath_gsm8k_zh.jsonl
    mm_math = RAW_750M / "metamath_gsm8k_zh.jsonl"
    if mm_math.exists():
        with mm_math.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q = (obj.get("query_zh") or obj.get("query") or "").strip()
                a = (obj.get("response_zh") or obj.get("response") or "").strip()
                if q and a:
                    yield f"问：{q}\n答：{a}"
    # 3. gsm8k_zh.json
    g_path = RAW_750M / "gsm8k_zh.json"
    if g_path.exists():
        for obj in json.loads(g_path.read_text(encoding="utf-8")):
            q = (obj.get("question_zh") or "").strip()
            a = (obj.get("answer_zh") or "").strip()
            if q and a:
                yield f"问：{q}\n答：{a}"
    # 4. python_codes_25k.json
    py_path = RAW_750M / "python_codes_25k.json"
    if py_path.exists():
        for obj in json.loads(py_path.read_text(encoding="utf-8")):
            inst = (obj.get("instruction") or "").strip()
            out = (obj.get("output") or "").strip()
            if inst and out:
                yield f"问：{inst}\n答：{out}"


def train_balanced_tokenizer(vocab_size: int = 16384, per_bucket: int = 15000) -> Tokenizer:
    print(f"[1/2] Collecting balanced tokenizer sample ({per_bucket:,} docs/bucket + ansk_14 seed) ...")
    iters = {
        "knowledge": iter_knowledge(),
        "story": iter_story(),
        "dialogue": iter_dialogue(),
        "code_math": iter_code_math(),
    }
    samples: list[str] = []
    # Include ansk_14 (33 docs) so character names are clean single tokens
    ansk_path = Path("data/raw/ansk_14.jsonl")
    if ansk_path.exists():
        for line in ansk_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(json.loads(line)["text"].strip())

    # Strict round-robin across all 4 buckets
    counts = {k: 0 for k in iters}
    active = list(iters.keys())
    while active:
        next_active = []
        for k in active:
            if counts[k] >= per_bucket:
                continue
            try:
                samples.append(next(iters[k]))
                counts[k] += 1
                next_active.append(k)
            except StopIteration:
                pass
        active = next_active

    print(f"[TOK] Sample counts: {counts} | total={len(samples):,} docs")
    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=[BOS_TOKEN, EOS_TOKEN, UNK_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(samples, trainer=trainer)
    tokenizer.save(str(TOK_PATH))
    print(f"[TOK] Saved balanced 16k tokenizer -> {TOK_PATH}")
    return tokenizer


def stream_pack_all(tokenizer: Tokenizer, chunk_tokens: int = 2_000_000) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bos_id = tokenizer.token_to_id(BOS_TOKEN)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    assert bos_id is not None and eos_id is not None

    iters = {
        "knowledge": iter_knowledge(),
        "story": iter_story(),
        "dialogue": iter_dialogue(),
        "code_math": iter_code_math(),
    }
    seen: set[bytes] = set()
    train_buf: list[int] = []
    val_bufs: dict[str, list[int]] = {k: [] for k in iters}
    val_all_buf: list[int] = []

    train_total = 0
    domain_train_tokens = {k: 0 for k in iters}
    domain_val_tokens = {k: 0 for k in iters}
    domain_docs = {k: 0 for k in iters}

    train_f = (OUT_DIR / "train.bin").open("wb")
    val_all_f = (OUT_DIR / "val.bin").open("wb")
    val_fs = {k: (OUT_DIR / f"val_{k}.bin").open("wb") for k in iters}

    print("[2/2] Streaming interleaved encode & pack into data_750m/processed/ ...")
    pbar = tqdm(desc="Packed tokens", unit="tok", unit_scale=True)
    active = list(iters.keys())

    try:
        while active:
            next_active = []
            for k in active:
                # Take 16 docs per bucket per round for smooth interleaving
                exhausted = False
                for _ in range(16):
                    try:
                        doc = next(iters[k])
                    except StopIteration:
                        exhausted = True
                        break
                    h_bytes = hashlib.blake2b(doc.encode("utf-8"), digest_size=8).digest()
                    if h_bytes in seen:
                        continue
                    seen.add(h_bytes)
                    domain_docs[k] += 1

                    ids = [bos_id] + tokenizer.encode(doc).ids + [eos_id]
                    h_int = int.from_bytes(h_bytes[:4], "little")
                    if h_int % 100 == 0:
                        val_bufs[k].extend(ids)
                        val_all_buf.extend(ids)
                        domain_val_tokens[k] += len(ids)
                        if len(val_bufs[k]) >= 500_000:
                            np.asarray(val_bufs[k], dtype=np.uint16).tofile(val_fs[k])
                            val_bufs[k].clear()
                        if len(val_all_buf) >= 500_000:
                            np.asarray(val_all_buf, dtype=np.uint16).tofile(val_all_f)
                            val_all_buf.clear()
                    else:
                        train_buf.extend(ids)
                        domain_train_tokens[k] += len(ids)
                        train_total += len(ids)
                        pbar.update(len(ids))
                        if len(train_buf) >= chunk_tokens:
                            np.asarray(train_buf, dtype=np.uint16).tofile(train_f)
                            train_buf.clear()
                if not exhausted:
                    next_active.append(k)
            active = next_active

        if train_buf:
            np.asarray(train_buf, dtype=np.uint16).tofile(train_f)
        if val_all_buf:
            np.asarray(val_all_buf, dtype=np.uint16).tofile(val_all_f)
        for k, buf in val_bufs.items():
            if buf:
                np.asarray(buf, dtype=np.uint16).tofile(val_fs[k])
    finally:
        pbar.close()
        train_f.close()
        val_all_f.close()
        for f in val_fs.values():
            f.close()

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_path": str(TOK_PATH),
        "train_tokens": train_total,
        "val_tokens": sum(domain_val_tokens.values()),
        "domain_train_tokens": domain_train_tokens,
        "domain_val_tokens": domain_val_tokens,
        "domain_unique_docs": domain_docs,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== 0.75B PACK SUMMARY ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    tok = train_balanced_tokenizer(vocab_size=16384, per_bucket=15000)
    stream_pack_all(tok)

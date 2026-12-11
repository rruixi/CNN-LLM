"""Download the 0.75B-token 4-bucket Chinese corpus into E:\\cnn-llm\\data_750m\\raw.

Uses ModelScope (~7 MB/s) for Fineweb-Edu & COIG-CQIA, and hf-mirror with distributed
HTTP Range sampling for large JSONL files to avoid head-of-file sampling bias.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import urllib.request

RAW_DIR = Path("data_750m/raw")
UA = {"User-Agent": "Mozilla/5.0"}


def download_file(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            print(f"[OK]   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:
            print(f"[WARN] {dest.name} attempt {attempt}/{retries} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}")


def get_content_length(url: str) -> int:
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers.get("Content-Length", "0"))


def download_distributed_jsonl(url: str, dest: Path, target_mb: float, n_slices: int = 4) -> None:
    """Fetch n_slices evenly distributed byte ranges from a large JSONL file and trim partial lines."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > target_mb * 0.8 * 1024 * 1024:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    total_size = get_content_length(url)
    target_bytes = int(target_mb * 1024 * 1024)
    if total_size <= target_bytes or total_size == 0:
        download_file(url, dest)
        return

    slice_bytes = target_bytes // n_slices
    stride = (total_size - slice_bytes) // max(1, n_slices - 1)
    tmp = dest.with_suffix(".jsonl.part")
    written = 0

    with tmp.open("wb") as out:
        for i in range(n_slices):
            start = i * stride
            end = min(total_size - 1, start + slice_bytes - 1)
            print(f"[RANGE] {dest.name} slice {i + 1}/{n_slices}: bytes {start:,}-{end:,} ...")
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            buf = bytearray()
            with urllib.request.urlopen(req, timeout=180) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    buf.extend(chunk)
            # Trim partial first line (if start > 0) and partial last line
            lo = buf.find(b"\n") + 1 if start > 0 else 0
            hi = buf.rfind(b"\n") + 1
            if hi > lo:
                out.write(buf[lo:hi])
                written += hi - lo

    tmp.replace(dest)
    print(f"[OK]   {dest.name} distributed {n_slices} slices ({written / 1e6:.1f} MB)")


def stream_json_array_to_jsonl(url: str, dest: Path, target_mb: float) -> None:
    """Stream a large JSON array file up to target_mb and write clean JSONL."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > target_mb * 0.7 * 1024 * 1024:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    target_bytes = int(target_mb * 1024 * 1024)
    req = urllib.request.Request(url, headers=UA)
    decoder = json.JSONDecoder()
    buf = ""
    written_bytes = 0
    written_docs = 0
    tmp = dest.with_suffix(".jsonl.part")

    print(f"[STREAM] {dest.name} (target={target_mb:.0f} MB) ...")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("w", encoding="utf-8", newline="\n") as out:
        while written_bytes < target_bytes:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="ignore")
            pos = 0
            n = len(buf)
            while pos < n and written_bytes < target_bytes:
                while pos < n and buf[pos] in " \r\n\t,[":
                    pos += 1
                if pos >= n or buf[pos] == "]":
                    break
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                pos = end
                line = json.dumps(obj, ensure_ascii=False) + "\n"
                out.write(line)
                written_bytes += len(line.encode("utf-8"))
                written_docs += 1
            buf = buf[pos:]

    tmp.replace(dest)
    print(f"[OK]   {dest.name} ({written_docs:,} rows, {written_bytes / 1e6:.1f} MB)")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ModelScope fast lane: Fineweb-Edu-Chinese-V2.1 (48 shards ~415MB) + COIG-CQIA (142MB)
    print("=== [Bucket 1 & 3 - ModelScope Fast Lane] ===")
    edu_dir = RAW_DIR / "fineweb_edu_zh"
    edu_dir.mkdir(parents=True, exist_ok=True)
    ms_jobs = [
        (
            f"https://www.modelscope.cn/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/master/4_5/{i:06d}.parquet",
            edu_dir / f"{i:06d}.parquet",
        )
        for i in range(48)
    ]
    ms_jobs.append((
        "https://www.modelscope.cn/datasets/m-a-p/COIG-CQIA/resolve/master/COIG-CQIA-full.jsonl",
        RAW_DIR / "coig_cqia.jsonl",
    ))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download_file, u, p) for u, p in ms_jobs]
        for f in as_completed(futs):
            f.result()

    # 2. Bucket 4 (Code & Math - small/fast files)
    print("\n=== [Bucket 4 - Code & Math] ===")
    download_file(
        "https://hf-mirror.com/datasets/dlface/code_instructions_120k_alpaca_chinese/resolve/main/code_instructions_120k_alpaca_zh.parquet",
        RAW_DIR / "code_alpaca_zh.parquet",
    )
    download_file(
        "https://hf-mirror.com/datasets/meta-math/GSM8K_zh/resolve/main/GSM8K_zh.json",
        RAW_DIR / "gsm8k_zh.json",
    )
    download_file(
        "https://hf-mirror.com/datasets/flytech/python-codes-25k/resolve/main/python-codes-25k.json",
        RAW_DIR / "python_codes_25k.json",
    )
    stream_json_array_to_jsonl(
        "https://hf-mirror.com/datasets/meta-math/MetaMathQA_GSM8K_zh/resolve/main/MetaMathQA_GSM8K_zh.json",
        RAW_DIR / "metamath_gsm8k_zh.jsonl",
        target_mb=190.0,
    )

    # 3. Bucket 2 & 3 (Distributed Range sampling on large JSONL)
    print("\n=== [Bucket 2 & 3 - Distributed Range Sampling] ===")
    download_distributed_jsonl(
        "https://hf-mirror.com/datasets/wdndev/webnovel-chinese/resolve/main/data/webnovel_9.jsonl",
        RAW_DIR / "webnovel_zh_290m.jsonl",
        target_mb=290.0,
        n_slices=4,
    )
    download_distributed_jsonl(
        "https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl",
        RAW_DIR / "minimind_pretrain_420m.jsonl",
        target_mb=420.0,
        n_slices=4,
    )

    print("\n[ALL DONE] 0.75B raw recipe downloaded to", RAW_DIR.resolve())


if __name__ == "__main__":
    main()

"""Package and upload Hybrid-128M-Base (8K, BF16, K=3) to HuggingFace Hub."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import torch
from huggingface_hub import HfApi

ROOT = Path("E:/cnn-llm")
STAGE = ROOT / "checkpoints_128m_hybrid_8k/hf_release"
STAGE.mkdir(parents=True, exist_ok=True)

README_TEXT = """---
license: mit
language:
- zh
- en
tags:
- hybrid-architecture
- causal-conv
- looped-model
- recurrent-depth
- gqa
- text-generation
- pytorch
---

# Hybrid-128M-Base

一个 **循环多尺度因果卷积 (`ins`) + 稀疏全局注意力 (`voc`)** 的 **128.68M** 中英双语预训练基座（8K 原生上下文，未经过 Chat-SFT），在单张消费级显卡 **RTX 5070 Ti (16 GB, BF16)** 上从零训练完成。

完整代码、消融实验与技术文档见 GitHub 仓库：[rruixi/CNN-LLM](https://github.com/rruixi/CNN-LLM)。

---

## 模型概览与核心架构

- **宏拓扑**：`Prelude(2 ins) → Core(4 ins + 1 voc + 10 ins + 1 voc) × K → Coda(3 ins + 1 voc)`
  - `ins`：多尺度门控因果卷积块（`k=7` 膨胀主路并联 `k=3, d=1` 稠密分支）+ SwiGLU FFN + LayerScale + 零初始化 FiLM；
  - `voc`：稀疏全局注意力块（GQA 5:1, `n_heads=10, n_kv_heads=2, head_dim=64`, QK-Norm, RoPE `theta=100,000`）；
  - **Coda 模块（19.49M / 15.1%）** 内置 1 层全局 `voc`，原生支持低成本 Coda-Only 偏好对齐与 ~37 MiB 可插拔风格卡带热切换。
- **参数量与上下文**：**128,684,672 (128.68M)** 唯一参数，32K 中英双语词表（Weight Tying，占 16.3%），唯一层数 22 层，推理推荐 **`K = 3`**（展开 54 层：47 `ins` + 7 `voc`，8K 单序列纯注意力 KV Cache 仅 **28 MiB**，约为同参 23 层纯 Transformer 的 30.4%）。
- **预训练语料**：Stage 1（4K，**2.844B tokens** / 2.20 Epochs，配比：`en_general` 43.7% / `zh_general` 25.0% / `code` 11.1% / `zh_logic` 10.4% / `translation` 9.7%）+ Stage 2（8K 长程退火，**62.91M tokens**，`rope_theta=100k`，固定 `K=3`），合计 **2.907B tokens**。

### 核心实测指标（RTX 5070 Ti, BF16, `K=3`）

| 评测项 | Hybrid-128M-Base (S2 8K) | 参照 (`MiniMind2 104M`) |
|---|---:|---:|
| **OOD-48 双语均值 BPB ↓** | **1.4677** | 1.8881 |
| **OOD-48 中文 BPC ↓** | **4.7498** | 5.3261 |
| **ARC-Easy 全量 (2,376 题, `raw` / `norm`) ↑** | **39.98% / 34.13%** | 26.43% / 25.80% |
| **CMMLU 全量 (11,582 题, S1 `norm`) ↑** | **28.48%** | — |
| **8K NIAH MCQ (`512–3500` / `7500` 档) ↑** | **100% / 80% (8/10)** | — |
| **8K 纯注意力 KV Cache (`B=1`, BF16) ↓** | **28 MiB** *(7 `voc`)* | — |

**能力边界说明**：本权重为纯净预训练基座（Base），具备扎实的双语语言建模与 8K 长上下文单针检索信号，适合作为下游 SFT / Coda-Only 适配与端侧部署起点；受限于 128M 参数与 2.9B 训练总量，在长尾世界知识、复杂多步算术与未微调下的指令遵循上存在明显上限。

---

## 快速跑通方案

### 1. 安装依赖
```bash
pip install torch tokenizers
```

### 2. 下载文件并运行推理
将本仓库的 `model_hybrid_128m.py`、`generate_128m.py`、`best.pt`、`tokenizer_bilingual_32k.json` 下载到同一目录，运行：

```bash
python generate_128m.py --ckpt best.pt --tokenizer-path tokenizer_bilingual_32k.json --prompt "人工智能正在改变现代医疗，" --max-new-tokens 160
```
"""


def main() -> None:
    ckpt = torch.load(ROOT / "checkpoints_128m_hybrid_8k/final_step_00960.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    bf16_sd = {k: v.to(torch.bfloat16).cpu() for k, v in ckpt["model"].items()}
    torch.save({"config": cfg, "model": bf16_sd}, STAGE / "best.pt")
    (STAGE / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.copy2(ROOT / "model_hybrid_128m.py", STAGE / "model_hybrid_128m.py")
    shutil.copy2(ROOT / "generate_128m.py", STAGE / "generate_128m.py")
    shutil.copy2(ROOT / "tokenizer_bilingual_32k.json", STAGE / "tokenizer_bilingual_32k.json")
    (STAGE / "README.md").write_text(README_TEXT, encoding="utf-8")

    api = HfApi()
    repo_id = "rruixi32/Hybrid-128M-Base"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(STAGE),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Hybrid-128M-Base (8K, BF16, K=3)",
    )
    print(f"[HF DONE] Uploaded to https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()

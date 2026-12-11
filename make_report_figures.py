"""Generate 4 publication-grade figures for the Looped Pure-CNN Technical Report."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

Path("figures").mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

# 1. Fig 1: 11.5M Architecture Ablation + 57.34M 4-Domain Loop Sweep
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
fig.patch.set_facecolor("white")

models = ["v1 基线\n(8层直筒)", "v2 失败对照\n(Sandwich+d=64)", "v3 循环纯血CNN\n(Looped K∈{2,3,4})"]
vals = [4.5676, 4.7020, 4.4768]
colors = ["#64748B", "#F87171", "#2563EB"]
ax1.set_facecolor("#F8FAFC")
bars = ax1.bar(models, vals, color=colors, width=0.52, edgecolor="white", linewidth=1.2)
ax1.set_ylim(4.2, 4.85)
ax1.set_ylabel("验证集 Cross-Entropy Loss (nats, ↓)", fontsize=10, color="#1E293B")
ax1.set_title("图 1a：11.5M 同参数架构消融（3000 步）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
for bar, v in zip(bars, vals):
    ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")

ks = [1, 2, 3, 4, 5]
domains = {
    "知识/科普 (knowledge)": ([4.4933, 4.3229, 4.3013, 4.3053, 4.3196], "#E11D48"),
    "对话/问答 (dialogue)": ([3.0097, 2.8376, 2.8196, 2.8259, 2.8415], "#2563EB"),
    "故事/网文 (story)": ([2.9646, 2.8009, 2.7833, 2.7874, 2.8001], "#10B981"),
    "代码/数学 (code_math)": ([2.0155, 1.8068, 1.7839, 1.7895, 1.8062], "#8B5CF6"),
}
ax2.set_facecolor("#F8FAFC")
for label, (ys, col) in domains.items():
    ax2.plot(ks, ys, "o-", color=col, linewidth=2.2, markersize=6, label=label)
    ax2.scatter([3], [ys[2]], color=col, s=90, zorder=6, edgecolors="white", linewidth=1.5)
ax2.axvline(3, color="#94A3B8", linestyle=":", linewidth=1.4)
ax2.text(3.08, 4.42, "K=3 全域最优\n(22等效层, RF=1165)", fontsize=8.8, color="#334155", fontweight="bold")
ax2.set_xticks(ks)
ax2.set_xlabel("推理循环次数 K", fontsize=10, color="#1E293B")
ax2.set_ylabel("分域验证集 Loss (nats, ↓)", fontsize=10, color="#1E293B")
ax2.set_title("图 1b：57.34M 四域 Test-Time 循环深度扫描", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
ax2.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5, loc="center right")

plt.tight_layout()
plt.savefig("figures/fig1_arch_ablation_and_scaling.png", dpi=200, bbox_inches="tight")
plt.close()

# 2. Fig 2: 57.34M Pretraining Curve
steps = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000, 9500, 10000]
tr_l = [5.1235, 4.3228, 3.9862, 3.9133, 3.8634, 3.7193, 3.6617, 3.6227, 3.4641, 3.4516, 3.4654, 3.1190, 3.4500, 3.3755, 3.2311, 3.1239, 3.2710, 3.0628, 3.1905, 3.0110]
va_l = [5.2113, 4.2470, 3.9517, 3.9088, 3.8064, 3.6704, 3.5476, 3.5102, 3.2631, 3.4704, 3.3165, 3.3638, 3.3392, 3.3592, 3.2586, 3.2978, 3.3237, 3.3113, 3.1789, 3.1719]

fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("#F8FAFC")
ax.plot(steps, tr_l, "o--", color="#2563EB", linewidth=1.8, markersize=4.8, alpha=0.85, label="Eval Train Loss (K=4)")
ax.plot(steps, va_l, "s-", color="#E11D48", linewidth=2.3, markersize=5.5, label="Eval Val Loss (K=4)")
ax.scatter([10000], [3.1719], color="#BE123C", s=110, zorder=6, edgecolors="white", linewidth=1.5)
ax.annotate(
    "最终最佳: 3.1719 (K=4)\nK=3 达 3.1386 (零过拟合)",
    xy=(10000, 3.1719),
    xytext=(6600, 3.88),
    fontsize=9.5,
    fontweight="bold",
    color="#9F1239",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF1F2", edgecolor="#FDA4AF"),
    arrowprops=dict(arrowstyle="->", color="#E11D48", lw=1.4),
)
ax.set_title("图 2：57.34M 纯血循环 CNN 预训练曲线（1K 上下文，6.44 亿 unique tokens，RTX 5070 Ti）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
ax.set_xlabel("训练步数 (65,536 tokens/step，总计 6.55 亿 tokens ≈ 1.02 Epoch)", fontsize=10, color="#1E293B")
ax.set_ylabel("Cross-Entropy Loss (nats)", fontsize=10, color="#1E293B")
ax.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.5, loc="upper right")
plt.tight_layout()
plt.savefig("figures/fig2_pretrain_curve_57m.png", dpi=200, bbox_inches="tight")
plt.close()

# 3. Fig 3: Sub-500M Multi-Model Arena Leaderboard
fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=200)
fig.patch.set_facecolor("white")

names_4 = ["Ours Pure-CNN\n(57.3M)", "MiniMind2-Small\n(25.8M)", "MiniMind2\n(104.0M)", "Qwen2.5-0.5B\n(494.0M)"]
cols_4 = ["#2563EB", "#94A3B8", "#64748B", "#10B981"]

ax = axes[0, 0]
ax.set_facecolor("#F8FAFC")
bpc_vals = [5.166, 5.672, 5.264, 3.672]
bars = ax.bar(names_4, bpc_vals, color=cols_4, width=0.52)
ax.set_ylim(0, 6.6)
ax.set_ylabel("Bits Per Character (↓ 越低越好)", fontsize=9.5)
ax.set_title("图 3a：80 篇未见中文短篇 BPC 对比", fontsize=11, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.45)
for b, v in zip(bars, bpc_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold")

ax = axes[0, 1]
ax.set_facecolor("#F8FAFC")
tps_vals = [108.8, 140.6, 77.4, 42.6]
bars = ax.bar(names_4, tps_vals, color=cols_4, width=0.52)
ax.set_ylim(0, 165)
ax.set_ylabel("生成速度 tok/s (↑ 越高越好)", fontsize=9.5)
ax.set_title("图 3b：RTX 5070 Ti 推理速度（B=1, BF16）", fontsize=11, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.45)
for b, v in zip(bars, tps_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold")

ax = axes[1, 0]
ax.set_facecolor("#F8FAFC")
zh_vals = [90, 65, 70, 95]
bars = ax.bar(names_4, zh_vals, color=cols_4, width=0.52)
ax.axhline(50, color="#EF4444", linestyle=":", linewidth=1.2, label="随机基线 50%")
ax.set_ylim(0, 110)
ax.set_ylabel("准确率 % (↑ 越高越好)", fontsize=9.5)
ax.set_title("图 3c：20 题中文日常常识二选一", fontsize=11, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.legend(fontsize=8.5, loc="lower right")
for b, v in zip(bars, zh_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}%", ha="center", fontsize=9.5, fontweight="bold")

ax = axes[1, 1]
ax.set_facecolor("#F8FAFC")
x = np.arange(4)
w = 0.35
arc_v = [28.70, 27.31, 26.47, 65.91]
cm_v = [25.20, 25.63, 25.11, 50.35]
b1 = ax.bar(x - w / 2, arc_v, w, label="ARC-Easy (2,376题)", color="#3B82F6")
b2 = ax.bar(x + w / 2, cm_v, w, label="CMMLU (11,582题)", color="#F59E0B")
ax.axhline(25, color="#EF4444", linestyle=":", linewidth=1.2, label="四选一随机线 25%")
ax.set_xticks(x)
ax.set_xticklabels(names_4, fontsize=9)
ax.set_ylim(0, 78)
ax.set_ylabel("准确率 % (↑ 越高越好)", fontsize=9.5)
ax.set_title("图 3d：全量标准选择题（ARC-Easy & CMMLU）", fontsize=11, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.legend(fontsize=8.2, loc="upper left")
for b in list(b1) + list(b2):
    v = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig("figures/fig3_arena_leaderboard.png", dpi=200, bbox_inches="tight")
plt.close()

# 4. Fig 4: Post-Training Progression & Alignment Tax
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
fig.patch.set_facecolor("white")

stages = ["Chat v3\n(基础SFT)", "Code-SFT\n(300步)", "Code-GRPO\n(60步)", "DAPO SFT\n(600步)", "DAPO DPO\n(100步)", "Dynamic\nGRPO"]
scores = [30, 35, 55, 70, 70, 95]
c_st = ["#94A3B8", "#60A5FA", "#3B82F6", "#8B5CF6", "#A855F7", "#E11D48"]
ax1.set_facecolor("#F8FAFC")
bars = ax1.bar(stages, scores, color=c_st, width=0.55)
ax1.axhline(75, color="#10B981", linestyle="--", linewidth=1.6, label="MiniMind2 104M 基线 (75%)")
ax1.set_ylim(0, 110)
ax1.set_ylabel("Python 单元测试 Pass@1 (%)", fontsize=10)
ax1.set_title("图 4a：后训练与动态采样 GRPO 对 Python Pass@1 的跃升", fontsize=11, fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.45)
ax1.legend(fontsize=9, loc="upper left")
for b, v in zip(bars, scores):
    ax1.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}%", ha="center", fontsize=9.5, fontweight="bold")

st4 = ["Pretrain Base", "DAPO SFT", "DAPO + DPO", "DAPO + GRPO"]
arc_t = [28.70, 27.48, 27.78, 27.53]
cm_t = [25.20, 24.99, 24.94, 24.96]
ax2.set_facecolor("#F8FAFC")
ax2.plot(st4, arc_t, "o-", color="#2563EB", linewidth=2.2, markersize=7, label="ARC-Easy acc (2,376题)")
ax2.plot(st4, cm_t, "s-", color="#F59E0B", linewidth=2.2, markersize=7, label="CMMLU acc (11,582题)")
ax2.set_ylim(22, 32)
ax2.set_ylabel("准确率 (%)", fontsize=10)
ax2.set_title("图 4b：Coda-Only DPO/GRPO 零遗忘验证（Alignment Tax ≈ 0）", fontsize=11, fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.legend(fontsize=9, loc="upper right")
for i, (a, c) in enumerate(zip(arc_t, cm_t)):
    ax2.text(i, a + 0.35, f"{a:.2f}%", ha="center", fontsize=8.8, color="#1D4ED8", fontweight="bold")
    ax2.text(i, c - 0.65, f"{c:.2f}%", ha="center", fontsize=8.8, color="#B45309", fontweight="bold")

plt.tight_layout()
plt.savefig("figures/fig4_posttrain_dapo_grpo.png", dpi=200, bbox_inches="tight")
plt.close()
print("All 4 figures saved successfully.")

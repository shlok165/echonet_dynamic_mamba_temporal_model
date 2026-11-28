"""High-level 'model ladder' graphic for the slides: BiGRU -> Transformer -> BiMamba -> Sync."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Wedge

plt.rcParams.update({"font.family": "sans-serif"})
fig = plt.figure(figsize=(10, 3.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
cards = [
    ("BiGRU", "baseline", "#e8743b", "Reads frames one by one;\ngates decide what to\nkeep or overwrite", "1.74 M params", "gru"),
    ("Transformer", "extra baseline", "#7f8c8d", "Every frame looks at\nevery other frame\n(attention)", "1.19 M params", "attn"),
    ("BiMamba", "intermediate", "#1a9e77", "Fast selective memory:\nthe frame decides what\nto remember", "1.73 M params", "mamba"),
    ("Sync", "proposed", "#2a6fdb", "Mamba + a heartbeat\nclock: compares frames\nby cardiac phase", "2.29 M params", "sync"),
]
w, gap = 2.15, 0.33
for i, (name, role, col, txt, par, icon) in enumerate(cards):
    x0 = 0.15 + i * (w + gap)
    lw = 2.6 if name == "Sync" else 1.2
    ax.add_patch(FancyBboxPatch((x0, 0.25), w, 2.9, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=col, lw=lw))
    ax.add_patch(FancyBboxPatch((x0, 2.55), w, 0.6, boxstyle="round,pad=0.02,rounding_size=0.12", fc=col, ec=col))
    ax.text(x0 + w / 2, 2.93, name, ha="center", va="center", fontsize=15, fontweight="bold", color="white")
    ax.text(x0 + w / 2, 2.66, role, ha="center", va="center", fontsize=9.5, color="white")
    cx, cy = x0 + w / 2, 1.95
    if icon == "gru":          # chain of cells
        for k in range(4):
            ax.add_patch(FancyBboxPatch((cx - 0.75 + k * 0.4, cy - 0.12), 0.26, 0.24, boxstyle="round,pad=0.01", fc=col, ec="none"))
            if k < 3:
                ax.annotate("", (cx - 0.47 + k * 0.4 + 0.12, cy), (cx - 0.49 + k * 0.4, cy), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1))
    elif icon == "attn":       # all-to-all
        xs = [cx - 0.6 + k * 0.4 for k in range(4)]
        for a in xs:
            for b in xs:
                if a < b:
                    ax.plot([a, (a + b) / 2, b], [cy - 0.1, cy + 0.25, cy - 0.1], color="#aaa", lw=0.8)
        for a in xs:
            ax.add_patch(Circle((a, cy - 0.1), 0.09, fc=col, ec="none"))
    elif icon == "mamba":      # fading memory
        for k in range(5):
            ax.add_patch(Circle((cx - 0.7 + k * 0.35, cy), 0.08 + 0.025 * k, fc=col, ec="none", alpha=0.25 + 0.15 * k))
    else:                      # clock
        ax.add_patch(Circle((cx, cy), 0.3, fc="white", ec=col, lw=2))
        ax.add_patch(Wedge((cx, cy), 0.3, 90, 150, fc=col, alpha=0.35, ec="none"))
        ax.plot([cx, cx - 0.15], [cy, cy + 0.26], color=col, lw=2.2)
        ax.plot([cx, cx], [cy, cy + 0.3], color="#555", lw=1)
    ax.text(cx, 1.12, txt, ha="center", va="center", fontsize=10.5, linespacing=1.3)
    ax.text(cx, 0.45, par, ha="center", va="center", fontsize=9, color="#555")
    if i < 3:
        ax.annotate("", (x0 + w + gap - 0.03, 1.7), (x0 + w + 0.03, 1.7), arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.6))
fig.savefig("E:/echo_project/slides_ieee/figs/fig_model_ladder.pdf")
fig.savefig("C:/Users/SHLOK/AppData/Local/Temp/claude/4495759b062ac8c8/719012c3-1352-4a81-9cb7-f1e54a5dd970/scratchpad/ladder.png", dpi=90)
print("ok")

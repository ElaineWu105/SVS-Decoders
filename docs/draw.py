"""Render the decoder overview with Matplotlib. Optional font paths are command-line arguments."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.font_manager import FontProperties

matplotlib.rcParams["pdf.fonttype"] = 42
folder = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(13.8, 10.65))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 1380), ylim=(1065, 0))
ax.axis("off")
ink, gray, accent = "#132734", "#415664", "#006760"
line, pale, mint = "#9caeb6", "#f1f5f6", "#e5f4ef"


def label(x, y, s, size=15, strong=False, color=ink, align="center"):
    font = FontProperties(fname=sys.argv[1 + int(strong)]) if len(sys.argv) == 3 else FontProperties(
        family="DejaVu Serif", weight="bold" if strong else "normal")
    ax.text(x, y, s, fontproperties=font, fontsize=size, color=color,
            ha=align, va="center", linespacing=1.12)


def box(x, y, w, h, fill="white", border=line):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                 boxstyle="round,pad=0,rounding_size=7", lw=1.0,
                 facecolor=fill, edgecolor=border))


def arrow(x, a, b):
    ax.add_patch(FancyArrowPatch((x, a), (x, b), arrowstyle="-|>",
                 mutation_scale=12, shrinkA=0, shrinkB=0, lw=1.05, color=gray))


def stage(x, y, title, body, tint=False):
    box(x, y, 404, 92, mint if tint else "white", accent if tint else line)
    label(x, y-24, title, 15.2, True, accent if tint else ink)
    label(x, y+14, body, 13.6, False, gray)


label(43, 47, "How the three SVS decoders produce bleeding scores", 25.5, True, align="left")
label(45, 89, "64 seconds at 1 fps   /   Four independent 16-frame clips   /   Eight time steps per clip", 16, color=gray, align="left")
box(690, 156, 1296, 80, pale)
label(690, 141, "Shared input from a frozen encoder", 16.5, True)
label(690, 173, "32 steps  ×  196 patches  ×  1,024 channels     →     14 × 14 to 4 × 4 spatial averaging     →     32 × 16 × 1,024", 15)
cols = (245, 690, 1135)
for x, title, subtitle in zip(cols, ["Gate", "Local", "RoPE"],
        ["Spatial gating", "Spatial attention", "Causal attention across space and time"]):
    arrow(x, 197, 221)
    label(x, 247, title, 21, True)
    label(x, 279, subtitle, 14.8, color=gray)
    for begin, end in [(406,430),(525,549),(644,668),(763,787)]:
        arrow(x, begin, end)
    arrow(x,882,905)
stage(245, 359, "Project each region", "LayerNorm → Linear 1,024 to 128\nGELU activation")
stage(245, 478, "Score the 16 regions", "One scalar per region\nSoftmax over space at each step")
stage(245, 597, "Pool within each step", "Weighted sum of 128-D vectors\nDropout 0.2 during training")
stage(245, 716, "Two time offsets", "LayerNorm → Linear 128 to 2\nSubtract 2 from each logit")
stage(245, 835, "Two independent probabilities", "Sigmoid for each second\n32 pairs → 64 scores")
stage(690, 359, "One learned query", "The same query at all 32 steps\nKeys and values from the current step")
stage(690, 478, "Spatial cross-attention", "16 heads over 16 regions per step\nResidual addition to the query")
stage(690, 597, "MLP inside the pooler", "LayerNorm → 1,024 → 4,096 → 1,024\nGELU and a residual connection", True)
stage(690, 716, "Two classes", "LayerNorm → Linear 1,024 to 2\nBackground and bleeding")
stage(690, 835, "One probability per step", "Softmax across the two classes\nRepeat each bleeding score twice")
stage(1135, 359, "Rotary encoding on Q and K", "One query per step, shared weights\nAll regions at current and past steps", True)
stage(1135, 478, "Causal cross-attention", "16 heads and a residual connection\nSame residual MLP as Local")
stage(1135, 597, "Learned absolute positions", "LayerNorm → Linear 1,024 to 384\nAdd one position vector per step", True)
stage(1135, 716, "6 causal Transformer layers", "8 heads per layer, feed-forward width 1,536\nLayerNorm → Linear 384 to 2")
stage(1135, 835, "One probability per step", "Softmax across the two classes\nRepeat each bleeding score twice")
box(690, 942, 1296, 70, pale)
label(690, 929, "One score per second for each decoder", 16.4, True)
label(690, 957, "Join windows within a video   →   smooth scores   →   detect peaks   →   set 70% boundaries   →   Gaussian Soft-NMS", 14.5)
label(42, 1009, "V-JEPA 2 comparison", 15.3, True, align="left", color=accent)
label(42, 1037, "Local is closest to a depth-1 attentive probe. In our RoPE head, the rotation occurs in the pooler, before the six temporal layers.", 14.45, align="left")
fig.savefig(folder / "decoders.png", dpi=145)
fig.savefig(folder / "decoders.pdf")

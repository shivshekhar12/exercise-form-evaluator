"""Figures for the final report -> report/figures/.

Run from the repo root:  .venv/bin/python report/make_figures.py

Diagrams (pipeline, model architectures) are drawn with matplotlib boxes.
Charts read the committed results CSVs, so every number in them regenerates from the experiments.
Image composites only stitch existing images from results/figures/ and presentation/images/ side by side.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREEN, GREY, RED = "#2b6cb0", "#dd6b20", "#2f855a", "#718096", "#c53030"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})


def box(ax, x, y, w, h, text, color, fontsize=9, bold=False):
    """One rounded box with centered text. (x, y) is the lower-left corner in axis units."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.4, edgecolor=color, facecolor=color + "18"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, color="#4a5568"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))


# ---------------------------------------------------------------- 1. pipeline diagram
def pipeline():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    w, h, y = 2.0, 1.05, 2.9
    steps = [
        ("Video\n15 fps, ~30 s\nmany reps", GREY),
        ("MediaPipe Pose\n(pretrained, frozen)\n(F, 33, 4)", GREY),
        ("Clean + normalize\njunk filter, fill gaps,\nhip-center, ÷ torso\n(F, 99)", BLUE),
        ("4 s windows\n60 frames,\n50% overlap\n(N, 60, 99)", BLUE),
        ("Classifier\nMLP · GRU ·\ntransformer · CNN\n(N, 7) logits", BLUE),
    ]
    xs = [0.15 + i * 2.4 for i in range(len(steps))]
    for x, (t, c) in zip(xs, steps):
        box(ax, x, y, w, h, t, c)
    for x in xs[:-1]:
        arrow(ax, x + w, y + h / 2, x + 2.4, y + h / 2)
    ax.text(xs[4] + w / 2, y + h + 0.25, "Exercise (7 classes)\nvideo = mean of window logits",
            ha="center", fontsize=9, color=BLUE, fontweight="bold")

    # the form branch: fixed 5 s clip -> named-fault detectors
    y2 = 0.55
    box(ax, xs[3], y2, w, h, "5 s clip features\n86 measures: angles,\nhand / feet width,\nhip drop, sway", ORANGE)
    box(ax, xs[4], y2, w, h, "One detector per\nnamed fault\n(classical ML)", ORANGE)
    arrow(ax, xs[2] + w, y + 0.2, xs[3] + 0.2, y2 + h)
    arrow(ax, xs[3] + w, y2 + h / 2, xs[4], y2 + h / 2)
    ax.text(xs[4] + w / 2, y2 - 0.35, "Form cue, push-up and squat only\n(e.g. \"feet too wide\")",
            ha="center", va="top", fontsize=9, color=ORANGE, fontweight="bold")
    ax.text(0.15, 0.95, "Deep learning (this project's models)", color=BLUE, fontsize=9, fontweight="bold")
    ax.text(0.15, 0.6, "Classical ML on named faults", color=ORANGE, fontsize=9, fontweight="bold")
    ax.text(0.15, 0.25, "Fixed, not trained by us", color=GREY, fontsize=9, fontweight="bold")
    fig.savefig(OUT / "pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 2. architectures
def architectures():
    fig, axes = plt.subplots(1, 4, figsize=(12, 5.6))
    cols = [
        ("MLP (lecture 3)\n42,887 params", [
            "x  (B, 60, 99)",
            "mean + max over time\n(B, 198)",
            "Linear-ReLU-Dropout\n(B, 128)",
            "Linear-ReLU-Dropout\n(B, 128)",
            "Linear  (B, 7)"]),
        ("GRU (lecture 6)\n187,911 params", [
            "x  (B, 60, 99)",
            "GRU layer 1\n(B, 60, 128)",
            "GRU layer 2\n(B, 60, 128)",
            "last hidden state\n(B, 128)",
            "Dropout + Linear\n(B, 7)"]),
        ("Transformer (lecture 7)\n73,799 params", [
            "x  (B, 60, 99)",
            "Linear embed +\nsinusoidal PE  (B, 60, 64)",
            "2 × encoder layer\n4-head self-attention\n+ FFN, residual, LayerNorm",
            "mean over frames\n(B, 64)",
            "Linear  (B, 7)"]),
        ("Temporal CNN (lectures 4-5)\n115,015 params", [
            "x  (B, 60, 99) → (B, 99, 60)",
            "Conv1d k=5 + BN + ReLU\n(B, 64, 60)",
            "residual block → max-pool\n(B, 64, 30)",
            "residual block →\nglobal avg pool  (B, 64)",
            "Dropout + Linear\n(B, 7)"]),
    ]
    colors = [GREY, BLUE, GREEN, ORANGE]
    for ax, (title, layers), c in zip(axes, cols, colors):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 6)
        ax.axis("off")
        ax.set_title(title, fontsize=10, fontweight="bold", color=c)
        ys = [5.0 - i * 1.15 for i in range(len(layers))]
        for yy, t in zip(ys, layers):
            box(ax, 0.04, yy, 0.92, 0.82, t, c, fontsize=8.5)
        for a, b in zip(ys[:-1], ys[1:]):
            arrow(ax, 0.5, a, 0.5, b + 0.82)
    fig.suptitle("Four classifiers, one input window, one output: 7 exercise logits", fontsize=11)
    fig.savefig(OUT / "architectures.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 3. test results bar chart
def test_results():
    s = pd.read_csv(ROOT / "results/test/summary.csv").set_index("experiment")
    c = pd.read_csv(ROOT / "results/test_cnn/summary.csv").set_index("experiment")
    b = pd.read_csv(ROOT / "results/baselines_test.csv")
    b = b[b.task == "exercise"].set_index("method")
    rows = [
        ("Majority class", b.loc["majority", "macro_f1"], 0, GREY),
        ("Angle stats +\nlogistic regression", b.loc["angle stats + logistic regression", "macro_f1"], 0, GREY),
        ("MLP", s.loc["exercise_mlp", "window_f1_mean"], s.loc["exercise_mlp", "window_f1_std"], BLUE),
        ("Transformer", s.loc["exercise_transformer", "window_f1_mean"], s.loc["exercise_transformer", "window_f1_std"], BLUE),
        ("GRU", s.loc["exercise_gru", "window_f1_mean"], s.loc["exercise_gru", "window_f1_std"], BLUE),
        ("Temporal CNN*", c.loc["exercise_cnn", "window_f1_mean"], c.loc["exercise_cnn", "window_f1_std"], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    ax.barh(names, vals, xerr=[r[2] for r in rows], color=[r[3] for r in rows], capsize=3)
    for i, v in enumerate(vals):
        ax.text(v + rows[i][2] + 0.012, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("window macro-F1 on the 4 unseen test people (mean ± std over 3 seeds)")
    ax.set_title("Exercise recognition, test set (evaluated once)")
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.01, -0.02, "* added after the main test run and evaluated once on its own", fontsize=8, color=GREY)
    fig.savefig(OUT / "test_results.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 4. cross-view chart
def cross_view():
    val = pd.read_csv(ROOT / "results/summary.csv").set_index("experiment")
    test = pd.read_csv(ROOT / "results/test/summary.csv").set_index("experiment")
    views = ["front", "diagonal", "side"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (name, df, col, sd) in zip(axes, [("Validation people", val, "val_f1_mean", "val_f1_std"),
                                              ("Test people", test, "window_f1_mean", "window_f1_std")]):
        x = range(len(views))
        a = [df.loc[f"abl_all_to_{v}", col] for v in views]
        a_sd = [df.loc[f"abl_all_to_{v}", sd] for v in views]
        cr = [df.loc[f"abl_cross_to_{v}", col] for v in views]
        cr_sd = [df.loc[f"abl_cross_to_{v}", sd] for v in views]
        ax.bar([i - 0.2 for i in x], a, 0.4, yerr=a_sd, capsize=3, color=BLUE, label="trained on all 3 views")
        ax.bar([i + 0.2 for i in x], cr, 0.4, yerr=cr_sd, capsize=3, color=ORANGE,
               label="trained on the other 2 views")
        for i in x:
            ax.text(i - 0.2, a[i] + a_sd[i] + 0.02, f"{a[i]:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.2, cr[i] + cr_sd[i] + 0.02, f"{cr[i]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(views)
        ax.set_xlabel("camera view scored on")
        ax.set_title(name)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("window macro-F1 (GRU, 3 seeds)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("A camera view the model never saw: front and diagonal transfer, side does not", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "cross_view.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 5. Qualcomm detectors chart
def qualcomm():
    names = {"shallow": "too shallow", "too_deep": "too deep", "feet_too_narrow": "feet too narrow",
             "feet_too_wide": "feet too wide", "back_not_straight": "back not straight",
             "hands_too_wide": "hands too wide", "hands_too_narrow": "hands too narrow",
             "hips": "hips raised/sagging", "side_to_side": "side to side", "any_fault": "any fault (lumped)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, ex in zip(axes, ["squat", "push_up"]):
        df = pd.read_csv(ROOT / f"results/qevd_form/{ex}_test.csv")
        df = df[df.model != "combined detectors"]
        df = df.iloc[::-1]
        labels = [names[d] for d in df.detector]
        colors = [GREEN if f >= 0.70 else RED for f in df.macro_f1]
        ax.barh(labels, df.macro_f1, color=colors)
        ax.scatter(df.majority_macro_f1, labels, color="black", marker="|", s=120, zorder=3,
                   label="majority-class baseline")
        for i, (f, au) in enumerate(zip(df.macro_f1, df.auroc)):
            ax.text(f + 0.01, i, f"{f:.2f} (AUROC {au:.2f})", va="center", fontsize=8)
        ax.axvline(0.70, color=GREY, ls="--", lw=1)
        ax.set_xlim(0, 1.4)
        ax.set_title({"squat": "Squat: 5 of 5 named faults pass",
                      "push_up": "Push-up: 3 of 6 named faults pass"}[ex])
        ax.set_xlabel("macro-F1, official Qualcomm test (unseen people)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=1, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Named-fault detectors (classical ML). Green = passes the pre-registered 0.70 bar", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "qualcomm_detectors.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 6. image composites
def hstack(paths, out, height=420, gap=12):
    imgs = [Image.open(ROOT / p).convert("RGB") for p in paths]
    imgs = [im.resize((int(im.width * height / im.height), height)) for im in imgs]
    W = sum(im.width for im in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (W, height), "white")
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(OUT / out, quality=90)


def vstack(paths, out, width=1350, gap=10):
    imgs = [Image.open(ROOT / p).convert("RGB") for p in paths]
    imgs = [im.resize((width, int(im.height * width / im.width))) for im in imgs]
    H = sum(im.height for im in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (width, H), "white")
    y = 0
    for im in imgs:
        canvas.paste(im, (0, y))
        y += im.height + gap
    canvas.save(OUT / out, quality=90)


def composites():
    hstack(["presentation/images/view_front.jpg", "presentation/images/view_diagonal.jpg",
            "presentation/images/view_side.jpg"], "views.jpg")
    hstack(["presentation/images/demo_exercise.jpg", "presentation/images/demo_form.jpg"], "demo.jpg", height=700)
    q = ["presentation/images/qevd_correct.jpg", "presentation/images/qevd_feet_too_narrow.jpg",
         "presentation/images/qevd_feet_too_wide.jpg"]
    if all((ROOT / p).exists() for p in q):  # Qualcomm frames are research-only and gitignored
        hstack(q, "qualcomm_frames.jpg")
    for s in ["s02", "s03", "s24"]:
        vstack([f"results/figures/mendeley_squat_{s}_good.jpg", f"results/figures/mendeley_squat_{s}_bad.jpg"],
               f"squat_pair_{s}.jpg")


if __name__ == "__main__":
    pipeline()
    architectures()
    test_results()
    cross_view()
    qualcomm()
    composites()
    print("wrote", sorted(p.name for p in OUT.iterdir()))

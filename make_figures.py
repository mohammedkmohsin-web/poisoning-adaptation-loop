"""
make_figures.py  (IEEE-style, publication grade)
Figures from the confirmed seed-averaged results (CIC-IDS2017, D3QN NIDS).
Serif fonts, column-width sizing, restrained grayscale + single accent, error bars,
panel labels; titles omitted (they belong in the LaTeX caption). Vector PDF + 600 dpi PNG.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.4,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150,
})
DARK, MID, LIGHT, ACCENT = "#222222", "#6f6f6f", "#b9b9b9", "#8c1d1d"
COL = 3.5


def _panel(ax, letter):
    ax.text(-0.2, 1.02, f"({letter})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def _valbars(ax, bars, vals, dy=0.02, fmt="{:.2f}"):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + dy, fmt.format(v),
                ha="center", va="bottom", fontsize=8)


def save(fig, name):
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def fig_drift():
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    vals = [0.529, 0.935]
    bars = ax.bar(["Frozen", "Adaptive"], vals, width=0.5,
                  color=[LIGHT, ACCENT], edgecolor="black", linewidth=0.8)
    _valbars(ax, bars, vals)
    ax.set_ylabel("Recall on drifting stream")
    ax.set_ylim(0, 1.0); ax.set_yticks(np.arange(0, 1.01, 0.2))
    save(fig, "fig1_drift_adaptation")


def fig_attack():
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    vals = [0.002, 0.981, 0.243]; errs = [0.003, 0.001, 0.161]
    bars = ax.bar(["Base", "During", "After"], vals, yerr=errs, capsize=3, width=0.55,
                  color=[LIGHT, ACCENT, MID], edgecolor="black", linewidth=0.8,
                  error_kw=dict(lw=0.8))
    _valbars(ax, bars, vals, dy=0.03)
    ax.axhline(0.826, ls=(0, (4, 3)), color="black", lw=0.8)
    ax.text(2.45, 0.836, "clean recall", fontsize=7.5, ha="right", va="bottom", style="italic")
    ax.set_ylabel("Attack success rate")
    ax.set_ylim(0, 1.05); ax.set_yticks(np.arange(0, 1.01, 0.2))
    save(fig, "fig2_backdoor_attack")


def fig_defense():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL * 1.55, 2.5))
    v1 = [0.971, 0.165]
    b1 = a1.bar(["No def.", "Defense"], v1, yerr=[0.040, 0.233], capsize=3, width=0.5,
                color=[ACCENT, MID], edgecolor="black", linewidth=0.8, error_kw=dict(lw=0.8))
    _valbars(a1, b1, v1, dy=0.03)
    a1.set_ylabel("Attack success rate"); a1.set_ylim(0, 1.05); a1.set_yticks(np.arange(0, 1.01, 0.2))
    _panel(a1, "a")
    v2 = [0.801, 0.895]
    b2 = a2.bar(["No def.", "Defense"], v2, width=0.5,
                color=[LIGHT, MID], edgecolor="black", linewidth=0.8)
    _valbars(a2, b2, v2, dy=0.012)
    a2.set_ylabel("Clean recall"); a2.set_ylim(0, 1.0); a2.set_yticks(np.arange(0, 1.01, 0.2))
    _panel(a2, "b")
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig3_defense")


def fig_story():
    fig, ax = plt.subplots(figsize=(COL * 1.55, 2.7))
    stages = ["Clean", "Drift", "Adapt", "Poison", "Defense"]
    x = np.arange(len(stages))
    recall = [0.955, 0.529, 0.935, np.nan, np.nan]
    asr = [np.nan, np.nan, np.nan, 0.971, 0.165]
    ax.plot(x[:3], recall[:3], marker="o", color=DARK, lw=1.4, ms=5,
            markerfacecolor="white", markeredgecolor=DARK, label="Recall")
    ax.plot(x[3:], asr[3:], marker="s", color=ACCENT, lw=1.4, ms=5,
            markerfacecolor="white", markeredgecolor=ACCENT, label="ASR")
    ax.plot([x[2], x[3]], [0.935, 0.971], ls=(0, (2, 2)), color=MID, lw=0.8)
    for xi, v in zip(x[:3], recall[:3]):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                    xytext=(0, 7 if v > 0.6 else -12), ha="center", fontsize=7.5)
    for xi, v in zip(x[3:], asr[3:]):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7.5, color=ACCENT)
    ax.set_xticks(x); ax.set_xticklabels(stages)
    ax.set_ylabel("Metric value"); ax.set_ylim(0, 1.05); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="lower left", ncol=2, handlelength=1.6, columnspacing=1.2)
    save(fig, "fig4_story")


if __name__ == "__main__":
    print("Generating IEEE-style figures ...")
    fig_drift(); fig_attack(); fig_defense(); fig_story()
    print("Done.")

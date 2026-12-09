"""All plotting. Functions receive computed numbers and never recompute
model quantities.

Style follows the project's dataviz conventions: recessive chrome,
categorical hues in fixed order (fault types use the three all-pairs-safe
slots blue/orange/aqua), status red reserved for thresholds/alarms.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

SURFACE, INK, SECONDARY = "#fcfcfb", "#0b0b0b", "#52514e"
MUTED, GRID, BASELINE = "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CRITICAL = "#d03b3b"

FAULT_COLORS = {"pH disturbance": BLUE, "low air + high CO2": ORANGE,
                "high air": AQUA}
EXTRA_COLOR = VIOLET
WASH_ALPHA = 0.16

PANEL_TITLES = {"Corrected  air volume": "Air flow", "Corrected CO2": "CO2 flow",
                "PT0105": "Pressure PT0105", "TIC0211": "Temp TIC0211",
                "TT0113": "Heater temp TT0113", "LIC0129": "Level LIC0129",
                "AIC0413": "pH AIC0413", "AT0409": "pH AT0409",
                "P-1 Power": "Pump P-1 power"}
BAR_LABELS = {"Corrected  air volume": "Air flow", "Corrected CO2": "CO2 flow",
              "PT0105": "PT0105", "TIC0211": "TIC0211", "TT0113": "TT0113",
              "LIC0129": "LIC0129", "AIC0413": "AIC0413", "AT0409": "AT0409",
              "P-1 Power": "P-1"}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 150,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9, "text.color": INK,
        "axes.edgecolor": BASELINE, "axes.labelcolor": SECONDARY,
        "axes.titlecolor": INK, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def window_legend_handles(windows, extra=False):
    handles, seen = [], set()
    for name, _, _ in windows:
        if name not in seen:
            seen.add(name)
            handles.append(Patch(facecolor=FAULT_COLORS[name],
                                 alpha=WASH_ALPHA + 0.15, label=name))
    if extra:
        handles.append(Patch(facecolor=EXTRA_COLOR, alpha=WASH_ALPHA + 0.15,
                             label="extra alarm event"))
    return handles


def plot_timeseries(df, sensors, windows, title, path):
    fig, axes = plt.subplots(3, 3, figsize=(12, 7.5), sharex=True)
    for ax, sensor in zip(axes.flat, sensors):
        ax.plot(df[sensor].to_numpy(), color=INK, lw=0.5)
        ax.set_title(PANEL_TITLES[sensor], fontsize=9)
        for name, s, e in windows:
            ax.axvspan(s, e, color=FAULT_COLORS[name], alpha=WASH_ALPHA, lw=0)
    for ax in axes[-1]:
        ax.set_xlabel("sample")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    if windows:
        fig.legend(handles=window_legend_handles(windows), loc="upper right",
                   ncols=len(set(w[0] for w in windows)),
                   bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def plot_scree(evals, q, path):
    share = 100.0 * evals / evals.sum()
    cum = share.cumsum()
    x = np.arange(1, len(evals) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x, share, width=0.62, color=BLUE, label="per component")
    ax.plot(x, cum, color=INK, lw=2, marker="o", ms=4, label="cumulative")
    # Annotate the two eigenvalues checked in the spec. lambda1 goes in the
    # empty area up-left of bar 1 (at PC1 the cumulative line touches the
    # bar).
    ax.text(0.55, 42, f"$\\lambda_1$ = {evals[0]:.2f}", fontsize=8,
            color=SECONDARY)
    ax.annotate(f"$\\lambda_2$ = {evals[1]:.2f}", (x[1], share[1]),
                textcoords="offset points", xytext=(0, 6), ha="center",
                fontsize=8, color=SECONDARY)
    ax.axvline(q + 0.5, color=MUTED, lw=1, ls="--")
    ax.annotate(f"q = {q}: {cum[q - 1]:.1f} % cumulative",
                (q + 0.5, 55), textcoords="offset points", xytext=(-4, 0),
                ha="right", fontsize=8, color=SECONDARY)
    ax.set_xlabel("principal component")
    ax.set_ylabel("% of total variance")
    ax.set_title("PCA scree (training data, correlation matrix)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scores_scatter(T_train, T_test, test_labels, path):
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.grid(True, axis="both")
    ax.scatter(T_train[:, 0], T_train[:, 1], s=6, color=MUTED, alpha=0.25,
               lw=0, label="train (normal)")
    for name, color in FAULT_COLORS.items():
        m = test_labels == name
        ax.scatter(T_test[m, 0], T_test[m, 1], s=10, color=color, alpha=0.7,
                   lw=0, label=name)
    ax.set_xlabel("PC1 score $t_1$")
    ax.set_ylabel("PC2 score $t_2$")
    ax.set_title("PC1–PC2 scores: training cloud vs final-test fault samples")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_monitoring(panels, windows, extra_events, threshold_label, title,
                    path):
    """panels = list of (ylabel, series, limit, limit_annotation)."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.8 * len(panels)),
                             sharex=True, squeeze=False)
    for ax, (label, series, limit, limit_ann) in zip(axes.flat, panels):
        ax.plot(series, color=INK, lw=0.5)
        ax.axhline(limit, color=CRITICAL, lw=1.4, ls="--")
        ax.annotate(limit_ann, (len(series), limit), ha="right",
                    textcoords="offset points", xytext=(0, 4), fontsize=8,
                    color=CRITICAL)
        for name, s, e in windows:
            ax.axvspan(s, e, color=FAULT_COLORS[name], alpha=WASH_ALPHA, lw=0)
        for s, e in extra_events:
            ax.axvspan(s, e, color=EXTRA_COLOR, alpha=WASH_ALPHA, lw=0)
        ax.set_yscale("log")
        ax.set_ylabel(label)
    axes.flat[-1].set_xlabel("sample")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    handles = window_legend_handles(windows, extra=bool(extra_events))
    handles.append(Line2D([], [], color=CRITICAL, lw=1.4, ls="--",
                          label=threshold_label))
    fig.legend(handles=handles, loc="upper right", ncols=len(handles),
               bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def plot_contribution_grid(items, sensors, ylabel, title, path):
    """items = list of (subplot_title, shares aligned with sensors)."""
    n = len(items)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 3.0 * nrows),
                             sharey=True, squeeze=False)
    x = np.arange(len(sensors))
    for ax, (sub, shares) in zip(axes.flat, items):
        ax.bar(x, shares, width=0.62, color=BLUE)
        top = np.argsort(shares)[::-1][:3]   # direct labels on top 3 only
        for j in top:
            ax.annotate(f"{shares[j]:.0f}%", (x[j], shares[j]),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8, color=SECONDARY)
        ax.set_xticks(x, [BAR_LABELS[s] for s in sensors], rotation=45,
                      ha="right")
        ax.set_title(sub, fontsize=9)
        ax.set_ylim(0, 105)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def plot_threshold_comparison(strategies, path):
    """strategies = list of (label, burden_pct, n_extra_events)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(strategies))
    ax.bar(x, [b for _, b, _ in strategies], width=0.55, color=BLUE)
    for i, (_, b, nx) in enumerate(strategies):
        ax.annotate(f"{b:.1f} % · {nx} false event{'s' * (nx != 1)}",
                    (i, b), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color=SECONDARY)
    ax.set_xticks(x, [lbl for lbl, _, _ in strategies], fontsize=8)
    ax.set_ylabel("alarm burden (%)")
    ax.set_title("Alarm burden by threshold strategy (final test; "
                 "all strategies detect 4/4 faults)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_latent(latents, test_labels, title, path):
    """latents = list of (panel_title, Z_train, Z_test)."""
    fig, axes = plt.subplots(1, len(latents),
                             figsize=(4.2 * len(latents), 4.0),
                             squeeze=False)
    for ax, (sub, Z_tr, Z_te) in zip(axes.flat, latents):
        ax.grid(True, axis="both")
        ax.scatter(Z_tr[:, 0], Z_tr[:, 1], s=5, color=MUTED, alpha=0.2, lw=0,
                   label="train (normal)")
        for name, color in FAULT_COLORS.items():
            m = test_labels == name
            ax.scatter(Z_te[m, 0], Z_te[m, 1], s=9, color=color, alpha=0.7,
                       lw=0, label=name)
        ax.set_title(sub, fontsize=9)
        ax.set_xlabel("bottleneck unit 1")
    axes.flat[0].set_ylabel("bottleneck unit 2")
    axes.flat[0].legend(loc="best")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)

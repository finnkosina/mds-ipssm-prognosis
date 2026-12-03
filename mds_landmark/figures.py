"""Render the four manuscript figures from aggregate tables only."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_figures(results_file, output_dir):
    results = json.loads(Path(results_file).read_text(encoding="utf-8"))
    FIG = Path(output_dir)
    FIG.mkdir(parents=True, exist_ok=True)
    BLUE = "#216A85"
    ORANGE = "#B45630"
    INK = "#26343C"
    GRAY = "#87969C"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    def save(f, name):
        for ext in ["png", "pdf"]:
            f.savefig(
                FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04
            )
        plt.close(f)

    def read(name):
        return pd.DataFrame(**results["tables"][name.removesuffix(".csv")])

    c = results["cohort"]
    f, ax = plt.subplots(figsize=(6.5, 2.0))
    ax.set(xlim=(-0.15, 3.15), ylim=(-1.3, 1.18))
    ax.axis("off")
    ax.text(
        1.5,
        1.05,
        f"{c['source_records']:,} records → {c['usable_records']:,} usable → {c['complete_scores']:,} with both scores → {c['n']:,} MDS",
        ha="center",
        fontsize=8.6,
    )
    ax.plot([0, 3], [0.38, 0.38], color=GRAY, lw=1.3)
    for start in [0, 2]:
        ax.annotate(
            "",
            xy=(start + 1, 0.38),
            xytext=(start, 0.38),
            arrowprops={"arrowstyle": "->", "lw": 3, "color": BLUE},
        )
    for x, title, detail in [
        (0, "Sampling", f"{c['n']:,} eligible"),
        (1, "Month 12", f"{c['deaths_0']} deaths\n{c['censored_0']} censored"),
        (2, "Month 24", f"{c['n_24']:,} eligible"),
        (3, "Month 36", f"{c['deaths_24']} deaths\n{c['censored_24']} censored"),
    ]:
        ax.scatter(x, 0.38, s=25, color=BLUE)
        ax.text(x, 0.62, title, ha="center", weight="bold")
        ax.text(x, 0.15, detail, ha="center", va="top")
    ax.text(
        1.5,
        -0.65,
        f"By month 24: {c['deaths_before_24']} deaths and {c['censored_before_24']} censored",
        ha="center",
        fontsize=8.2,
    )
    ax.text(
        1.5,
        -1.08,
        "Baseline covariates are retained at both landmarks; eligibility is updated at month 24.",
        ha="center",
        fontsize=8.2,
    )
    f.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.99)
    save(f, "01_cohort_timeline")
    z = read("mds_categories.csv")
    cats = ["Very-Low", "Low", "Moderate-Low", "Moderate-High", "High", "Very-High"]
    colors = ["#9CA6AA", "#7B8F96", "#617A83", "#3E626F", BLUE, ORANGE]
    f = plt.figure(figsize=(6.5, 4.05))
    ax = f.add_axes([0.105, 0.36, 0.66, 0.6])
    label_y = [5.2, 10, 15, 24.5, 32, 41]
    for j, (cat, col) in enumerate(zip(cats, colors)):
        a = z[z.category.eq(cat)]
        if j >= 4:
            ax.fill_between(
                a.month, 100 * a.lo, 100 * a.hi, color=col, alpha=0.11, lw=0
            )
        ax.plot(
            a.month,
            100 * a.mortality,
            color=col,
            marker="s" if j == 5 else "o",
            ms=3.5 if j >= 4 else 2.5,
            lw=2 if j >= 4 else 1.2,
            ls="-" if j >= 4 else ["--", "-.", ":", "-"][j],
        )
        r = a[a.month.eq(24)].iloc[0]
        ax.annotate(
            f"{cat.replace('-', ' ')}  {100 * r.mortality:.1f}%",
            xy=(24, 100 * r.mortality),
            xytext=(26, label_y[j]),
            va="center",
            color=col,
            fontsize=8.3,
            weight="bold" if j >= 4 else "normal",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7},
            annotation_clip=False,
        )
    ax.set(
        xlim=(-0.5, 24.6),
        ylim=(0, 65),
        xticks=[0, 6, 12, 18, 24],
        yticks=[0, 10, 20, 30, 40, 50, 60],
        xlabel="Months already survived since sampling",
        ylabel="Mortality in the next 12 months (%)",
    )
    ax.grid(axis="y", alpha=0.15)
    ta = f.add_axes([0.105, 0.015, 0.87, 0.23])
    ta.axis("off")
    cells = [
        [cat.replace("-", " ")] + [str(int(n)) for n in z[z.category.eq(cat)].n]
        for cat in cats
    ]
    tab = ta.table(
        cellText=cells,
        colLabels=["Patients observed", "0", "6", "12", "18", "24 months"],
        colWidths=[0.3, 0.14, 0.14, 0.14, 0.14, 0.14],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    for (r, j), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor("#EFF2F3")
            cell.set_text_props(weight="bold")
        elif j == 0:
            cell.set_text_props(
                ha="left", color=colors[r - 1], weight="bold" if r >= 5 else "normal"
            )
    save(f, "02_conditional_mortality")
    m = read("mds_metrics.csv")
    u = read("mds_within_pairs.csv")
    cal = read("mds_calibration.csv")
    f, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))
    series = [
        ("Category rank", "All categories", BLUE, "o"),
        ("Continuous IPSS-M rank", "Continuous score", "#63757D", "s"),
    ]
    for i, (name, label, col, mark) in enumerate(series):
        a = m[m.method.eq(name) & m.metric.eq("auc")].sort_values("visit")
        x = np.array([0, 1]) + (i - 0.5) * 0.045
        axs[0].errorbar(
            x,
            a.estimate,
            yerr=np.array([a.estimate - a.lo, a.hi - a.estimate]),
            fmt=mark + "-",
            color=col,
            lw=1.2,
            capsize=2,
            ms=3.5,
            label=label,
        )
    a = u[u.subset.eq("upper") & u.method.eq("Category rank")].sort_values("visit")
    axs[0].errorbar(
        [0, 1],
        a.auc,
        yerr=np.array([a.auc - a.lo, a.hi - a.auc]),
        fmt="D-",
        color=ORANGE,
        lw=1.2,
        ms=3.5,
        capsize=2,
        label="High vs very high only",
    )
    axs[0].axhline(0.5, color="#AAA", ls=":", lw=0.8)
    axs[0].set(
        xticks=[0, 1],
        xticklabels=["Baseline", "Year 2"],
        ylim=(0.4, 1.01),
        xlim=(-0.2, 1.2),
        ylabel="Next-year mortality AUC",
        title="A  Discrimination",
    )
    axs[0].legend(
        frameon=False, fontsize=7.1, loc="upper right", bbox_to_anchor=(1.02, 1.01)
    )
    for t, col, mark, label in [
        (0, "#91A5AC", "s", "Baseline"),
        (24, BLUE, "o", "Year 2"),
    ]:
        a = cal[cal.method.eq("IPSS-M logistic") & cal.visit.eq(t)]
        axs[1].errorbar(
            100 * a.predicted,
            100 * a.observed,
            yerr=np.array([100 * (a.observed - a.lo), 100 * (a.hi - a.observed)]),
            fmt=mark,
            color=col,
            ms=3.5,
            lw=0.8,
            capsize=2,
            label=label,
        )
    axs[1].plot([0, 55], [0, 55], ls="--", color="#AAA", lw=0.8)
    axs[1].set(
        xlim=(0, 55),
        ylim=(0, 55),
        xticks=[0, 10, 20, 30, 40, 50],
        yticks=[0, 10, 20, 30, 40, 50],
        xlabel="Predicted mortality (%)",
        ylabel="Observed mortality (%)",
        title="B  IPSS-M-only calibration",
    )
    axs[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    for ax in axs:
        ax.grid(alpha=0.12)
    f.subplots_adjust(left=0.085, right=0.99, bottom=0.18, top=0.88, wspace=0.42)
    save(f, "03_prediction_and_calibration")
    co = read("mds_outside_score_contrasts.csv")
    settings = [
        "IPSS-M + age",
        "IPSS-M + age + extra blood counts",
        "IPSS-M + age + TET2",
        "IPSS-M + age + sex/disease origin",
        "IPSS-M + all outside-score factors",
    ]
    labels = [
        "Add age to IPSS-M",
        "Extra blood counts*",
        "TET2*",
        "Sex / disease origin*",
        "All these additions*",
    ]
    f, ax = plt.subplots(figsize=(6.5, 2.45))
    a = (
        co[co.visit.eq(24) & co.architecture.eq("Logistic") & co.metric.eq("brier")]
        .set_index("candidate")
        .loc[settings]
    )
    for j, (_, r) in enumerate(a.iterrows()):
        col = BLUE if j == 0 else "#71858D"
        ax.plot([r.sim_lo, r.sim_hi], [j, j], color=col, lw=0.8, alpha=0.6)
        ax.plot([r.lo, r.hi], [j, j], color=col, lw=2.2)
        ax.scatter(r.gain, j, color=col, s=20, zorder=3)
    ax.axvline(0, color="#999", ls="--", lw=0.8)
    ax.axhline(0.5, color="#DDD", lw=0.7)
    ax.set(
        yticks=range(5),
        yticklabels=labels,
        xlim=(-0.003, 0.0068),
        xticks=[-0.002, 0, 0.002, 0.004, 0.006],
        xlabel="Reduction in year-two Brier score (positive favors addition)",
    )
    ax.grid(axis="x", alpha=0.13)
    ax.invert_yaxis()
    f.subplots_adjust(left=0.27, right=0.99, top=0.97, bottom=0.22)
    save(f, "04_incremental_information")
    print("Created four MDS-primary figures in PNG and vector PDF.")

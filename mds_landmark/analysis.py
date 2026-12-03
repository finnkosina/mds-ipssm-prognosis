"""Observed mortality, score prediction and added-information comparisons."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sksurv.nonparametric import kaplan_meier_estimator
from .models import (
    LAB,
    GENES,
    fit,
    fit_cox,
    predict_cox,
    weights,
    fast_auc,
    conditional_km as km,
    FEATURE_SETS,
    FEATURE_CONTRASTS,
    ARCHITECTURES,
    OUTSIDE_SETS,
    OUTSIDE_CONTRASTS,
)

PAPER_TABLES = {
    "mds_metrics",
    "mds_categories",
    "mds_changes",
    "mds_within_pairs",
    "mds_gains",
    "mds_gain_changes",
    "mds_brier_skill",
    "mds_calibration",
    "mds_ablation_metrics",
    "mds_ablation_contrasts",
    "mds_ablation_benchmark_check",
    "mds_outside_score_metrics",
    "mds_outside_score_contrasts",
    "mds_outside_score_changes",
    "mds_category_contrasts",
    "mds_diagnostics",
    "broader_metrics",
    "broader_outside_score_contrasts",
    "broader_categories",
}


def save_table(results, name, frame):
    name = name.removesuffix(".csv")
    if name in PAPER_TABLES:
        results["tables"][name] = (
            frame.astype(object).where(frame.notna(), None).to_dict(orient="split")
        )


CATS = ["Very-Low", "Low", "Moderate-Low", "Moderate-High", "High", "Very-High"]
RANKS = ["Category rank", "Category rank: upper two merged", "Continuous IPSS-M rank"]
PROBS = [
    "Population KM",
    "Category KM: current landmark",
    "Category KM: unchanged baseline",
    "IPSS-M logistic",
    "IPSS-M logistic: unchanged baseline",
    "Age + IPSS-M logistic",
    "Age + IPSS-M + clinical logistic",
    "Age + IPSS-M + genes logistic",
    "Raw predictors logistic",
    "Raw predictors boosting",
    "Raw + scores logistic",
    "Raw + scores boosting",
    "IPSS-M Cox: refitted",
    "IPSS-M Cox: conditioned baseline",
]
NAMES = RANKS + PROBS


def auc_safe(y, p, w):
    if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
        return np.nan
    return fast_auc(y, p, w)


def forecasts(d, label):
    """Return patient-level held-out predictions in memory at both landmarks."""
    frames = {}
    base_log = {}
    base_cox = {}
    base_rates = {}
    raw = ["AGE"] + LAB + ["cyto"] + GENES + ["gene_count", "no_variant_row"]
    spec = {
        "IPSS-M logistic": ("linear_0.05", ["IPSSM_SCORE"]),
        "Age + IPSS-M logistic": ("linear_0.05", ["AGE", "IPSSM_SCORE"]),
        "Age + IPSS-M + clinical logistic": (
            "linear_0.05",
            ["AGE", "IPSSM_SCORE"] + LAB + ["cyto"],
        ),
        "Age + IPSS-M + genes logistic": (
            "linear_0.05",
            ["AGE", "IPSSM_SCORE"] + GENES + ["gene_count", "no_variant_row"],
        ),
        "Raw predictors logistic": ("linear_0.05", raw),
        "Raw predictors boosting": ("boost_5", raw),
        "Raw + scores logistic": ("linear_0.05", raw + ["IPSSM_SCORE", "IPSSR_SCORE"]),
        "Raw + scores boosting": ("boost_5", raw + ["IPSSM_SCORE", "IPSSR_SCORE"]),
    }
    for t in [0, 24]:
        x = d[d.OS_MONTHS > t].copy()
        x["death"] = (x.event.eq(1) & x.OS_MONTHS.le(t + 12)).astype(int)
        x["Category rank"] = x.IPSSM.map(dict(zip(CATS, range(6)))).astype(float)
        x["Category rank: upper two merged"] = x["Category rank"].clip(upper=4)
        x["Continuous IPSS-M rank"] = x.IPSSM_SCORE
        for fold, z in x.groupby("fold"):
            a = x[x.fold != fold]
            assert set(a.CENTER).isdisjoint(z.CENTER)
            w = weights(a, a, t, t + 12)
            x.loc[z.index, "w"] = weights(a, z, t, t + 12)
            rates = {cat: km(g, t)[2] for cat, g in a.groupby("IPSSM")}
            x.loc[z.index, "Population KM"] = km(a, t)[2]
            x.loc[z.index, "Category KM: current landmark"] = z.IPSSM.map(rates)
            if t == 0:
                base_rates[fold] = rates
            x.loc[z.index, "Category KM: unchanged baseline"] = z.IPSSM.map(
                base_rates[fold]
            )
            for name, (arch, cols) in spec.items():
                m = fit(arch, a, w, cols)
                x.loc[z.index, name] = m.predict_proba(z[cols])[:, 1]
                if t == 0 and name == "IPSS-M logistic":
                    base_log[fold] = m
            x.loc[z.index, "IPSS-M logistic: unchanged baseline"] = base_log[
                fold
            ].predict_proba(z[["IPSSM_SCORE"]])[:, 1]
            c = fit_cox(a, t)
            if t == 0:
                base_cox[fold] = c
            x.loc[z.index, "IPSS-M Cox: refitted"] = predict_cox(c, z, 12)
            x.loc[z.index, "IPSS-M Cox: conditioned baseline"] = predict_cox(
                base_cox[fold], z, t + 12, t
            )
            for subset, categories in [
                ("upper", ["High", "Very-High"]),
                ("lower", ["Very-Low", "Low"]),
            ]:
                az = a[a.IPSSM.isin(categories)]
                zz = z[z.IPSSM.isin(categories)]
                if len(zz):
                    x.loc[zz.index, "w_" + subset] = weights(az, zz, t, t + 12)
        assert np.isfinite(x[NAMES].to_numpy()).all()
        frames[t] = x
        print(label, "predictions ready", t, flush=True)
    return frames


def evaluate(d, label, frames, results):
    """Write aggregate score performance, paired contrasts and calibration."""
    centres = np.sort(d.CENTER.unique())
    rng = np.random.default_rng(20261201)
    counts = np.array(
        [
            np.bincount(
                rng.integers(len(centres), size=len(centres)), minlength=len(centres)
            )
            for _ in range(1000)
        ]
    )
    point = {}
    boot = {}
    subpoint = {}
    subboot = {}
    metrics = []
    submetrics = []
    cal = []
    diagnostics = []
    for t, x in frames.items():
        y = x.death.to_numpy()
        w = x.w.to_numpy()
        p = x[NAMES].to_numpy()
        idx = pd.Categorical(x.CENTER, categories=centres).codes
        e = w[:, None] * (p - y[:, None]) ** 2
        e[:, : len(RANKS)] = np.nan

        def assess(mult):
            ww = w * mult
            aa = np.array([auc_safe(y, p[:, i], ww) for i in range(len(NAMES))])
            bb = (e * mult[:, None]).sum(0) / mult.sum()
            return np.array([aa, bb])

        point[t] = assess(np.ones(len(x)))
        boot[t] = np.array([assess(c[idx]) for c in counts])
        for j, name in enumerate(NAMES):
            assert (
                abs(point[t][0, j] - roc_auc_score(y, p[:, j], sample_weight=w)) < 1e-12
            )
            for k, metric in enumerate(["auc", "brier"]):
                if k == 1 and name in RANKS:
                    continue
                lo, hi = np.nanquantile(boot[t][:, k, j], [0.025, 0.975])
                metrics.append(
                    [
                        label,
                        t,
                        name,
                        metric,
                        len(x),
                        int(y.sum()),
                        point[t][k, j],
                        lo,
                        hi,
                    ]
                )
            if name in [
                "Category KM: current landmark",
                "Category KM: unchanged baseline",
                "IPSS-M logistic",
                "IPSS-M logistic: unchanged baseline",
                "Age + IPSS-M logistic",
                "Raw predictors boosting",
                "IPSS-M Cox: conditioned baseline",
            ]:
                q = pd.qcut(x[name], 5, duplicates="drop")
                for group, z in x.groupby(q, observed=True):
                    n, deaths, risk, lo, hi = km(z, t)
                    cal.append(
                        [
                            label,
                            t,
                            name,
                            str(group),
                            n,
                            deaths,
                            z[name].mean(),
                            risk,
                            lo,
                            hi,
                        ]
                    )
        diagnostics.append(
            [
                label,
                t,
                len(x),
                x.CENTER.nunique(),
                int(y.sum()),
                int((w == 0).sum()),
                float(w.max()),
                float(w.sum()),
                float(w.sum() ** 2 / (w**2).sum()),
            ]
        )
        for subset, categories in [
            ("upper", ["High", "Very-High"]),
            ("lower", ["Very-Low", "Low"]),
        ]:
            z = x[x.IPSSM.isin(categories)]
            yy = z.death.to_numpy()
            ww = z["w_" + subset].to_numpy()
            zi = pd.Categorical(z.CENTER, categories=centres).codes
            for name in ["Category rank", "Continuous IPSS-M rank"]:
                pp = z[name].to_numpy()
                value = auc_safe(yy, pp, ww)
                b = np.array([auc_safe(yy, pp, ww * c[zi]) for c in counts])
                subpoint[t, subset, name] = value
                subboot[t, subset, name] = b
                lo, hi = np.nanquantile(b, [0.025, 0.975])
                submetrics.append(
                    [
                        label,
                        t,
                        subset,
                        name,
                        len(z),
                        int(yy.sum()),
                        value,
                        lo,
                        hi,
                        int(np.isfinite(b).sum()),
                    ]
                )
    changes = []
    gains = []
    interactions = []
    for j, name in enumerate(NAMES):
        for k, metric in enumerate(["auc", "brier"]):
            if k == 1 and name in RANKS:
                continue
            delta = point[24][k, j] - point[0][k, j]
            rep = boot[24][:, k, j] - boot[0][:, k, j]
            lo, hi = np.nanquantile(rep, [0.025, 0.975])
            changes.append([label, name, metric, delta, lo, hi])
    comparisons = [
        ("Category rank", "Category rank: upper two merged"),
        ("Category rank", "Continuous IPSS-M rank"),
    ]
    for reference in [
        "Category KM: current landmark",
        "IPSS-M logistic",
        "Age + IPSS-M logistic",
        "Population KM",
    ]:
        comparisons += [(reference, n) for n in PROBS if n != reference]
    for reference, name in comparisons:
        j = NAMES.index(reference)
        i = NAMES.index(name)
        for k, metric in enumerate(["auc", "brier"]):
            if k == 1 and (name in RANKS or reference in RANKS):
                continue
            sign = 1 if k == 0 else -1
            values = {}
            replicates = {}
            for t in [0, 24]:
                values[t] = sign * (point[t][k, i] - point[t][k, j])
                replicates[t] = sign * (boot[t][:, k, i] - boot[t][:, k, j])
                lo, hi = np.nanquantile(replicates[t], [0.025, 0.975])
                gains.append([label, t, reference, name, metric, values[t], lo, hi])
            delta = values[24] - values[0]
            b = replicates[24] - replicates[0]
            lo, hi = np.nanquantile(b, [0.025, 0.975])
            interactions.append([label, reference, name, metric, delta, lo, hi])
    for subset in ["upper", "lower"]:
        for name in ["Category rank", "Continuous IPSS-M rank"]:
            value = subpoint[24, subset, name] - subpoint[0, subset, name]
            b = subboot[24, subset, name] - subboot[0, subset, name]
            lo, hi = np.nanquantile(b, [0.025, 0.975])
            changes.append([label, subset + ": " + name, "auc", value, lo, hi])
    tables = {
        "metrics": (
            metrics,
            [
                "cohort",
                "visit",
                "method",
                "metric",
                "n",
                "deaths",
                "estimate",
                "lo",
                "hi",
            ],
        ),
        "changes": (
            changes,
            ["cohort", "method", "metric", "year2_minus_baseline", "lo", "hi"],
        ),
        "gains": (
            gains,
            ["cohort", "visit", "reference", "method", "metric", "gain", "lo", "hi"],
        ),
        "gain_changes": (
            interactions,
            [
                "cohort",
                "reference",
                "method",
                "metric",
                "gain_year2_minus_baseline",
                "lo",
                "hi",
            ],
        ),
        "within_pairs": (
            submetrics,
            [
                "cohort",
                "visit",
                "subset",
                "method",
                "n",
                "deaths",
                "auc",
                "lo",
                "hi",
                "valid_bootstraps",
            ],
        ),
        "calibration": (
            cal,
            [
                "cohort",
                "visit",
                "method",
                "quintile",
                "n",
                "deaths",
                "predicted",
                "observed",
                "lo",
                "hi",
            ],
        ),
        "diagnostics": (
            diagnostics,
            [
                "cohort",
                "visit",
                "n",
                "centres",
                "deaths",
                "zero_weight",
                "max_weight",
                "sum_weight",
                "effective_weighted_n",
            ],
        ),
    }
    for name, (rows, cols) in tables.items():
        save_table(results, f"{label}_{name}.csv", pd.DataFrame(rows, columns=cols))
    skill = []
    j = NAMES.index("Population KM")
    for t in [0, 24]:
        for name in PROBS:
            if name == "Population KM":
                continue
            i = NAMES.index(name)
            val = 1 - point[t][1, i] / point[t][1, j]
            b = 1 - boot[t][:, 1, i] / boot[t][:, 1, j]
            lo, hi = np.quantile(b, [0.025, 0.975])
            skill.append([label, t, name, val, lo, hi])
    save_table(
        results,
        f"{label}_brier_skill.csv",
        pd.DataFrame(
            skill, columns=["cohort", "visit", "method", "brier_skill", "lo", "hi"]
        ),
    )
    rows = [
        [label, cat, t, *km(d[d.IPSSM.eq(cat)], t)]
        for cat in CATS
        for t in [0, 6, 12, 18, 24]
    ]
    save_table(
        results,
        f"{label}_categories.csv",
        pd.DataFrame(
            rows,
            columns=[
                "cohort",
                "category",
                "month",
                "n",
                "deaths",
                "mortality",
                "lo",
                "hi",
            ],
        ),
    )
    print(label, "completed", flush=True)


def risks(data):
    times, survival = kaplan_meier_estimator(data.event.astype(bool), data.OS_MONTHS)

    def at(time):
        return np.r_[1.0, survival][np.searchsorted(times, time, side="right")]

    return np.array([1 - at(12), 1 - at(36) / at(24)])


def describe(data, flow, results):
    summary = dict(flow)
    summary.update(
        n=len(data),
        centres=int(data.CENTER.nunique()),
        age_median=float(data.AGE.median()),
        age_q25=float(data.AGE.quantile(0.25)),
        age_q75=float(data.AGE.quantile(0.75)),
        female_pct=float(data.SEX.eq("Female").mean() * 100),
        excluded_related_diagnoses=flow["complete_scores"] - len(data),
    )
    for landmark in [0, 24]:
        eligible = data[data.OS_MONTHS > landmark]
        summary[f"n_{landmark}"] = len(eligible)
        summary[f"deaths_{landmark}"] = int(
            (eligible.OS_MONTHS.le(landmark + 12) & eligible.event.eq(1)).sum()
        )
        summary[f"censored_{landmark}"] = int(
            (eligible.OS_MONTHS.le(landmark + 12) & eligible.event.eq(0)).sum()
        )
    summary["deaths_before_24"] = int((data.OS_MONTHS.le(24) & data.event.eq(1)).sum())
    summary["censored_before_24"] = int(
        (data.OS_MONTHS.le(24) & data.event.eq(0)).sum()
    )
    assert summary["n_24"] + summary["deaths_before_24"] + summary[
        "censored_before_24"
    ] == len(data)
    rng = np.random.default_rng(20261202)
    point, boot = ({}, {})
    for category in CATS:
        group = data[data.IPSSM.eq(category)]
        point[category] = risks(group)
        boot[category] = np.array(
            [
                risks(group.iloc[rng.integers(len(group), size=len(group))])
                for _ in range(1000)
            ]
        )
    rows = []
    for label, low, high in [
        ("High vs very high", "High", "Very-High"),
        ("Very low vs low", "Very-Low", "Low"),
        ("Very low vs very high", "Very-Low", "Very-High"),
    ]:
        gap = point[high] - point[low]
        samples = boot[high] - boot[low]
        for index, landmark in enumerate([0, 24]):
            lo, hi = np.quantile(samples[:, index], [0.025, 0.975])
            rows.append([label, landmark, gap[index], lo, hi])
        lo, hi = np.quantile(samples[:, 1] - samples[:, 0], [0.025, 0.975])
        rows.append([label, "change", gap[1] - gap[0], lo, hi])
    save_table(
        results,
        "mds_category_contrasts.csv",
        pd.DataFrame(rows, columns=["comparison", "visit", "gap", "lo", "hi"]),
    )
    results["cohort"] = summary


def feature_comparisons(data, label, results):
    """Fit predictor blocks once and reuse predictions across paired comparisons."""
    centres = np.sort(data.CENTER.unique())
    rng = np.random.default_rng(20261201)
    draws = np.array(
        [
            np.bincount(
                rng.integers(len(centres), size=len(centres)), minlength=len(centres)
            )
            for _ in range(1000)
        ]
    )
    cache = {}

    def evaluate_family(sets, prefix):
        names = [
            (architecture, name) for architecture in ARCHITECTURES for name in sets
        ]
        points, bootstraps, rows = {}, {}, []
        for landmark in [0, 24]:
            eligible = data[data.OS_MONTHS > landmark].copy()
            eligible["death"] = (
                eligible.event.eq(1) & eligible.OS_MONTHS.le(landmark + 12)
            ).astype(int)
            predictions = pd.DataFrame(
                index=eligible.index, columns=range(len(names)), dtype=float
            )
            for fold, test in eligible.groupby("fold"):
                train = eligible[eligible.fold != fold]
                assert set(train.CENTER).isdisjoint(test.CENTER)
                train_weights = weights(train, train, landmark, landmark + 12)
                eligible.loc[test.index, "w"] = weights(
                    train, test, landmark, landmark + 12
                )
                for index, (architecture, name) in enumerate(names):
                    columns = sets[name]
                    key = (landmark, fold, architecture, tuple(columns))
                    if key not in cache:
                        estimator = fit(
                            ARCHITECTURES[architecture], train, train_weights, columns
                        )
                        cache[key] = estimator.predict_proba(test[columns])[:, 1]
                    predictions.loc[test.index, index] = cache[key]
            prediction = predictions.to_numpy()
            outcome, weight = eligible.death.to_numpy(), eligible.w.to_numpy()
            assert np.isfinite(prediction).all()
            errors = weight[:, None] * (prediction - outcome[:, None]) ** 2
            centre_index = pd.Categorical(eligible.CENTER, categories=centres).codes

            def assess(multiplicity):
                return np.array(
                    [
                        [
                            fast_auc(
                                outcome, prediction[:, index], weight * multiplicity
                            )
                            for index in range(len(names))
                        ],
                        (errors * multiplicity[:, None]).sum(0) / multiplicity.sum(),
                    ]
                )

            points[landmark] = assess(np.ones(len(eligible)))
            bootstraps[landmark] = np.array(
                [assess(draw[centre_index]) for draw in draws]
            )
            low, high = np.quantile(bootstraps[landmark], [0.025, 0.975], axis=0)
            for index, (architecture, name) in enumerate(names):
                values = points[landmark][:, index]
                assert (
                    abs(
                        values[0]
                        - roc_auc_score(
                            outcome, prediction[:, index], sample_weight=weight
                        )
                    )
                    < 1e-12
                )
                row = [label, landmark, architecture, name]
                if prefix == "ablation":
                    row.append(len(sets[name]))
                row += [
                    len(eligible),
                    int(outcome.sum()),
                    values[0],
                    low[0, index],
                    high[0, index],
                    values[1],
                    low[1, index],
                    high[1, index],
                ]
                rows.append(row)
        columns = ["cohort", "visit", "architecture", "configuration"]
        if prefix == "ablation":
            columns += ["n_raw_inputs"]
        columns += [
            "n",
            "deaths",
            "auc",
            "auc_lo",
            "auc_hi",
            "brier",
            "brier_lo",
            "brier_hi",
        ]
        save_table(
            results, f"{label}_{prefix}_metrics", pd.DataFrame(rows, columns=columns)
        )
        return names, points, bootstraps

    def compare_family(family, contrasts, prefix):
        names, points, bootstraps = family
        rows, replicates, changes, change_replicates = [], [], [], []
        for architecture in ARCHITECTURES:
            for title, reference, candidate in contrasts:
                ref = names.index((architecture, reference))
                cand = names.index((architecture, candidate))
                for metric_index, metric in enumerate(["auc", "brier"]):
                    sign = 1 if metric == "auc" else -1
                    gains, samples = {}, {}
                    for landmark in [0, 24]:
                        gains[landmark] = sign * (
                            points[landmark][metric_index, cand]
                            - points[landmark][metric_index, ref]
                        )
                        samples[landmark] = sign * (
                            bootstraps[landmark][:, metric_index, cand]
                            - bootstraps[landmark][:, metric_index, ref]
                        )
                        low, high = np.quantile(samples[landmark], [0.025, 0.975])
                        row = [label, landmark, architecture]
                        if prefix == "ablation":
                            row.append(title)
                        rows.append(
                            row
                            + [reference, candidate, metric, gains[landmark], low, high]
                        )
                        replicates.append(samples[landmark])
                    delta = gains[24] - gains[0]
                    samples_delta = samples[24] - samples[0]
                    low, high = np.quantile(samples_delta, [0.025, 0.975])
                    row = [label, architecture]
                    if prefix == "ablation":
                        row.append(title)
                    changes.append(
                        row + [reference, candidate, metric, delta, low, high]
                    )
                    change_replicates.append(samples_delta)

        def simultaneous(table, samples):
            values = np.array([row[-3] for row in table])
            samples = np.array(samples).T
            standard_error = samples.std(0, ddof=1)
            valid = standard_error > 1e-14
            maximum = np.abs(
                (samples[:, valid] - values[None, valid]) / standard_error[None, valid]
            ).max(1)
            critical = np.quantile(maximum, 0.95)
            for row, value, error in zip(table, values, standard_error):
                row.extend([value - critical * error, value + critical * error])
                if prefix == "ablation":
                    row.append(critical)

        simultaneous(rows, replicates)
        simultaneous(changes, change_replicates)
        extra = ["comparison"] if prefix == "ablation" else []
        interval = ["lo", "hi", "sim_lo", "sim_hi"] + (
            ["sim_critical"] if prefix == "ablation" else []
        )
        columns = (
            ["cohort", "visit", "architecture"]
            + extra
            + ["reference", "candidate", "metric", "gain"]
            + interval
        )
        save_table(
            results, f"{label}_{prefix}_contrasts", pd.DataFrame(rows, columns=columns)
        )
        columns = (
            ["cohort", "architecture"]
            + extra
            + ["reference", "candidate", "metric", "gain_year2_minus_baseline"]
            + interval
        )
        save_table(
            results, f"{label}_{prefix}_changes", pd.DataFrame(changes, columns=columns)
        )

    blocks = evaluate_family(FEATURE_SETS, "ablation")
    compare_family(blocks, FEATURE_CONTRASTS, "ablation")
    outside = evaluate_family(OUTSIDE_SETS, "outside_score")
    compare_family(
        outside,
        [("", reference, candidate) for reference, candidate in OUTSIDE_CONTRASTS],
        "outside_score",
    )

    # Reuse block predictions for the exploratory architecture comparison.
    names, points, bootstraps = blocks
    candidate = names.index(("Boosting", "Age + IPSS-R + molecular"))
    rows = []
    references = [
        ("Logistic", "Age + IPSS-M"),
        ("Logistic", "IPSS-M only"),
        ("Boosting", "All 27 baseline predictors"),
        ("Logistic", "Age + IPSS-R + molecular"),
    ]
    for architecture, name in references:
        reference = names.index((architecture, name))
        for metric_index, metric in enumerate(["auc", "brier"]):
            sign = 1 if metric == "auc" else -1
            for landmark in [0, 24]:
                gain = sign * (
                    points[landmark][metric_index, candidate]
                    - points[landmark][metric_index, reference]
                )
                samples = sign * (
                    bootstraps[landmark][:, metric_index, candidate]
                    - bootstraps[landmark][:, metric_index, reference]
                )
                low, high = np.quantile(samples, [0.025, 0.975])
                rows.append(
                    [label, landmark, architecture, name, metric, gain, low, high]
                )
    save_table(
        results,
        f"{label}_ablation_benchmark_check",
        pd.DataFrame(
            rows,
            columns=[
                "cohort",
                "visit",
                "reference_architecture",
                "reference_configuration",
                "metric",
                "gain",
                "lo",
                "hi",
            ],
        ),
    )

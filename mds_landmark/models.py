"""Predictor blocks, fixed estimators and censoring-adjusted statistics."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from sksurv.util import Surv

LAB = ["BM_BLAST", "HB", "PLT", "WBC", "ANC", "MONOCYTES"]
GENES = [
    "TP53",
    "ASXL1",
    "SF3B1",
    "RUNX1",
    "SRSF2",
    "TET2",
    "U2AF1",
    "EZH2",
    "NRAS",
    "DNMT3A",
    "IDH2",
    "STAG2",
    "CBL",
    "BCOR",
    "ETV6",
    "NF1",
    "FLT3",
]
MOL = GENES + ["gene_count", "no_variant_row"]
CLIN = ["AGE"] + LAB + ["cyto"]
FULL = CLIN + MOL
FEATURE_SETS = {
    "Age only": ["AGE"],
    "Clinical + cytogenetics": CLIN,
    "Molecular only": MOL,
    "Age + molecular": ["AGE"] + MOL,
    "All 27 baseline predictors": FULL,
    "27 minus age": [c for c in FULL if c != "AGE"],
    "27 minus cytogenetics": [c for c in FULL if c != "cyto"],
    "27 minus blood/marrow": [c for c in FULL if c not in LAB],
    "IPSS-M only": ["IPSSM_SCORE"],
    "Age + IPSS-M": ["AGE", "IPSSM_SCORE"],
    "IPSS-R only": ["IPSSR_SCORE"],
    "Age + IPSS-R": ["AGE", "IPSSR_SCORE"],
    "Age + IPSS-R + molecular": ["AGE", "IPSSR_SCORE"] + MOL,
    "27 + IPSS-M": FULL + ["IPSSM_SCORE"],
    "27 + IPSS-R": FULL + ["IPSSR_SCORE"],
    "27 + both scores": FULL + ["IPSSM_SCORE", "IPSSR_SCORE"],
    "Age + both scores": ["AGE", "IPSSM_SCORE", "IPSSR_SCORE"],
}
ARCHITECTURES = {"Logistic": "linear_0.05", "Boosting": "boost_5"}
FEATURE_CONTRASTS = [
    ("Remove IPSS-M, retain raw inputs", "27 + IPSS-M", "All 27 baseline predictors"),
    ("Remove IPSS-M, retain IPSS-R", "27 + both scores", "27 + IPSS-R"),
    ("Add IPSS-R to raw predictors", "All 27 baseline predictors", "27 + IPSS-R"),
    ("Add IPSS-R when IPSS-M present", "27 + IPSS-M", "27 + both scores"),
    (
        "Add molecular block to clinical inputs",
        "Clinical + cytogenetics",
        "All 27 baseline predictors",
    ),
    ("Add molecular block to age + IPSS-R", "Age + IPSS-R", "Age + IPSS-R + molecular"),
    ("Add raw inputs to age + IPSS-M", "Age + IPSS-M", "27 + IPSS-M"),
    (
        "Replace age + IPSS-M with raw predictors",
        "Age + IPSS-M",
        "All 27 baseline predictors",
    ),
    ("Remove age from raw predictors", "All 27 baseline predictors", "27 minus age"),
    (
        "Remove cytogenetics from raw predictors",
        "All 27 baseline predictors",
        "27 minus cytogenetics",
    ),
    (
        "Remove blood/marrow from raw predictors",
        "All 27 baseline predictors",
        "27 minus blood/marrow",
    ),
    ("Add age to molecular block", "Molecular only", "Age + molecular"),
    (
        "Add clinical inputs to age + molecular",
        "Age + molecular",
        "All 27 baseline predictors",
    ),
    (
        "Replace age + IPSS-R with clinical inputs",
        "Age + IPSS-R",
        "Clinical + cytogenetics",
    ),
    ("Add IPSS-R to age + IPSS-M", "Age + IPSS-M", "Age + both scores"),
]
BASE = ["IPSSM_SCORE", "AGE"]
OUTSIDE_SETS = {
    "IPSS-M only": ["IPSSM_SCORE"],
    "IPSS-M + age": BASE,
    "IPSS-M + age + extra blood counts": BASE + ["WBC", "ANC", "MONOCYTES"],
    "IPSS-M + age + TET2": BASE + ["TET2"],
    "IPSS-M + age + sex/disease origin": BASE
    + ["sex_male", "secondary_therapy_related"],
    "IPSS-M + all outside-score factors": BASE
    + ["WBC", "ANC", "MONOCYTES", "TET2", "sex_male", "secondary_therapy_related"],
}
OUTSIDE_CONTRASTS = [("IPSS-M only", "IPSS-M + age")] + [
    ("IPSS-M + age", s) for s in list(OUTSIDE_SETS)[2:]
]


def conditional_km(d, t):
    """Return eligible N, deaths, risk and log-log 95% limits over (t, t+12]."""
    z = d[d.OS_MONTHS > t]
    u, s, c = kaplan_meier_estimator(
        z.event.astype(bool), z.OS_MONTHS - t, conf_type="log-log"
    )
    i = u.searchsorted(12, side="right") - 1
    if i < 0:
        return (len(z), 0, 0.0, 0.0, 0.0)
    deaths = int((z.event.eq(1) & z.OS_MONTHS.le(t + 12)).sum())
    return (len(z), deaths, 1 - s[i], 1 - c[1, i], 1 - c[0, i])


def weights(train, test, visit, end):
    """Estimate censoring in training centres and weight test outcomes only."""
    g = CensoringDistributionEstimator().fit(
        Surv.from_arrays(train.event.astype(bool), train.OS_MONTHS - visit)
    )
    e = test.death.eq(1)
    alive = test.OS_MONTHS.gt(end)
    w = np.zeros(len(test))
    w[e] = 1 / g.predict_proba(test.loc[e, "OS_MONTHS"] - visit)
    w[alive] = 1 / g.predict_proba([end - visit])[0]
    if not np.isfinite(w).all():
        raise ValueError("Censoring weights are not finite; the horizon lacks support.")
    return w


def fast_auc(y, p, w):
    """Weighted pairwise AUC, giving half credit to tied predictions."""
    order = np.argsort(p, kind="stable")
    p = p[order]
    y = y[order]
    w = w[order]
    ends = np.r_[np.where(np.diff(p) != 0)[0], len(p) - 1]
    pos = np.diff(np.r_[0.0, np.cumsum(w * y)[ends]])
    neg = np.diff(np.r_[0.0, np.cumsum(w * (1 - y))[ends]])
    return np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (pos.sum() * neg.sum())


def model(name):
    """Build an unfitted estimator from the fixed analysis specification."""
    if name.startswith("linear"):
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=float(name.split("_")[-1]), max_iter=400),
        )
    return HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=int(name.split("_")[-1]),
        learning_rate=0.05,
        l2_regularization=3,
        min_samples_leaf=45,
        random_state=52,
        early_stopping=False,
    )


def fit(name, train, w, cols):
    """Fit only labelled/weighted training outcomes and their requested columns."""
    use = w > 0
    est = model(name)
    args = {
        (
            "logisticregression__sample_weight"
            if name.startswith("linear")
            else "sample_weight"
        ): w[use]
    }
    return est.fit(train.loc[use, cols], train.loc[use, "death"], **args)


def fit_cox(a, t):
    """Fit a score-only Cox model to residual survival times at landmark t."""
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        CoxPHSurvivalAnalysis(alpha=25, n_iter=120),
    )
    m.fit(a[["IPSSM_SCORE"]], Surv.from_arrays(a.event.astype(bool), a.OS_MONTHS - t))
    return m


def predict_cox(m, z, end, start=0):
    """Convert cumulative hazard to conditional mortality between start and end."""
    h = m[-1].cum_baseline_hazard_
    delta = h(end) - (h(start) if start else 0.0)
    return -np.expm1(-delta * np.exp(m.predict(z[["IPSSM_SCORE"]])))

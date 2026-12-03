"""Validate and link the challenge and IWG clinical releases in memory."""

from importlib.resources import files
from pathlib import Path
import hashlib
import zipfile

import numpy as np
import pandas as pd

from .models import GENES, LAB


def require_columns(frame, required, label):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def load_data(challenge_zip, targets, patient_file, sample_file):
    """Return linked records and aggregate flow counts; write no patient data.

    Time is taken from IWG OS_MONTHS (since sampling). Challenge survival years
    and status must agree with those fields after one-to-one linkage.
    """
    with zipfile.ZipFile(challenge_zip) as archive:
        clinical = pd.read_csv(archive.open("X_train/clinical_train.csv"))
        molecular = pd.read_csv(archive.open("X_train/molecular_train.csv"))
    target = pd.read_csv(targets)
    require_columns(clinical, ["ID", "CENTER"], "challenge clinical table")
    require_columns(molecular, ["ID", "GENE"], "challenge molecular table")
    require_columns(target, ["ID", "OS_YEARS", "OS_STATUS"], "challenge outcomes")
    if clinical.ID.duplicated().any() or target.ID.duplicated().any():
        raise ValueError("Challenge clinical and outcome identifiers must be unique.")
    if set(target.ID) != set(clinical.ID):
        raise ValueError("Challenge clinical and outcome identifiers do not match.")
    if not set(molecular.ID).issubset(set(clinical.ID)):
        raise ValueError(
            "Molecular records contain identifiers absent from clinical data."
        )
    target = target.dropna(subset=["OS_YEARS", "OS_STATUS"])
    target = target[target.OS_YEARS > 0].copy()
    if not target.OS_STATUS.isin([0, 1]).all():
        raise ValueError("OS_STATUS must be 0 (censored) or 1 (death).")
    if not np.isfinite(target.OS_YEARS).all():
        raise ValueError("Follow-up must be finite.")
    target = target.merge(clinical[["ID", "CENTER"]], on="ID", validate="one_to_one")
    folds = pd.read_csv(files("mds_landmark").joinpath("resources/centre_folds.csv"))
    target = target.merge(folds, on="CENTER", how="left", validate="many_to_one")
    if target.fold.isna().any():
        raise ValueError("A centre is missing from the fixed fold map.")
    target = target.rename(columns={"OS_YEARS": "time", "OS_STATUS": "event"})
    target["event"] = target.event.astype(int)
    target["fold"] = target.fold.astype(int)

    patients = pd.read_csv(patient_file, sep="\t", comment="#")
    samples = pd.read_csv(sample_file, sep="\t", comment="#")
    require_columns(patients, ["PATIENT_ID", "OS_MONTHS", "OS_STATUS"], "IWG patients")
    require_columns(samples, ["PATIENT_ID"], "IWG samples")
    data = patients.merge(samples, on="PATIENT_ID", validate="one_to_one")
    data["ID"] = "P" + data.PATIENT_ID.str.extract(r"(\d+)$")[0]
    data = data.merge(
        target[["ID", "CENTER", "time", "event", "fold"]],
        on="ID",
        validate="one_to_one",
    )
    if len(data) != len(target):
        raise ValueError("Not every usable challenge record links to one IWG record.")
    if not np.allclose(data.OS_MONTHS, data.time * 12, atol=0.001):
        raise ValueError("Follow-up disagrees between challenge and IWG releases.")
    if not np.array_equal(data.event, data.OS_STATUS.str.startswith("1:")):
        raise ValueError("Event status disagrees between challenge and IWG releases.")
    require_columns(
        data,
        [
            "AGE",
            "CYTO_IPSSR",
            "IPSSR_SCORE",
            "IPSSM_SCORE",
            "IPSSM",
            "WHO_2016",
            "SEX",
            "MDS_TYPE",
        ]
        + LAB,
        "linked data",
    )
    presence = pd.crosstab(molecular.ID, molecular.GENE).reindex(
        index=data.ID, columns=GENES, fill_value=0
    )
    for gene in GENES:
        data[gene] = (presence[gene].to_numpy() > 0).astype(float)
    data["gene_count"] = data.ID.map(molecular.groupby("ID").GENE.nunique()).fillna(0)
    data["no_variant_row"] = (~data.ID.isin(molecular.ID)).astype(float)
    data["cyto"] = data.CYTO_IPSSR.map(
        {"Very-Good": 0, "Good": 1, "Int": 2, "Poor": 3, "Very-Poor": 4}
    )
    if data.loc[data.CYTO_IPSSR.notna(), "cyto"].isna().any():
        raise ValueError("Unrecognized cytogenetic risk category.")
    if not set(data.SEX.dropna()).issubset({"Male", "Female"}):
        raise ValueError("Unexpected SEX labels.")
    if not set(data.MDS_TYPE.dropna()).issubset({"primary", "s_t_MDS"}):
        raise ValueError("Unexpected MDS_TYPE labels.")
    data["sex_male"] = data.SEX.map({"Male": 1.0, "Female": 0.0})
    data["secondary_therapy_related"] = data.MDS_TYPE.map(
        {"primary": 0.0, "s_t_MDS": 1.0}
    )
    complete = data.dropna(subset=["IPSSR_SCORE", "IPSSM_SCORE", "IPSSM"]).copy()
    if not complete.groupby("CENTER").fold.nunique().eq(1).all():
        raise ValueError("A centre occurs in multiple folds.")
    flow = {
        "source_records": len(clinical),
        "usable_records": len(data),
        "complete_scores": len(complete),
    }
    return complete, flow


def cohorts(data):
    """MDS is primary; the broader linked cohort is a sensitivity analysis."""
    return {
        "mds": data[data.WHO_2016.fillna("").str.startswith("MDS-")].copy(),
        "broader": data.copy(),
    }


def input_hashes(paths):
    """Record source identity without exporting file paths or clinical values."""
    hashes = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    return hashes

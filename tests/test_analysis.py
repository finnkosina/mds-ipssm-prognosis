"""Synthetic tests of linkage, censoring, endpoints and reproduction checks."""

import tempfile
from pathlib import Path
import unittest
import zipfile
import pandas as pd
from mds_landmark.data import load_data
from mds_landmark.models import LAB
import json
from mds_landmark.__main__ import verify
import numpy as np
from sklearn.metrics import roc_auc_score
from mds_landmark.analysis import risks
from mds_landmark.models import conditional_km, fast_auc, weights
from mds_landmark.models import FULL, FEATURE_SETS as SETS


class DataTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "X_train.zip"
        self.targets = self.root / "targets.csv"
        self.patients = self.root / "patients.txt"
        self.samples = self.root / "samples.txt"
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("X_train/clinical_train.csv", "ID,CENTER\nP1,CCH\nP2,CGM\n")
            z.writestr("X_train/molecular_train.csv", "ID,GENE\nP1,TP53\n")
        pd.DataFrame(
            {"ID": ["P1", "P2"], "OS_YEARS": [1.0, 3.0], "OS_STATUS": [1, 0]}
        ).to_csv(self.targets, index=False)
        self.patient_table = pd.DataFrame(
            {
                "PATIENT_ID": ["test-1", "test-2"],
                "OS_MONTHS": [12.0, 36.0],
                "OS_STATUS": ["1:DECEASED", "0:LIVING"],
            }
        )
        self.patient_table.to_csv(self.patients, sep="\t", index=False)
        sample_table = pd.DataFrame(
            {
                "PATIENT_ID": ["test-1", "test-2"],
                "AGE": [65, 72],
                "CYTO_IPSSR": ["Good", "Poor"],
                "IPSSR_SCORE": [2.0, 5.0],
                "IPSSM_SCORE": [-1.0, 1.0],
                "IPSSM": ["Low", "High"],
                "WHO_2016": ["MDS-EB1", "MDS-EB2"],
                "SEX": ["Female", "Male"],
                "MDS_TYPE": ["primary", "s_t_MDS"],
            }
        )
        for column in LAB:
            sample_table[column] = [1.0, 2.0]
        sample_table.to_csv(self.samples, sep="\t", index=False)

    def load(self):
        return load_data(self.archive, self.targets, self.patients, self.samples)

    def test_linkage_and_absent_variant_record_encoding(self):
        data, flow = self.load()
        self.assertEqual(
            flow, {"source_records": 2, "usable_records": 2, "complete_scores": 2}
        )
        self.assertEqual(data.TP53.tolist(), [1.0, 0.0])
        self.assertEqual(data.no_variant_row.tolist(), [0.0, 1.0])
        self.assertEqual(data.gene_count.tolist(), [1.0, 0.0])
        self.assertEqual(data.fold.tolist(), [4, 3])

    def test_disagreeing_outcomes_fail_before_analysis(self):
        self.patient_table.loc[0, "OS_STATUS"] = "0:LIVING"
        self.patient_table.to_csv(self.patients, sep="\t", index=False)
        with self.assertRaisesRegex(ValueError, "Event status disagrees"):
            self.load()

    def test_missing_link_is_not_silently_dropped(self):
        self.patient_table.iloc[:1].to_csv(self.patients, sep="\t", index=False)
        with self.assertRaisesRegex(ValueError, "Not every usable"):
            self.load()


class ReproductionTests(unittest.TestCase):

    def test_comparator_accepts_numeric_roundoff_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            actual, expected = (root / "actual.json", root / "expected.json")

            def write(path, value):
                frame = pd.DataFrame({"method": ["example"], "auc": [value]})
                path.write_text(
                    json.dumps(
                        {
                            "cohort": {"n": 10},
                            "tables": {"metrics": frame.to_dict(orient="split")},
                        }
                    )
                )

            write(expected, 0.7)
            write(actual, 0.7000000001)
            self.assertEqual(verify(actual, expected), 1)
            write(actual, 0.72)
            with self.assertRaisesRegex(ValueError, "Values differ"):
                verify(actual, expected)


class StatisticalTests(unittest.TestCase):

    def test_weighted_auc_handles_ties_and_zero_weight(self):
        outcome = np.array([0, 1, 0, 1, 1, 0])
        prediction = np.array([0.2, 0.2, 0.4, 0.9, 0.5, 0.9])
        weight = np.array([1.0, 2.0, 0.0, 1.5, 3.0, 4.0])
        self.assertAlmostEqual(
            fast_auc(outcome, prediction, weight),
            roc_auc_score(outcome, prediction, sample_weight=weight),
        )
        self.assertAlmostEqual(fast_auc(outcome, np.ones(6), weight), 0.5)

    def test_landmark_conditions_on_observed_survival(self):
        data = pd.DataFrame(
            {"OS_MONTHS": [6.0, 18.0, 30.0, 48.0], "event": [1, 0, 1, 0]}
        )
        np.testing.assert_allclose(risks(data), [0.25, 0.5])
        n, deaths, risk, _, _ = conditional_km(data, 24)
        self.assertEqual((n, deaths), (2, 1))
        self.assertAlmostEqual(risk, 0.5)

    def test_ipcw_uses_training_censoring_and_zeroes_early_censoring(self):
        train = pd.DataFrame(
            {"OS_MONTHS": [2.0, 6.0, 18.0, 24.0], "event": [0, 1, 0, 0]}
        )
        train["death"] = [0, 1, 0, 0]
        test = pd.DataFrame(
            {"OS_MONTHS": [1.0, 5.0, 13.0], "event": [0, 1, 0], "death": [0, 1, 0]}
        )
        np.testing.assert_allclose(weights(train, test, 0, 12), [0, 4 / 3, 4 / 3])
        later_train, later_test = (train.copy(), test.copy())
        later_train.OS_MONTHS += 24
        later_test.OS_MONTHS += 24
        np.testing.assert_allclose(
            weights(later_train, later_test, 24, 36), [0, 4 / 3, 4 / 3]
        )

    def test_predictors_exclude_identifiers_and_outcomes(self):
        forbidden = {
            "ID",
            "PATIENT_ID",
            "CENTER",
            "fold",
            "event",
            "death",
            "OS_MONTHS",
            "LFS_MONTHS",
        }
        self.assertEqual(len(FULL), 27)
        self.assertFalse({"IPSSM_SCORE", "IPSSR_SCORE"}.intersection(FULL))
        for name, columns in SETS.items():
            with self.subTest(configuration=name):
                self.assertEqual(len(columns), len(set(columns)))
                self.assertFalse(forbidden.intersection(columns))

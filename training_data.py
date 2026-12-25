"""Load the released spectra, rebuild features, and check the frozen splits."""
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neighborhood import FIXED, screen

DATA = Path(__file__).resolve().parent / "data"
PARTITIONS = {"P1": 20261017, "P2": 20261020, "P3": 20261023}


@dataclass
class Fold:
    partition: str
    outer: int
    inner: int
    train: np.ndarray
    evaluation: np.ndarray

    @property
    def key(self):
        outer = f"{PARTITIONS[self.partition]}_o{self.outer - 1}"
        return f"{outer}_i{self.inner - 1}" if self.inner else outer


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def load_folds(targets, truth):
    membership = defaultdict(lambda: defaultdict(list))
    for row in rows(DATA / "splits.csv"):
        part, outer, inner = row["partition"], int(row["outer_fold"]), int(row["inner_fold"])
        role = row["role"]
        if role not in ("train", "validation" if inner else "test"):
            raise ValueError("Unexpected split role.")
        membership[part, outer, inner][role].append(targets[row["target"]])
    expected = {(p, o, i) for p in PARTITIONS for o in range(1, 4) for i in range(3)}
    if membership.keys() != expected:
        raise ValueError("Expected three partitions with three outer and two inner folds.")
    folds = {}
    population = set(targets.values())
    for part in PARTITIONS:
        heldout = []
        for outer in range(1, 4):
            inner_valid = []
            pool = population
            for inner in range(3):
                roles = membership[part, outer, inner]
                # Preserve archived training order for model initialization and RNG draws.
                train, evaluation = roles["train"], roles["validation" if inner else "test"]
                tr_set, va_set = set(train), set(evaluation)
                if (not train or not evaluation or len(train) != len(tr_set) or
                        len(evaluation) != len(va_set) or tr_set & va_set or
                        not (tr_set | va_set) <= pool or len(set(truth[train])) != 11):
                    raise ValueError(f"Invalid fold membership: {part}, {outer}, {inner}")
                folds[part, outer, inner] = Fold(
                    part, outer, inner, np.asarray(train), np.asarray(evaluation))
                if inner:
                    inner_valid.extend(evaluation)
                else:
                    pool = tr_set
                    heldout.extend(evaluation)
            if sorted(inner_valid) != sorted(pool):
                raise ValueError("Inner evaluations must cover the outer training pool once.")
        if sorted(heldout) != sorted(population):
            raise ValueError("Outer evaluations must cover all targets once per partition.")
    return folds


@dataclass
class Inputs:
    halo: np.ndarray
    targets: list
    classes: list
    truth: np.ndarray
    folds: dict
    fixed: dict
    means: np.ndarray
    choices: np.ndarray
    ssftt_fixed_draw_sizes: np.ndarray
    dsformer_geometry_draw_sizes: np.ndarray


def load_inputs():
    target_rows = rows(DATA / "targets.csv")
    targets = [r["target"] for r in target_rows]
    classes = [r["class_id"] for r in rows(DATA / "species.csv")]
    if targets != [f"T{i:03d}" for i in range(1, 182)] or len(set(classes)) != 11:
        raise ValueError("Unexpected target or class index.")
    truth = np.asarray([classes.index(row["class_id"]) for row in target_rows])
    indexed = {target: i for i, target in enumerate(targets)}
    folds = load_folds(indexed, truth)
    with np.load(DATA / "spectra.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"halo", "ssftt_fixed_draw_sizes", "dsformer_geometry_draw_sizes"}:
            raise ValueError("Unexpected spectral archive fields.")
        halo = archive["halo"]
        ssftt_sizes = archive["ssftt_fixed_draw_sizes"]
        dsformer_sizes = archive["dsformer_geometry_draw_sizes"]
    if halo.shape != (181, 19, 19, 224) or halo.dtype != np.float32:
        raise ValueError("Expected 181 float32 spectral neighborhoods covering all 224 bands.")
    for sizes in (ssftt_sizes, dsformer_sizes):
        if sizes.shape != (181,) or sizes.dtype != np.uint8 or not ((sizes > 0) & (sizes <= 64)).all():
            raise ValueError("Invalid fixed-training RNG draw sizes.")

    offsets = {}
    for row in rows(DATA / "search.csv"):
        dy, dx = int(row["row_offset"]), int(row["col_offset"])
        key = (indexed[row["target"]], dy + 5, dx + 5)
        if key in offsets or not (-5 <= dy <= 4 and -5 <= dx <= 4):
            raise ValueError("Invalid archived candidate offset.")
        offsets[key] = float(row["sam_rad"]), int(row["retained"])
    if len(offsets) != 18100:
        raise ValueError("Expected 100 evaluated offsets per target.")

    means = np.full((181, 100, 224), np.nan, dtype=np.float32)
    choices = np.full((181, 49), -1, dtype=np.int64)
    for i, window in enumerate(halo):
        codes, angles, pool_means = screen(window)
        choices[i, :len(codes)] = codes
        means[i, codes] = pool_means
        archived = np.asarray([offsets[i, r, c] for r in range(10) for c in range(10)])
        np.testing.assert_array_equal(np.flatnonzero(archived[:, 1]), np.sort(codes))
        np.testing.assert_allclose(angles, archived[:, 0], atol=1e-6, rtol=0)
    counts = (choices >= 0).sum(1)
    if (counts.sum(), counts.min(), counts.max()) != (8634, 23, 49):
        raise ValueError("Unexpected shared candidate pool.")
    fixed = {
        "center": halo[:, 10, 10],
        "median": np.median(halo[:, 5:15, 5:15], axis=(1, 2)),
        "mean": means[:, FIXED],
    }
    return Inputs(halo, targets, classes, truth, folds, fixed, means, choices,
                  ssftt_sizes, dsformer_sizes)

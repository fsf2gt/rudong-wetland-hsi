"""Train the paper's target-pixel classifiers from the released spectra."""
import argparse
import csv
from functools import lru_cache
import json
import os
from pathlib import Path

# Apply the original numerical settings before importing NumPy or PyTorch.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

from fetch_models import DEFAULT_DIR, MODEL_FILES, model_file
from training_data import DATA, PARTITIONS, load_inputs, rows
from training_models import (
    CLASSICAL, CONDITIONS, PATCH, SEEDS, candidates, classical_predict,
    macro_f1, patch_predictions, project, shallow_predictions,
)

FIELDS = ("model", "condition", "partition", "outer_fold", "seed", "target", "predicted")


def select(model, choices, inner, fit, truth):
    # Each seed's score pools the two inner held-out sets. Tie breaks follow the paper.
    seeds = (0,) if model in CLASSICAL else SEEDS
    scores = [[] for _ in choices]
    labels = np.concatenate([truth[fold.evaluation] for fold in inner])
    for seed in seeds:
        predictions = [fit(fold, choices, seed) for fold in inner]
        for i, by_fold in enumerate(zip(*predictions, strict=True)):
            scores[i].append(macro_f1(labels, np.concatenate(by_fold)))
    best = min(range(len(choices)), key=lambda i: (
        -np.mean(scores[i]), choices[i].get("steps", 0), i))
    return choices[best]


def configure_torch(device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the documented CUDA build or --device cpu.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    return torch


def run(args, data):
    params = json.loads((DATA / "parameters.json").read_text(encoding="utf-8"))
    published = json.loads((DATA / "selected.json").read_text(encoding="utf-8"))
    references = {tuple(row[k] for k in FIELDS[:-1]): row["predicted"]
                  for row in rows(DATA / "predictions.csv")}
    models = list(dict.fromkeys(args.model or CONDITIONS))
    for model in models:
        for name in MODEL_FILES.get(model, ()):
            model_file(args.models_dir, name)
    torch = configure_torch(args.device) if any(m not in CLASSICAL for m in models) else None
    cases = [fold for key, fold in data.folds.items() if not fold.inner
             and (args.partition is None or key[0] == args.partition)
             and (args.fold is None or key[1] == args.fold)]
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {}
    selections = {}
    with (args.output / "predictions.csv").open("x", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(FIELDS)
        for outer in cases:
            case_key = f"{outer.partition}_fold{outer.outer}"
            inner = [data.folds[outer.partition, outer.outer, i] for i in (1, 2)]
            case_selections = {}
            selections[case_key] = case_selections

            @lru_cache(maxsize=6)
            def projection(inner_index, dsformer):
                fold = data.folds[outer.partition, outer.outer, inner_index]
                return project(data.halo, fold.train, dsformer)

            for model in models:
                config = params[model]
                settings = candidates(model, config)
                seeds = (0,) if model in ("LR", "SVC") else (
                    (config["random_forest_fixed"]["random_state"],) if model == "RF" else SEEDS)
                for arm in CONDITIONS[model]:
                    key = model if model in PATCH else f"{model}_{arm}"

                    def fit(fold, options, seed):
                        if model in CLASSICAL:
                            return [classical_predict(data, fold, model, arm, config, setting)
                                    for setting in options]
                        steps_by_rate = {}
                        for option in options:
                            steps_by_rate.setdefault(option["lr"], []).append(option["steps"])
                        predictions = {}
                        for rate, steps in steps_by_rate.items():
                            if model == "Shallow":
                                predictions[rate] = shallow_predictions(
                                    torch, args.device, data, fold, arm, rate, steps, seed)
                            else:
                                predictions[rate] = patch_predictions(
                                    torch, args.device, data, fold, model, arm, config,
                                    args.models_dir, projection(fold.inner, model == "DSFormer"),
                                    rate, steps, seed)
                        return [predictions[o["lr"]][o["steps"]] for o in options]

                    if key not in case_selections:
                        chosen = (select(model, settings, inner, fit, data.truth)
                                  if args.selection == "nested" else published[case_key][key])
                        case_selections[key] = chosen
                    count = 0
                    for seed in seeds:
                        if args.seed is not None and model not in CLASSICAL and seed != args.seed:
                            continue
                        prediction, = fit(outer, [case_selections[key]], seed)
                        for target, label in zip(outer.evaluation, prediction, strict=True):
                            row = (model, arm, outer.partition, str(outer.outer), str(seed), data.targets[target])
                            predicted = data.classes[label]
                            count += predicted == references[row]
                            writer.writerow((*row, predicted))
                    sink.flush()
                    result = counts.setdefault(f"{model}/{arm}", {"matching": 0, "total": 0})
                    total = len(outer.evaluation) * (len(seeds) if args.seed is None or model in CLASSICAL else 1)
                    result["matching"] += int(count)
                    result["total"] += total
                    print(f"{case_key} {model}/{arm} matched {count}/{total} archived predictions.", flush=True)
            projection.cache_clear()
    (args.output / "selected.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    (args.output / "comparison.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="Check inputs and splits without fitting.")
    parser.add_argument("--model", choices=CONDITIONS, action="append", help="Repeat to select several models.")
    parser.add_argument("--partition", choices=PARTITIONS, help="Restrict training to one partition.")
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), help="Restrict training to one outer fold.")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Restrict outer neural fits to one seed.")
    parser.add_argument("--selection", choices=("published", "nested"), default="published",
                        help="Use the published settings or rerun inner-fold selection.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path, help="New directory for refitted predictions and comparison.")
    args = parser.parse_args()
    if not args.check_data and args.output is None:
        parser.error("--output is required for training")
    data = load_inputs()
    print("Verified 181 targets, 224 bands, 27 splits and 8,634 retained candidates.", flush=True)
    if not args.check_data:
        run(args, data)


if __name__ == "__main__":
    main()

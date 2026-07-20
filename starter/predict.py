"""Run a saved EOT model over a data_dir and write p_eot predictions.

Uses the same causal feature-construction logic as train_v2.py (shared via
dataset.py), so it works on labeled folders (labels.csv has real "label"
values) or unlabeled ones (label column missing/blank) alike.

    python predict.py --data_dir eot_data/english --model model.joblib --out predictions.csv
"""
import argparse
import csv

import joblib

from dataset import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default="model_final.joblib")
    args = ap.parse_args()

    saved = joblib.load(args.model)
    model = saved["model"]

    X, y, groups, keys, names, rows = build_dataset(args.data_dir)
    p = model.predict_proba(X)[:, 1]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (turn_id, pause_index), p_eot in zip(keys, p):
            w.writerow([turn_id, pause_index, f"{p_eot:.4f}"])

    print(f"wrote {len(keys)} predictions -> {args.out}")


if __name__ == "__main__":
    main()

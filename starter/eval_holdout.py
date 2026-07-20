"""Held-out-turn evaluation split for the (possibly pooled) EOT dataset.

Splits turns with GroupShuffleSplit (same approach as the original train.py
skeleton, so no turn's pauses appear in both sides), fits the
LogisticRegression+StandardScaler pipeline from train_v2.py on the TRAIN
turns only, and predicts on the HELD-OUT turns only. Writes both:
  - a predictions CSV (turn_id,pause_index,p_eot)
  - a labels.csv-style CSV for just the held-out rows, so score.py can be
    pointed at it directly.

    python eval_holdout.py --data_dir eot_data/english eot_data/hindi
"""
import argparse
import csv
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, nargs="+")
    ap.add_argument("--test_size", type=float, default=0.25)
    ap.add_argument("--out", default="holdout_preds.csv")
    ap.add_argument("--out_labels", default="holdout_labels.csv")
    args = ap.parse_args()

    X, y, groups, keys, names, rows = build_dataset(args.data_dir)
    assert None not in y, "labels.csv is missing labels needed for evaluation"
    y = np.array(y)

    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=0)
    tr, te = next(gss.split(X, y, groups))

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    pipe.fit(X[tr], y[tr])
    p = pipe.predict_proba(X[te])[:, 1]

    # multiple pooled dirs -> pool_dataset prefixed turn_id (e.g.
    # "english::turn_001"); use rows[i]["orig_turn_id"] to write the
    # ORIGINAL, unprefixed turn_id back out so it matches labels.csv.
    multi = len(args.data_dir) > 1

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for i, p_eot in zip(te, p):
            r = rows[i]
            w.writerow([r["orig_turn_id"], r["pause_index"], f"{p_eot:.4f}"])

    # audio_file paths: when pooling multiple dirs, prefix with each row's
    # source dir name (e.g. "english/audio/en__000.wav") so a single shared
    # parent directory can resolve every held-out file; with one data_dir,
    # leave audio_file untouched (it already matches that dir's labels.csv).
    if multi:
        common_parent = os.path.commonpath([os.path.normpath(d) for d in args.data_dir])
    else:
        common_parent = args.data_dir[0]

    with open(args.out_labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "audio_file", "pause_index", "pause_start",
                     "pause_end", "label"])
        for i in te:
            r = rows[i]
            if multi:
                audio_file = os.path.join(
                    os.path.basename(os.path.normpath(r["data_dir"])), r["audio_file"])
            else:
                audio_file = r["audio_file"]
            w.writerow([r["orig_turn_id"], audio_file, r["pause_index"],
                        r["pause_start"], r["pause_end"], r["label"]])

    n_turns_tr, n_turns_te = len(set(groups[tr])), len(set(groups[te]))
    print(f"train: {n_turns_tr} turns, {len(tr)} pauses")
    print(f"held out: {n_turns_te} turns, {len(te)} pauses")
    print(f"wrote predictions     -> {args.out}")
    print(f"wrote held-out labels -> {args.out_labels}")
    print()
    print("score.py always reads <data_dir>/labels.csv, so first put the held-out")
    print(f"labels file there under that exact name, e.g.:")
    print(f"    cp {args.out_labels} {os.path.join(common_parent, 'labels.csv')}")
    if multi:
        print(f"({common_parent!r} is the shared parent dir of: {', '.join(args.data_dir)} -- "
              f"audio_file paths in {args.out_labels} are written relative to it, e.g. "
              f"'english/audio/...'. If that overwrites a real labels.csv you care about, "
              f"copy it to a scratch dir instead and adjust the path below.)")
    print("then run:")
    print(f"    python score.py --data_dir {common_parent} --pred {args.out}")


if __name__ == "__main__":
    main()

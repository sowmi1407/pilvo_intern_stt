"""Look at the worst errors from an eval_holdout.py run, features and all.

Merges holdout_preds.csv with holdout_labels.csv on (turn_id, pause_index),
recomputes each row's causal feature vector via dataset.py's build_dataset
(same prior_pauses construction it uses for training), and prints the worst
false-positive risks (label=hold, highest p_eot) and worst missed endings
(label=eot, lowest p_eot) with every feature value alongside them.

    python inspect_errors.py --data_dir eot_data
    (or wherever holdout_labels.csv's audio_file paths are relative to --
    the same --data_dir eval_holdout.py told you to pass to score.py)
"""
import argparse
import csv
import os

from dataset import build_dataset


def load_preds(path):
    preds = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            preds[(r["turn_id"], int(r["pause_index"]))] = float(r["p_eot"])
    return preds


def print_block(rank, entry, names):
    print(f"#{rank}  turn_id={entry['turn_id']}  pause_index={entry['pause_index']}  "
          f"p_eot={entry['p_eot']:.4f}  label={entry['label']}")
    for name, val in zip(names, entry["feats"]):
        print(f"    {name:28s} {val: .4f}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="holdout_preds.csv")
    ap.add_argument("--labels", default="holdout_labels.csv")
    ap.add_argument("--data_dir", required=True,
                     help="base dir that holdout_labels.csv's audio_file paths "
                          "are relative to (same one you'd pass to score.py)")
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()

    preds = load_preds(args.preds)

    # reuse build_dataset wholesale: passing an absolute path as labels_file
    # makes its internal os.path.join(data_dir, labels_file) resolve to that
    # absolute path directly, so we get the exact same causal feature
    # construction dataset.py uses for training, over just the holdout rows.
    X, y, groups, keys, names, rows = build_dataset(
        args.data_dir, labels_file=os.path.abspath(args.labels))

    entries = []
    for i, (turn_id, pause_index) in enumerate(keys):
        key = (turn_id, int(pause_index))
        if key not in preds:
            raise SystemExit(f"missing prediction for {key} in {args.preds}")
        entries.append({
            "turn_id": turn_id,
            "pause_index": pause_index,
            "p_eot": preds[key],
            "label": rows[i]["label"],
            "feats": X[i],
        })

    false_pos_risks = sorted(
        (e for e in entries if e["label"] == "hold"),
        key=lambda e: -e["p_eot"])[:args.top_n]
    missed_endings = sorted(
        (e for e in entries if e["label"] == "eot"),
        key=lambda e: e["p_eot"])[:args.top_n]

    print(f"loaded {len(entries)} held-out pauses, {X.shape[1]} features each\n")

    print("=" * 70)
    print(f"WORST FALSE-POSITIVE RISKS: label=hold, highest p_eot (top {args.top_n})")
    print("=" * 70)
    for rank, e in enumerate(false_pos_risks, 1):
        print_block(rank, e, names)

    print("=" * 70)
    print(f"WORST MISSED ENDINGS: label=eot, lowest p_eot (top {args.top_n})")
    print("=" * 70)
    for rank, e in enumerate(missed_endings, 1):
        print_block(rank, e, names)


if __name__ == "__main__":
    main()

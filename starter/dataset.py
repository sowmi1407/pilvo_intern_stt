"""Shared dataset construction for train_v2.py and predict.py.

Builds the (turn_id, pause_index)-ordered feature matrix used by both
training and inference: for each pause, prior_pauses only ever contains
pauses earlier in the same turn, per our causality rule.
"""
import csv
import os

import numpy as np

from feature_engineering import extract_features
from features import load_wav


def _load_turns(data_dir, labels_file, prefix):
    """Read one data_dir's labels.csv into {turn_id: sorted rows}.

    turn_id is disambiguated with `prefix` (e.g. "english::turn_001") when
    pooling multiple data_dirs, so identically-named turns from different
    dirs never collide.
    """
    rows = list(csv.DictReader(open(os.path.join(data_dir, labels_file))))
    turns = {}
    for r in rows:
        turn_id = f"{prefix}::{r['turn_id']}" if prefix else r["turn_id"]
        turns.setdefault(turn_id, []).append(r)
    for turn_rows in turns.values():
        turn_rows.sort(key=lambda r: int(r["pause_index"]))
    return turns


def build_dataset(data_dirs, labels_file="labels.csv"):
    """Build a causal feature dataset from one data_dir or a list of them.

    When multiple data_dirs are given, their pauses are pooled into a single
    dataset and turn_id is prefixed with the directory's name (e.g.
    "english::turn_001" vs "hindi::turn_001") so same-named turns from
    different dirs/languages never collide -- this keeps GroupKFold (grouped
    on turn_id in train_v2.py) from splitting one turn across folds or
    conflating it with an unrelated turn that happens to share a name.

    With a single data_dir, turn_id is left as-is (unprefixed), which keeps
    predict.py's output keys matching the original labels.csv exactly.

    Returns (X, y, groups, keys, feature_names, rows). y[i] is 0/1 when a
    non-empty "label" column ("eot"/"hold") was present for that row, else
    None -- training needs real labels; prediction can ignore y, so this
    also works on unlabeled data_dirs.

    `rows` is a list, parallel to X/y/groups/keys, of the original row info
    (source data_dir, unprefixed turn_id, audio_file, pause_index,
    pause_start, pause_end, label) -- carried through so callers that need
    to reconstruct a labels.csv-style file for a subset (e.g. eval_holdout.py)
    don't have to re-derive it or re-parse the CSVs themselves.
    """
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    prefix_turns = len(data_dirs) > 1

    cache = {}
    X, y, groups, keys, names, rows = [], [], [], [], None, []
    for data_dir in data_dirs:
        prefix = os.path.basename(os.path.normpath(data_dir)) if prefix_turns else None
        turns = _load_turns(data_dir, labels_file, prefix)

        for turn_id, turn_rows in turns.items():
            prior_pauses = []
            for r in turn_rows:
                path = os.path.join(data_dir, r["audio_file"])
                if path not in cache:
                    cache[path] = load_wav(path)
                x, sr = cache[path]

                pause_start = float(r["pause_start"])
                feats, names = extract_features(x, sr, pause_start, list(prior_pauses))

                X.append(feats)
                label = r.get("label")
                y.append(1 if label == "eot" else 0 if label == "hold" else None)
                groups.append(turn_id)
                keys.append((turn_id, r["pause_index"]))
                rows.append({
                    "data_dir": data_dir,
                    "orig_turn_id": r["turn_id"],
                    "audio_file": r["audio_file"],
                    "pause_index": r["pause_index"],
                    "pause_start": r["pause_start"],
                    "pause_end": r["pause_end"],
                    "label": label,
                })

                # this pause is now legal "past" info for later pauses in the turn
                prior_pauses.append({
                    "pause_start": pause_start,
                    "pause_end": float(r["pause_end"]),
                })

    return np.array(X), y, np.array(groups), keys, names, rows

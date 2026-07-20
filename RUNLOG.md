# RUNLOG — End-of-Turn Detection

Each entry: hypothesis, what changed, score, conclusion.

## 1. Baseline (silence-only, p_eot=1.0 for everything)
- Command: `python baseline.py --data_dir eot_data/english --out base.csv` → `score.py`
- Result: mean response delay ≈ 1600 ms (reference baseline given in the assignment)
- Conclusion: no separation between hold/eot possible with constant scores; this is the number to beat.

## 2. First real model — prosodic features (15 features), English only
- Hypothesis: pitch trend, energy trend, final-syllable lengthening, and turn context
  (pause_index, prior pause durations) can distinguish true turn-ends from mid-thought
  pauses better than silence duration alone.
- Changed: implemented `extract_features()` with 4 feature groups (pitch shape, energy
  dynamics, final-segment lengthening, turn context), all computed causally
  (audio truncated to `[0, pause_start]` before any computation; prior-pause durations
  used only from pauses that had already resolved in the same turn).
- Trained LogisticRegression vs HistGradientBoostingClassifier, 5-fold GroupKFold CV
  (grouped by turn_id).
- Result (English only, in-sample via predict.py+score.py): AUC 0.720, mean delay 1252 ms.
- CV AUC (honest, out-of-fold): logreg 0.6486, gbm 0.6006 — logreg won.
- Conclusion: real improvement over baseline; GBM underperforms logreg at this sample
  size (248 pauses), consistent with GBM needing more data to avoid overfitting.

## 3. Cross-lingual check — English-trained model tested on Hindi
- Hypothesis: since the hidden test set is mostly Hindi, need to check the English-only
  model transfers before committing to it.
- Result: AUC dropped to 0.596, but latency reported as 850 ms at an extreme operating
  point (threshold=0.05).
- Conclusion: the latency number is likely a fragile artifact of an extreme threshold,
  not genuine strong performance — the AUC drop (0.72→0.60) is the honest signal that
  the model does not transfer well to Hindi as-is. This motivated pooling.

## 4. Pooled training (English + Hindi combined, 496 pauses)
- Hypothesis: pooling gives the model more data and shared cross-lingual prosodic
  patterns, rather than overfitting to one language's absolute acoustic ranges.
- Changed: extended dataset loader to accept multiple data_dirs, prefixing turn_id by
  language to avoid collisions in GroupKFold.
- Result: pooled CV AUC 0.6557 (logreg) vs 0.6545 (gbm) — logreg still won, but GBM
  nearly caught up with more data, as expected.
- Conclusion: pooling did not hurt performance and is the right choice over
  language-routing, since it avoids splitting an already-small dataset and shares
  genuinely cross-lingual prosodic signal (pitch decline, final lengthening).

## 5. Honest held-out evaluation (train/test split by turn_id, 150/50 turns)
- Hypothesis: all previous score.py numbers were in-sample (model evaluated on data it
  was trained on) and therefore optimistic. Needed a genuine train/held-out split to
  get a trustworthy estimate.
- Result: AUC 0.680, mean delay 1320 ms — this is the first fully honest number in this
  project, and the one to trust as representative of hidden-test performance.
- Conclusion: real, defensible improvement over the 1600 ms baseline (~17.5% reduction),
  achieved without overfitting to visible data.

## 6. Error analysis — worst false-positives and worst missed-endings (held-out set)
- Method: inspected the 10 worst hold-pauses scored too high and 10 worst eot-pauses
  scored too low, alongside their full feature vectors (no audio playback — inspected
  numerically, in a public setting).
- Findings:
  a) Pauses early in a turn (low `time_so_far`, pause_index 0–2) are disproportionately
     represented in both error groups — turn-relative normalization features are noisy
     when there isn't much prior audio to normalize against.
  b) `last_voiced_run_len`/`ratio` were 0.0 in every one of the 10 worst missed-endings,
     but large (and wrong) in some false-positive cases — suggesting many true endings
     fade into unvoiced sound before the pause rather than ending on a sustained voiced
     tail, while the feature can also fire on sustained mid-sentence sounds.
  c) A self-inclusion bug was found in `last_voiced_run_ratio` (trailing run counted in
     its own mean) — fixed.

## 7. Fix: last_voiced_run_ratio self-inclusion bug
- Changed: excluded the trailing run itself when computing the mean run length used
  as the ratio's denominator.
- Conclusion: correctness fix, cheap, addresses a clear outlier case
  (e.g. a ratio of 3.35 seen pre-fix).

## 8. Pitch tracker swap — autocorrelation → librosa.pyin
- Hypothesis: the simple autocorrelation F0 tracker was producing octave-jump noise in
  short windows, degrading all 5 F0-derived features (a third of the feature set).
- Result: AUC 0.680→0.690, delay 1320→1327 ms on the same held-out split — no
  meaningful change (within noise for 131 held-out pauses).
- Conclusion: pitch tracker quality was NOT the binding constraint. Kept pyin anyway
  since it's more principled and not worse, despite being ~3-8x slower per call.

## 9. New feature — trailing_unvoiced_frames / trailing_unvoiced_ratio
- Hypothesis: many true endings fade into unvoiced sound before the pause (per finding
  6b) — a feature measuring how much trailing unvoiced/silent content already exists
  before the pause might capture this better than raw voiced-run length.
- Result: AUC 0.690 (unchanged), delay 1327→1328 ms — no meaningful change.
- Conclusion: second feature hypothesis in a row that tested flat. Suggests remaining
  error is not primarily a missing-signal problem in the voicing/pitch domain.

## 10. Early-pause normalization fix + GBM hyperparameter tuning (combined pass)
- Hypothesis A: turn-relative normalization (median F0/energy, mean voiced-run length)
  is unstable with little turn history; blending with a fixed global fallback,
  confidence-weighted by `time_so_far` (ramping 0→1 over 5s), should stabilize early
  pauses specifically (the one error pattern with direct evidence from step 6).
- Hypothesis B: HistGradientBoostingClassifier defaults are too flexible for ~500
  samples; a shallower, more regularized config (max_depth=3, max_iter=150,
  learning_rate=0.05, min_samples_leaf=15, l2_regularization=1.0, max_leaf_nodes=15)
  should reduce overfitting.
- Changed: both applied together in the same pass, due to time constraints — causal
  attribution between them is NOT separated in this result.
- Result (pooled CV AUC): logreg 0.6473, gbm 0.6539 — gbm edges ahead for the first
  time on CV.
- Result (honest held-out, logreg only — eval_holdout.py always uses logreg,
  confirmed by inspecting its source): AUC 0.695, mean delay 1264 ms.
- Conclusion: best verified number of the project. GBM's CV AUC is slightly higher but
  was never checked on the same held-out split (eval_holdout.py doesn't support it),
  so it is NOT used as the reported number — shipping logreg since it's the model we
  can actually stand behind end-to-end.

## Final model
- LogisticRegression + StandardScaler, trained via train_v2.py --force_model logreg
  on all pooled English+Hindi data, saved as model_final.joblib.
- Expected CV AUC: 0.6473 (reproducing the number from run 10's pooled training,
  same data/features/code path).
- Best honest held-out result achieved during development: AUC 0.695, mean delay
  1264 ms (vs. 1600 ms baseline — a ~21% reduction).
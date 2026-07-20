# NOTES

**Signal used:** prosodic/para-linguistic cues computed causally (audio strictly
before each pause): pitch (F0) trend and final value relative to the turn's own
running median, energy decay trend and final level relative to the turn's own
median, final-voiced-run length and trailing-unvoiced-content ratio (distinguishing
fading-into-silence from a sustained voiced tail), and turn-context features
(pause index, prior pause durations, speech-to-pause ratio so far). Turn-relative
stats are confidence-blended with fixed global fallbacks when little turn history
exists, to stabilize early-turn pauses.

**Where it still fails:** error analysis showed pauses early in a turn (little
`time_so_far`) are disproportionately misclassified in both directions — there
isn't enough turn history yet to normalize pitch/energy meaningfully. Pitch-tracker
quality (tested via librosa.pyin) and trailing-unvoiced signal were both tested as
separate hypotheses and neither moved the score meaningfully, suggesting the current
plateau (~1260-1330ms) is not primarily a missing-acoustic-feature problem — more
likely a combination of genuine acoustic ambiguity in short pre-pause windows and
the ~500-sample dataset size limiting how much further engineered features alone
can help.

**With one more day:** would add a properly separated (not combined-in-one-pass)
evaluation of the GBM hyperparameter tuning against the same held-out split as
logreg, to make an honest apples-to-apples model choice rather than shipping logreg
by default; would extend the early-pause confidence-blending fallback constants
from rough estimates to values tuned against the actual data distribution; and
would investigate whether a lightweight semantic/ASR-based completeness signal
(outside this assignment's audio-only constraint) is the more promising direction
once purely acoustic features plateau.

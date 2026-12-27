"""Every number goodnight judges with, in one place, with the evidence it was set from.

Calibrated 2026-12-19 with tools/calibrate.py over tests/scripts/healthy_* (12 scripts),
tests/scripts/broken_* (13) and tools/calibration_extra/* (9 healthy, written to sit near each
threshold: SGD with a small LR, two classes, a denoising autoencoder, a constant bias column, a CNN
with BatchNorm at batch 32, a tiny MLP without workers, heavy dropout, a VAE log-variance clamp,
ReLU6/Hardtanh). Re-run the tool after changing any check; the healthy maximum must stay below each
threshold and the broken minimum above it.
"""

# Initial loss: cross-entropy over C classes at initialization should be about ln C. Only a loss far
# ABOVE ln C is reported (a lower one means pretrained weights).
# Evidence (first loss / ln C): healthy max 1.25 (cnn_bn32, excess 0.17); broken_init_logits 8.26
# (excess 16.7).
INITIAL_LOSS_RATIO = 1.5
INITIAL_LOSS_MIN_EXCESS = 1.0

# Loader bottleneck: share of the step interval spent waiting in DataLoader.__next__ after warm-up,
# and an absolute floor so tiny CPU models with in-memory data are not reported.
# Evidence (mean wait per step): healthy max 0.0005 s (healthy_masked_attention), tiny_mlp_workers0
# 0.0001 s; broken_slow_loader 0.166 s at a share well above 0.5.
LOADER_SHARE = 0.5
LOADER_MIN_WAIT_S = 0.02
LOADER_SKIP_FIRST = 5

# Constant input channel: only channels that are always exactly 0 (never filled in) are reported;
# constant non-zero channels are often deliberate (bias_feature_regression's column of ones, RGBA alpha).
# Evidence: broken_zero_channel 1 zero channel in 1600 samples; no healthy script has a zero channel.
CONSTANT_MIN_SAMPLES = 256

# Leak: R^2 of a closed-form linear map from one input channel alone to the target: only an exact
# (affine) copy of the target is reported. Near-copies are healthy: a denoising autoencoder (0.9899),
# a persistence forecaster whose last lag predicts the next value (0.9991..0.9998).
# Evidence: healthy max 0.9998 (healthy_r_forecast); broken_leak_channel 1 - 1e-12 or closer.
LEAK_R2 = 1 - 1e-6
LEAK_MIN_ELEMENTS = 100

# Train vs eval: relative difference of outputs on the same batch, dropout off in both, reported only
# for BatchNorm models trained on tiny batches. Early in training running statistics lag the weights
# in healthy models too: cnn_bn32 (batch 32) 0.39 against broken_bn_tiny_batch (batch 2) 0.40, so the
# difference alone cannot separate them; the batch size does.
# Evidence: healthy max 0.39 (cnn_bn32, batch 32), healthy_bn_dropout 0.028; broken_bn_tiny_batch 0.40.
TRAIN_EVAL_REL_DIFF = 0.2
TRAIN_EVAL_MAX_BATCH = 4

# Data tail: samples read at random indices plus the last 8, within a time cap.
TAIL_SAMPLES = 64
TAIL_SECONDS = 30

# Clamp: share of a clamp's input elements outside its bounds (their gradient is zero), over the
# sampled steps, per call site.
# Evidence: healthy max 0.23 (relu6_net's Hardtanh), vae_logvar_clamp 0.00; broken_clamp_grad and
# broken_clamp_compiled 1.00.
CLAMP_SATURATION = 0.9
CLAMP_SAMPLE_STEPS = (1, 10, 30)

# Short epoch: every DataLoader cut to a few batches, stopped when the training loader starts its
# third epoch (two epochs of epoch-end code ran) or after a step cap.
SHORT_EPOCH_BATCHES = 3
SHORT_EPOCH_EPOCHS = 2
SHORT_EPOCH_MAX_STEPS = 40
# A saved dict of tensors is compared with a model when it holds at least this share of its keys.
CKPT_MATCH_MIN_OVERLAP = 0.5

# Overfit one batch: the first batch repeated; the loss (mean of the last 5) must fall to this share
# of its start (mean of the first 3). Inconclusive while the LR is still rising (warmup).
# Evidence (end / start after 200 steps): healthy max 0.72 (sgd_small_lr), healthy_bn_dropout 0.61;
# broken_cannot_overfit 0.94, broken_clamp_grad 1.00.
OVERFIT_STEPS = 200
OVERFIT_FRACTION = 0.85
OVERFIT_MIN_STEPS = 20

# Schedule: a scheduler whose length is unknown is stepped this many times to find its peak.
SCHED_HORIZON = 200_000

# Memory slope: fitted from step MEM_SKIP_STEPS on (first steps allocate optimizer state, workers,
# caches). Judged only with a good linear fit and a real growth over the window.
# Calibrated 2026-12-19: healthy max growth 30.1 MB at R^2 0.45 (cnn_cached_dataset: a cache filled in
# its first epoch), healthy max R^2 0.995 at 0.14 MB; broken min 156 MB at R^2 0.9998 (broken_memory_leak).
MEM_SKIP_STEPS = 10
MEM_FIT_R2 = 0.9
MEM_MIN_GROWTH = 32 * 2**20
MEM_WARN_HOURS = 12  # total unknown: warn when memory runs out sooner than this

# GradScaler: the scale halves on every overflow; early halvings are its normal calibration, and a scale
# that grows back as often as it halves is not falling. Calibrated 2026-12-19: healthy max 0 drops after
# step 10 (healthy_amp_settles, amp_scaler_oscillates); broken min 11 (broken_scaler_falling).
SCALER_SKIP_STEPS = 10
SCALER_MIN_DROPS = 3
SCALER_MIN_SCALE = 1.0

# float16 activations: max |value| on the sampled steps against the largest float16. Calibrated
# 2026-12-19: no healthy script produces float16 on CPU; broken min 27584 (broken_fp16_activation), so
# FP16_NEAR stays at the design value (a quarter of the range, two halvings of headroom).
FP16_LIMIT = 65504
FP16_NEAR = 0.25

# Coverage: an `if` inside a loop whose test ran at least COVERAGE_MIN_HITS times and whose body never
# ran is listed (UNSEEN), the first COVERAGE_MAX_LISTED by file and line. Counting stops at the cap.
COVERAGE_MIN_HITS = 10
COVERAGE_CAP = 50
COVERAGE_MAX_LISTED = 10

# Work at risk: only for runs known to take at least RUN_RISK_MIN_S; checkpoints further apart than
# WORK_AT_RISK_MAX_S are a warning.
RUN_RISK_MIN_S = 1800
WORK_AT_RISK_MAX_S = 3600

# LR margin: LR_NORMAL_STEPS steps of the user's schedule, a LR_RAMP_STEPS-step linear ramp to
# mult x peak, LR_HOLD_STEPS steps there. Diverged: a non-finite loss, or the median of the last 10
# held losses above LR_DIVERGE_RATIO x the median of the last 5 normal ones. Calibrated 2026-12-19:
# healthy max ratio 1.41 (healthy_warmup at 0.25x), 1.29 at 1x, 1.12 at 2x; broken min 2.2e29
# (broken_lr_peak at 1x).
LR_MULTS = (0.25, 1.0, 2.0)
LR_NORMAL_STEPS = 10
LR_RAMP_STEPS = 20
LR_HOLD_STEPS = 30
LR_DIVERGE_RATIO = 3.0
# Stall: a branch that neither diverges nor learns. Very high learning rates often collapse a
# transformer to one prediction, the loss held near ln C, without ever rising 3x. Judged against the
# 0.25x branch: when the quarter learned (held loss at least LR_STALL_LEARNED below its start, relative
# to its size), a branch that made under LR_STALL_PROGRESS of the quarter's progress stalls.
# Calibrated 2026-12-20: healthy min progress 1.0 at 1x and 0.63 at 2x (healthy_transformer_warmup,
# whose full run at 2x degrades for a while and recovers); broken_lr_collapse 0.21 at 1x and 0.12 at 2x
# (its full run ends at 3.66 against ln 64 = 4.16). One broken script so far: thin evidence.
LR_STALL_LEARNED = 0.10
LR_STALL_PROGRESS = 0.35
SCALER_STALL_UPDATES = 20  # in a margin branch: GradScaler updates in a row without an optimizer step

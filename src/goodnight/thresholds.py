"""Every number goodnight judges with, in one place. Each value carries the evidence it was set from;
values marked provisional are replaced by calibration against the healthy and broken scripts."""

# Initial loss: cross-entropy over C classes at initialization should be about ln C. Only a loss far
# ABOVE ln C is reported (a lower one means pretrained weights). provisional
INITIAL_LOSS_RATIO = 1.5
INITIAL_LOSS_MIN_EXCESS = 1.0

# Loader bottleneck: share of the step interval spent waiting in DataLoader.__next__, after warm-up,
# with an absolute floor so tiny CPU models with in-memory data are not reported. provisional
LOADER_SHARE = 0.5
LOADER_MIN_WAIT_S = 0.02
LOADER_SKIP_FIRST = 5

# Constant input channel: reported only after this many samples went through the model. provisional
CONSTANT_MIN_SAMPLES = 256

# Leak: R^2 of a closed-form linear map from one input channel alone to the target. 0.99 is the
# spec's value. Fewer aligned elements than LEAK_MIN_ELEMENTS are not fitted.
LEAK_R2 = 0.99
LEAK_MIN_ELEMENTS = 100

# Train vs eval: relative difference of outputs on the same batch, dropout off in both. provisional
TRAIN_EVAL_REL_DIFF = 0.2  # provisional: broken_bn_tiny_batch 0.40, healthy_bn_dropout 0.028 (2026-12-19)

# Data tail: samples read at random indices plus the last 8, within a time cap.
TAIL_SAMPLES = 64
TAIL_SECONDS = 30

# Clamp: share of a clamp's input elements outside its bounds (their gradient is zero), over the
# sampled steps, per call site. provisional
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
# of its start (mean of the first 3). Inconclusive while the LR is still rising (warmup). provisional
OVERFIT_STEPS = 200
OVERFIT_FRACTION = 0.8  # provisional: healthy_bn_dropout 0.61, broken_cannot_overfit 0.94 (2026-12-19)
OVERFIT_MIN_STEPS = 20

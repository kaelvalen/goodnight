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

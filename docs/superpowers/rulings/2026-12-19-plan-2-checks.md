# Plan 2 (checks): rulings and deferred minors

Every decision taken during execution that deviates from or settles something the plan left open, with its cost if wrong; then the review minors left for later.

## Rulings

- Setup: Ruling: branch plan-2-checks (from plan-1-core) instead of a worktree — single-person repo with no remote, nothing to isolate from — cost if wrong: none.
- Pre-flight: T2->T3 LossTap.last_target, LoaderTap.datasets/train_loader_id: match. T2->T4/T6/T7 LoaderTap modes cut/repeat, on_new_epoch, step lr: match. T4->T5/T6/T7 probe sequence (session.PROBES, per-probe tmpdir, spec env), user_frame: match. T3 measures skipped -> UNSEEN not_checked used by T4+ reports: match. T1 during_stop error vs T4 "crashed baseline skips probes": Ruling: during_stop is status done, not crashed, so later probes still run — cost if wrong: none.
- Task 1: Ruling: the scaled-tensor skip lives in Recorder._set_loss, not only in the Tensor.backward wrapper — Tensor.backward calls the patched torch.autograd.backward internally, which overwrote the unscaled loss (found by test_grad_scaler_loss_is_unscaled) — cost if wrong: none.
- Task 1: Ruling: test_nonfinite_gradient_names_the_parameter now filters for the nonfinite finding — its 2-step fixture correctly gains a dead_param_short UNSEEN — cost if wrong: none.
- Task 2: Ruling: loader wait is carried in each step record ("wait") and LoaderTap.close_step() is called from the Recorder's pre-step hook, instead of per-step slots inside the taps — one place owns step boundaries — cost if wrong: none.
- Task 2: Ruling: LossTap records at most 3 loss calls per step — scripts that call a loss inside an inner loop (BPTT, NCA) would otherwise sync and store every call — cost if wrong: a fourth loss function in one step is not seen (only matters for the initial-loss check of step 0, which uses the first call).
- Task 2: Ruling: the GradScaler tensor id is cleared every step and before each scale() call — Python reuses ids of freed tensors, so a stale id skipped a real loss (test_grad_scaler_loss_is_unscaled failed once in task-done; 5/5 after) — cost if wrong: none.
- Task 3: Ruling: root inputs are captured by a per-root forward pre-hook with with_kwargs=True, registered when the global hook discovers the root — torch's global pre-hook gets no kwargs, and HF models are called with keyword arguments; the root's first call is missed (the hook fires from its next call), so samples come from the first 2 steps in which it fired — cost if wrong: none.
- Task 3: Ruling: the constant-input check skips 3-D tensors — [B, C, L] and [B, T, D] cannot be told apart, and padded positions of the second are constant by design — cost if wrong: a dead channel of a 1-D conv input is not reported.
- Task 3: Ruling: leak R^2 per channel is the lower of two steps — a real leak holds in every batch — cost if wrong: none.
- Task 3: Ruling: TRAIN_EVAL_REL_DIFF provisional 0.2, not the plan's 0.5 — measured broken_bn_tiny_batch 0.40 against healthy_bn_dropout 0.028; Task 8 calibrates — cost if wrong: decided again in Task 8.
- Task 3: Ruling: findings of the baseline are sorted FAIL, WARN, UNSEEN inside analyze_baseline — the report renders by level anyway; tests read lists in that order — cost if wrong: none.
- Task 4: Ruling: measures gain "clamp_steps" (steps the watch was on) — the plan's sampled-steps test needs to see it — cost if wrong: one extra key.
- Task 4: Ruling: a crash in the eager probe is UNSEEN eager_failed, not a FAIL — the real run uses compile, so a crash with compile disabled says nothing about it — cost if wrong: a crash only visible without compile is not reported.
- Task 4: Ruling: test_budget_skips_later_probes uses a 20 s budget — under 20 s left can never pass the 1.2*startup + 20 s rule, so the test does not depend on machine speed — cost if wrong: none.
- Task 4: Ruling: clamp rows carry "bounds" (e.g. "[0, 1]", "[0, inf]") for the evidence line — cost if wrong: none.
- Task 5: Ruling: watches are switched off at the start of the optimizer pre-step hook, not only after the step — on, they saw goodnight's own gradient statistics ("norm gave inf" at the opt.step() line); the optimizer's own update is no longer watched — cost if wrong: a NaN born inside optimizer.step() is not located (the baseline FAIL still stands).
- Task 5: Ruling: evidence reads "first NaN at L: op, step k" then "the first inf before it: L: op gave inf at step k", and the finding's where is the NaN origin — a deliberate earlier inf (log of a mask) must not take the place of the NaN's real birth — cost if wrong: wording only.
- Task 5: Ruling: broken_unbounded_exp.py uses a hand-written softmax — with a squared loss the backward overflows before the forward and anomaly mode (NaN only) cannot see an inf gradient; the real NCAMGP loss was a forward overflow — cost if wrong: an inf born in backward is reported without a line.
- Task 5: Ruling: Python float inputs count as already non-finite (torch.tensor([nan]) is not a birth) — cost if wrong: none.
- Task 5: Ruling: post.train_eval skips non-finite model outputs — the baseline already FAILs on them, and nan% was printed as a WARN — test_train_eval_skips_nonfinite_output RED (nan WARN seen on broken_unbounded_exp) — cost if wrong: none.
- Task 6: Ruling: the mismatch test saves {"model": ..., "ema": Net()} with a default-width EMA model, not the plan's encoder-only save — saving only an encoder is often deliberate and matches the encoder exactly, so it cannot be a FAIL; a sidecar model built with the wrong config is the realistic mismatch — cost if wrong: none.
- Task 6: Ruling: when several dicts in a checkpoint match a model, the one with a problem wins, then the largest key overlap — a correct "model" entry must not hide a broken "ema" entry — cost if wrong: a deliberately different second model (a teacher) saved alongside is reported as a mismatch.
- Task 6: Ruling: unexpected keys alone are not a FAIL (listed only) — extra buffers load with strict=False and are often deliberate — cost if wrong: a strict load of such a file would fail without warning.
- Task 6: Ruling: short_epoch applies only when a DataLoader fed the baseline's steps, else UNSEEN "needs a DataLoader to cut epochs short" — without one there is no epoch to cut — cost if wrong: checkpoints of loader-less scripts are not round-tripped until goodnight.batch (plan 4).
- Task 6: Ruling: measures gain "ended_by" (epoch, steps, or the status) to tell the step cap from a finished script — cost if wrong: none.
- Task 6: Ruling: probe order is nan_origin, eager, short_epoch, overfit — the plan's order — cost if wrong: none.
- Task 7: Ruling: the training loader is recognized by loader_key (dataset class, sampler class, batch size, batch sampler class, drop_last), not by object id — scripts that build `DataLoader(...)` inside the epoch loop got a different "repeated" batch every epoch (healthy_classifier saw 12 batches in 200 overfit steps) and the short epoch never saw a second epoch; test_loader_rebuilt_every_epoch_is_one_training_loader RED->GREEN — cost if wrong: a validation loader built exactly like the training one is counted as the training loader (its epochs counted, it gets the repeated batch under no_grad).
- Task 7: Ruling: OVERFIT_FRACTION provisional 0.8, not 0.5 — measured healthy_bn_dropout 0.61, broken_cannot_overfit 0.94; Task 8 calibrates — cost if wrong: decided again in Task 8.
- Task 7: Ruling: the overfit probe always gets OVERFIT_STEPS and the remaining budget as its timeout, instead of steps shortened from the baseline's step time — a timeout keeps the steps it reached (plan 1 SIGTERM path) and fewer than 20 is UNSEEN overfit_short — cost if wrong: the last probe can use the whole remaining budget.
- Task 7: Ruling: a crash in the overfit probe is UNSEEN overfit_failed — a repeated batch is not what the real run sees — cost if wrong: none.
- Task 7: Ruling: measures gain "overfit" {start, end, steps} for calibration — cost if wrong: none.
- Task 8: Ruling: constant_input reports only channels that are always exactly 0 — bias_feature_regression's column of ones is deliberate; a never-filled channel is 0 — cost if wrong: a channel stuck at a non-zero constant by a bug goes unreported.
- Task 8: Ruling: train_eval reports only BatchNorm models whose batch is <= TRAIN_EVAL_MAX_BATCH (4) — healthy cnn_bn32 at batch 32 measured 0.39 against broken_bn_tiny_batch 0.40, the difference alone cannot separate them — cost if wrong: dropout-only train/eval mismatches and BatchNorm drift at larger batches go unreported.
- Task 8: Ruling: LEAK_R2 0.999, not the spec's 0.99 — the healthy denoising autoencoder measured 0.9899 — cost if wrong: a leak through a noisy copy of the target (R2 0.99..0.999) goes unreported.
- Task 8: Ruling: OVERFIT_FRACTION 0.85 — healthy max 0.72 (sgd_small_lr), broken_cannot_overfit 0.94 — cost if wrong: a model that learns slowly on one batch is reported, or a mild cannot-overfit is missed.
- Task 8: Ruling: channel ranges cover up to 16 root calls per step, reading grad-carrying state of later calls (detached) for inputs the first call had — NCAMGP's NCA rollout gave 24 false constant_input WARNs (hidden channels are 0 only at the first call); test_channels_cover_every_root_call_of_a_step RED->GREEN — cost if wrong: a model that feeds its own output back in can mask a real zero channel.
- Task 8: Ruling: checkpoint round trip also matches a root under a key prefix, each model picking its best prefix (largest overlap, then a clean match) before "a problem wins" across models — NCAMGP's rollout calls self.step(), so the root is the inner mlp and its checkpoint matched nothing; test_roundtrip_root_is_a_submodule and test_roundtrip_sibling_submodules_with_the_same_keys RED->GREEN — cost if wrong: a checkpoint holding two same-shaped submodules swapped is not caught.
- Task 8: Ruling: the NCAMGP check ran with NCAMGP's own interpreter (PYTHONPATH to goodnight) — goodnight's probes use sys.executable, and goodnight's venv has no yaml; probes with the user's interpreter are Plan 4 — cost if wrong: until then goodnight must be installed into the training environment.
- Task 8: Ruling: tests/test_corpus.py is marked slow and deselected by default via addopts "-m 'not slow'"; run with `pytest -m slow` — cost if wrong: none.
- Final: Ruling: the plan's "len(loader) == cut in cut mode" is dropped, len stays real — scripts derive log intervals and warmup from len — cost if wrong: `for i in range(len(loader)): next(it)` loops end early with StopIteration, reported as UNSEEN short_epoch_inconclusive.
- Final: Ruling: reviewer's declined items (per-step random objectives in overfit, hinge clamps saturating early, async checkpoint writers, channel_minmax GPU memory, user interpreter, verdict wording with WARNs) stand as they are — none seen in the corpus; the interpreter item is Plan 4 — cost if wrong: a false WARN class found later by users.

## Deferred minors

- Final: minor (deferred): M1 short-epoch timeout says "The baseline ran out of time" and also fires no_checkpoint.
- Final: minor (deferred): M2 a validation loader built exactly like the training one overwrites tap.datasets and counts toward epochs.
- Final: minor (deferred): M3 "Input input channel" wording when the argument is named input.
- Final: minor (deferred): M4 _same_crash can never match.
- Final: minor (deferred): M5 "No checkpoint was saved" is false for saves through file objects (Lightning, fsspec).
- Final: minor (deferred): M6 tools/calibration_extra scripts are not in the slow corpus gate.
- Final: minor (deferred): M7 post.leak uses .double(), unsupported on MPS (UNSEEN goodnight error).

## Final review fixes

- Final: fixed C1 root hook made deepcopy(model) and torch.save(model) crash, blamed on the user — _RootHook copies and pickles as a no-op; test_model_can_be_copied_and_pickled_after_a_forward + healthy_r_deepc, healthy_r_fullmodel RED->GREEN.
- Final: fixed C2 crashes caused by the epoch cut reported as the user's (len(loader)//10 == 0, one iter() drawn with next()) — len stays real, LoaderTap.cut_ends counts cut epoch ends, a short-epoch crash before one or a StopIteration is UNSEEN short_epoch_inconclusive; test_cut_keeps_the_real_length_and_counts_cut_ends, test_short_epoch_crash_is_the_users_only_after_an_epoch_ended + healthy_r_log_interval, healthy_r_next_iter RED->GREEN.
- Final: fixed C3a a checkpoint compared with the wrong model (GAN G vs D) — each saved dict is matched to the model that fits it, a problem wins only across saved dicts; test_roundtrip_picks_the_model_that_fits + healthy_r_gan_seq RED->GREEN.
- Final: fixed C3b atomic and rotated saves gave FileNotFoundError FAILs — moves update the saves log, removed files are skipped; test_roundtrips_follow_moves_and_skip_removed_files + healthy_r_atomic, healthy_r_rotate RED->GREEN.
- Final: fixed C4 LossTap broke torch.compile(fullgraph=True) with the loss inside forward — no recording while compiling; healthy_r_fullgraph RED->GREEN (global module hooks traced fine).
- Final: fixed fullmodel load after the script ended (class defined in the script's __main__) — the sandbox keeps the __main__ module at save time and the round trip loads under it; healthy_r_fullmodel RED->GREEN.
- Final: fixed I1 constant-input flood on 2-D inputs — only 4+ dim inputs, one finding per argument; test_input_checks_judged + healthy_r_mnist_flat RED->GREEN.
- Final: fixed I2 leak WARN on a persistence forecaster (R2 0.9998) — LEAK_R2 = 1 - 1e-6 (exact copies only), one finding per argument; test_input_checks_judged + healthy_r_forecast RED->GREEN.
- Final: fixed I3 train vs eval re-enabled BatchNorm the user froze — the training-time module flags are restored for the train pass; test_train_eval_keeps_the_modes_the_user_set + healthy_r_frozenbn RED->GREEN.
- Final: fixed I4 the overfit probe handed out one mutable batch (batch.pop("labels")) — repeat mode returns a fresh dict/list; test_repeat_hands_out_a_fresh_container RED->GREEN.

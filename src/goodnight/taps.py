"""Taps on the data loader and the loss functions: what the training loop was fed and what it computed."""

import time
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


class _TappedIter:
    def __init__(self, tap: "LoaderTap", loader, real, length: int | None):
        self.tap, self.loader, self.real, self.length = tap, loader, real, length
        self.key = loader_key(loader)
        self.ended = False
        self.count = 0
        self.first = None

    def __iter__(self):
        return self

    def __len__(self):
        return self.length if self.length is not None else len(self.real)

    def __getattr__(self, name):  # e.g. a script calling iterator internals
        return getattr(self.real, name)

    def __next__(self):
        t0 = time.perf_counter()
        tap = self.tap
        try:
            mode = tap.mode
            if mode == "cut" and self.count >= tap.cut_batches:
                if self.key == tap.train_loader_id and not self.ended:
                    tap.cut_ends += 1  # an epoch ended here: code that runs after it is the epoch-end code
                self.ended = True
                raise StopIteration
            if mode == "repeat":
                if self.length is not None and self.count >= self.length:
                    raise StopIteration
                if tap.train_batch is not None and self.key == tap.train_loader_id:
                    batch = tap.train_batch  # the same batch in every epoch, also from a rebuilt loader
                else:
                    if self.first is None:
                        self.first = next(self.real)
                    batch = self.first
            else:
                batch = next(self.real)
            self.count += 1
            tap.last_loader_id, tap.last_batch = self.key, batch
            if mode == "repeat":  # a fresh container: `batch.pop("labels")` (HF) must not empty the cached batch
                return dict(batch) if isinstance(batch, dict) else list(batch) if isinstance(batch, list) else batch
            return batch
        finally:
            self.tap.current_wait += time.perf_counter() - t0


def loader_key(loader) -> tuple:
    """Loaders are often rebuilt every epoch: the training loader is recognized by what it is built from."""
    sampler = getattr(loader, "sampler", None)
    try:
        size = len(loader.dataset)  # a validation loader built like the training one differs here
    except TypeError:
        size = None
    return (type(loader.dataset).__qualname__, size, type(sampler).__name__ if sampler is not None else None,
            loader.batch_size, type(loader.batch_sampler).__name__ if loader.batch_size is None else None,
            loader.drop_last)


class LoaderTap:
    """Wraps DataLoader iteration: times the wait for each batch, and can cut epochs short or repeat
    the first batch. The training loader is the one that fed the first optimizer step."""

    def __init__(self):
        self.mode: str = "plain"  # plain | cut | repeat
        self.cut_batches = 3
        self.train_loader_id: tuple | None = None  # loader_key of the training loader
        self.last_loader_id: tuple | None = None
        self.cut_ends = 0  # training-loader epochs ended by the cut
        self.train_batch = None  # the batch that fed the first optimizer step
        self.last_batch = None
        self.iters: dict[tuple, int] = {}
        self.datasets: dict[tuple, object] = {}
        self.lengths: dict[tuple, int | None] = {}  # real len() of each loader
        self.wait_s: list[float] = []
        self.current_wait = 0.0
        self.on_new_epoch: Callable[[int], None] | None = None
        self._restore: list = []

    @property
    def epochs(self) -> int:
        return self.iters.get(self.train_loader_id, 0) if self.train_loader_id is not None else 0

    def close_step(self) -> float:
        w, self.current_wait = self.current_wait, 0.0
        self.wait_s.append(w)
        return w

    def mark_training_loader(self) -> None:
        if self.train_loader_id is None and self.last_loader_id is not None:
            self.train_loader_id, self.train_batch = self.last_loader_id, self.last_batch

    def install(self) -> None:
        real_iter, real_len = DataLoader.__iter__, DataLoader.__len__
        tap = self

        def real_length(loader) -> int | None:
            try:
                return real_len(loader)
            except TypeError:  # iterable dataset without __len__
                return None

        def gn_iter(loader):
            key = loader_key(loader)
            tap.iters[key] = tap.iters.get(key, 0) + 1
            tap.datasets[key] = loader.dataset
            tap.lengths[key] = real_length(loader)
            if key == tap.train_loader_id and tap.on_new_epoch is not None:
                tap.on_new_epoch(tap.iters[key])
            n = real_length(loader)
            if tap.mode == "cut" and n is not None:
                n = min(n, tap.cut_batches)
            return _TappedIter(tap, loader, real_iter(loader), n)

        # the length stays real when epochs are cut: `len(loader) // 10` and warmup sizes must not change
        DataLoader.__iter__ = gn_iter
        self._restore = [("__iter__", real_iter)]

    def remove(self) -> None:
        for name, real in self._restore:
            setattr(DataLoader, name, real)
        self._restore = []


LOSS_FNS = ("cross_entropy", "nll_loss", "binary_cross_entropy", "binary_cross_entropy_with_logits",
            "mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss")
MAX_CALLS_PER_STEP = 3


class LossTap:
    """Records calls to torch's loss functions (modules call them too): which loss, its value, the number
    of classes for cross-entropy, and the target tensor (by reference)."""

    def __init__(self, step_of: Callable[[], int]):
        self.step_of = step_of
        self.calls: list[dict] = []
        self.last_target: torch.Tensor | None = None
        self.targets: dict[int, torch.Tensor] = {}  # first target of each of the first steps
        self._per_step: dict[int, int] = {}
        self._restore: list = []

    def _record(self, name, args, kwargs, out):
        if not torch.is_grad_enabled():  # an eval loop
            return
        step = self.step_of()
        if self._per_step.get(step, 0) >= MAX_CALLS_PER_STEP:
            return
        self._per_step[step] = self._per_step.get(step, 0) + 1
        inp = args[0] if args else kwargs.get("input")
        target = args[1] if len(args) > 1 else kwargs.get("target")
        classes = None
        if name in ("cross_entropy", "nll_loss") and isinstance(inp, torch.Tensor) and inp.dim() >= 2 \
                and isinstance(target, torch.Tensor) and not target.is_floating_point():
            classes = int(inp.shape[1])
        value = float(out.detach()) if isinstance(out, torch.Tensor) and out.numel() == 1 else None
        self.calls.append({"step": step, "fn": name, "value": value, "classes": classes,
                           "smoothing": float(kwargs.get("label_smoothing", 0.0) or 0.0)})
        if isinstance(target, torch.Tensor):
            self.last_target = target
            if step < 4:
                self.targets.setdefault(step, target)

    def install(self) -> None:
        for name in LOSS_FNS:
            real = getattr(F, name)

            def wrapped(*args, _real=real, _name=name, **kwargs):
                out = _real(*args, **kwargs)
                if not torch.compiler.is_compiling():  # reading a value breaks a fullgraph=True trace
                    self._record(_name, args, kwargs, out)
                return out

            wrapped.__name__, wrapped.__doc__, wrapped.__wrapped__ = name, real.__doc__, real
            setattr(F, name, wrapped)
            self._restore.append((name, real))

    def remove(self) -> None:
        for name, real in self._restore:
            setattr(F, name, real)
        self._restore = []

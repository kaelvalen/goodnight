"""Hooks that watch a training loop from the outside: optimizer steps, the loss, the model."""

import time
from collections import Counter, defaultdict

import torch
import torch.nn.modules.module as module_hooks
import torch.optim.optimizer as optimizer_hooks


class StopProbe(BaseException):
    """Ends a probe; a BaseException so a script's `except Exception` does not swallow it."""


def name_params(roots: list[torch.nn.Module], params: list[torch.Tensor]) -> dict[int, str]:
    roots = [r for r in roots if next(r.parameters(), None) is not None]
    # a root that lives inside another root (a submodule also called directly) adds no names
    roots = [r for r in roots if not any(o is not r and any(m is r for m in o.modules()) for o in roots)]
    names: dict[int, str] = {}
    seen: Counter[str] = Counter()
    for r in roots:
        cls = type(r).__name__
        seen[cls] += 1
        prefix = "" if len(roots) == 1 else cls + ("" if seen[cls] == 1 else f"#{seen[cls]}") + "."
        for n, p in r.named_parameters():
            names.setdefault(id(p), prefix + n)
    for i, p in enumerate(params):
        names.setdefault(id(p), f"param[{i}] ({', '.join(map(str, p.shape))})")
    return names


def _grad_stats(grads: list[torch.Tensor]) -> list[tuple[float, float]]:
    """Norm and zero fraction of each gradient, one host transfer per device."""
    by_device: dict[torch.device, list[int]] = defaultdict(list)
    for i, g in enumerate(grads):
        by_device[g.device].append(i)
    out: list[tuple[float, float]] = [(0.0, 0.0)] * len(grads)
    for idx in by_device.values():
        gs = [grads[i].detach() for i in idx]
        norms = torch.stack([g.float().norm() for g in gs]).tolist()
        zeros = torch.stack([(g == 0).float().mean() for g in gs]).tolist()
        for i, n, z in zip(idx, norms, zeros):
            out[i] = (n, z)
    return out


class Recorder:
    def __init__(self, max_steps: int, loader=None):
        self.max_steps = max_steps
        self.loader = loader  # a LoaderTap, when one is installed
        self.steps: list[dict] = []
        self.param_names: dict[int, str] = {}
        self.roots: list[torch.nn.Module] = []
        self._depth = 0
        self._loss: float | None = None
        self._scaled_id: int | None = None  # tensor returned by GradScaler.scale: its value is not the loss
        self._opts: dict[int, int] = {}
        self._pending: dict[int, dict] = {}
        self._handles: list = []
        self._restore: list = []

    # hooks

    def _fwd_pre(self, module, args):
        if self._depth == 0 and not any(r is module for r in self.roots):
            self.roots.append(module)
        self._depth += 1

    def _fwd_post(self, module, args, output):
        self._depth = max(0, self._depth - 1)

    def _set_loss(self, t):
        if isinstance(t, torch.Tensor) and t.numel() == 1 and id(t) != self._scaled_id:
            self._loss = float(t.detach())

    def _step_pre(self, optimizer, args, kwargs):
        params = [p for g in optimizer.param_groups for p in g["params"]]
        if any(id(p) not in self.param_names for p in params):
            self.param_names.update({k: v for k, v in name_params(self.roots, params).items()
                                     if k not in self.param_names})
        live = [p for p in params if p.requires_grad]
        with_grad = [p for p in live if p.grad is not None and not p.grad.is_sparse]
        stats = _grad_stats([p.grad for p in with_grad])
        grads = {}
        nonfinite = []
        for p, (norm, zero) in zip(with_grad, stats):
            name = self.param_names[id(p)]
            grads[name] = [norm, zero]
            if norm != norm or norm in (float("inf"), float("-inf")):
                nonfinite.append(name)
        wait = None
        if self.loader is not None:
            if not self.steps:
                self.loader.mark_training_loader()
            wait = self.loader.close_step()
        lr = optimizer.param_groups[0].get("lr") if optimizer.param_groups else None
        self._pending[id(optimizer)] = {
            "i": len(self.steps),
            "opt": self._opts.setdefault(id(optimizer), len(self._opts)),
            "t": time.perf_counter() - self.t0,
            "loss": self._loss,
            "grads": grads,
            "none_grads": [self.param_names[id(p)] for p in live if p.grad is None],
            "nonfinite": nonfinite,
            "mem": torch.cuda.memory_allocated() if torch.cuda.is_initialized() else None,
            "wait": wait,
            "lr": float(lr) if lr is not None else None,
        }
        self._loss = None
        self._scaled_id = None

    def _step_post(self, optimizer, args, kwargs):
        record = self._pending.pop(id(optimizer), None)
        if record is not None:
            record["i"] = len(self.steps)
            self.steps.append(record)
        if len(self.steps) >= self.max_steps:
            raise StopProbe()

    # install / remove

    def __enter__(self):
        self.t0 = time.perf_counter()
        self._handles = [
            optimizer_hooks.register_optimizer_step_pre_hook(self._step_pre),
            optimizer_hooks.register_optimizer_step_post_hook(self._step_post),
            module_hooks.register_module_forward_pre_hook(self._fwd_pre),
            module_hooks.register_module_forward_hook(self._fwd_post, always_call=True),
        ]
        real_tensor_backward = torch.Tensor.backward
        real_autograd_backward = torch.autograd.backward

        def tensor_backward(t, *args, **kwargs):
            self._set_loss(t)
            return real_tensor_backward(t, *args, **kwargs)

        def autograd_backward(tensors, *args, **kwargs):
            self._set_loss(tensors if isinstance(tensors, torch.Tensor) else
                           (tensors[0] if len(tensors) == 1 else None))
            return real_autograd_backward(tensors, *args, **kwargs)

        torch.Tensor.backward = tensor_backward
        torch.autograd.backward = autograd_backward
        self._restore = [(torch.Tensor, "backward", real_tensor_backward),
                         (torch.autograd, "backward", real_autograd_backward)]
        scalers = {getattr(torch.amp, "GradScaler", None)}
        if torch.cuda.is_available() or hasattr(torch.cuda, "amp"):
            scalers.add(getattr(torch.cuda.amp, "GradScaler", None))
        for cls in scalers - {None}:
            if "scale" not in vars(cls):  # a subclass that inherits scale(): patched through its base
                continue
            real_scale = cls.scale

            def scale(scaler, outputs, *args, _real=real_scale, **kwargs):
                scaled = _real(scaler, outputs, *args, **kwargs)
                if isinstance(outputs, torch.Tensor):
                    self._scaled_id = None  # ids are reused after a tensor is freed: never compare with a stale one
                    self._set_loss(outputs)
                    self._scaled_id = id(scaled)
                return scaled

            cls.scale = scale
            self._restore.append((cls, "scale", real_scale))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        for obj, attr, real in self._restore:
            setattr(obj, attr, real)
        self._handles, self._restore = [], []
        return False

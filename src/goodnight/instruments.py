"""Hooks that watch a training loop from the outside: optimizer steps, the loss, the model."""

import functools
import inspect
import time
import weakref
from collections import Counter, defaultdict

import torch
import torch.nn.modules.module as module_hooks
import torch.optim.optimizer as optimizer_hooks

from .trends import memory_now

DEAD_TRACK_STEPS = 3  # steps whose module outputs are followed, to tell why a parameter got no gradient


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


# A rollout calls the model many times per step; a channel is constant only if it is in all of them.
ROOT_CALLS_PER_STEP = 16

def _no_hook(module, args, kwargs):
    return None


class _RootHook:
    """The hook goodnight puts on a root module. The model is the user's: a deepcopy (EMA, best model)
    or a whole-model torch.save must not drag the recorder along, so a copy carries a no-op instead."""

    def __init__(self, rec):
        self.rec = rec

    def __call__(self, module, args, kwargs):
        return self.rec._root_call(module, args, kwargs)

    def __reduce__(self):
        return _unpickle_no_hook, ()

    def __deepcopy__(self, memo):
        return _no_hook


def _unpickle_no_hook():
    return _no_hook


def _named_inputs(module, args, kwargs, data_only: bool = True) -> dict[str, torch.Tensor]:
    """Floating tensor arguments by forward parameter name; with data_only, only those not requiring grad."""
    try:
        bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        bound = {f"arg{i}": a for i, a in enumerate(args)} | dict(kwargs)
    return {k: v for k, v in bound.items()
            if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim() >= 1
            and not (data_only and v.requires_grad)}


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
    def __init__(self, max_steps: int, loader=None, watch=None, watch_steps=(), watch_compiled=False):
        self.max_steps = max_steps
        self.watch = watch  # a TorchFunctionMode turned on for the steps in watch_steps
        self.watch_steps = set(watch_steps)
        self.watch_compiled = watch_compiled  # False: compiled code makes a Python mode meaningless
        self.watched_steps = 0
        self.compiled = False
        self.on_compile = None  # called once when the script first compiles
        self.on_root = None  # called with each root module before its first forward
        self.scalers: list = []  # GradScaler instances that scaled a loss
        self.stall_limit: int | None = None  # GradScaler updates in a row with no optimizer step before stopping
        self.stalled = False
        self.external: tuple[int, str] | None = None  # the run's length from a framework's Trainer
        self._updates_since_step = 0
        self._watch_on = False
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
        # model inputs, from each root's first call in a step
        self.samples: list[tuple[int, dict[str, torch.Tensor]]] = []  # (step, inputs) of the first 2 steps
        self.last_call: tuple | None = None  # (root, args, kwargs, training flag of each module) of the latest step
        self.channels: dict[str, list] = {}  # input name -> [min per channel, max per channel, samples]
        self._captured_step = -1
        self.scaler: list[list[float]] = []  # [step, scale before, scale after] per GradScaler.update
        # the first DEAD_TRACK_STEPS steps: id(output tensor) -> [weakref, module ids, got a gradient, detached]
        self._outs: dict[int, list] = {}
        self._freed: list[list] = []  # records whose tensor was freed and whose id a new tensor took
        self._ran: dict[int, bool] = {}  # id(module) -> some output of it required grad
        # flips off once (after DEAD_TRACK_STEPS steps, or on compile): a hook reading a value that changes
        # every step would make dynamo recompile the model each step, and fail under fullgraph=True
        self._tracking = True
        self._real_detach = torch.Tensor.detach

    # hooks

    def _fwd_pre(self, module, args):
        if self._depth == 0 and not any(r is module for r in self.roots):
            self.roots.append(module)
            if self.on_root is not None:
                self.on_root(module)
            # global hooks get no kwargs; a hook of the root's own does (from its next call on)
            self._handles.append(module.register_forward_pre_hook(_RootHook(self), with_kwargs=True))
        self._depth += 1

    def _root_call(self, module, args, kwargs):
        step = len(self.steps)
        if self._depth != 1 or next(module.parameters(), None) is None:
            return None
        first = step != self._captured_step
        if first:
            self._captured_step, self._calls = step, 0
        self._calls += 1
        if self._calls > ROOT_CALLS_PER_STEP:
            return None
        if first:
            inputs = _named_inputs(module, args, kwargs)
        else:  # later rollout calls carry state that requires grad: read only the inputs the first call had
            inputs = {k: v.detach() for k, v in _named_inputs(module, args, kwargs, False).items() if k in self.channels}
        if first:
            self.last_call = (module, args, kwargs, [m.training for m in module.modules()])
            if len(self.samples) < 2:
                self.samples.append((step, inputs))
        from .post import channel_minmax
        for name, t in inputs.items():
            # only images and volumes ([B, C, H, W, ...]): 3-D [B, C, L] and [B, T, D] look alike, and 2-D
            # features (flattened MNIST borders, one-hot, bag of words) are often 0 for a whole short probe
            mm = channel_minmax(t) if t.dim() >= 4 else None
            if mm is None:
                continue
            acc = self.channels.get(name)
            if acc is None or acc[0].shape != mm[0].shape:
                self.channels[name] = [mm[0], mm[1], t.shape[0]]
            else:
                # samples count once per step; later calls in a step (a rollout) only widen the ranges
                acc[0], acc[1] = torch.minimum(acc[0], mm[0]), torch.maximum(acc[1], mm[1])
                acc[2] += t.shape[0] if first else 0
        return None

    def _fwd_post(self, module, args, output):
        self._depth = max(0, self._depth - 1)
        if self._tracking:
            self._track(module, output)

    def _track(self, module, output):
        if isinstance(output, torch.Tensor):
            tensors = [output]
        elif isinstance(output, (tuple, list)):
            tensors = [t for t in output if isinstance(t, torch.Tensor)]
        elif isinstance(output, dict):  # also a Hugging Face ModelOutput
            tensors = [t for t in output.values() if isinstance(t, torch.Tensor)]
        else:
            tensors = []
        req = False
        for t in tensors:
            if not t.requires_grad:
                continue
            req = True
            rec = self._outs.get(id(t))
            if rec is not None and rec[0]() is t:  # Identity, Dropout in eval: the same tensor again
                rec[1].add(id(module))
                continue
            if rec is not None:  # the old tensor is gone and its id reused: keep what it showed
                self._freed.append(rec)
            rec = [weakref.ref(t), {id(module)}, False, False]
            try:
                t.register_hook(lambda g, rec=rec: rec.__setitem__(2, True))
            except RuntimeError:
                continue
            self._outs[id(t)] = rec
        self._ran[id(module)] = self._ran.get(id(module), False) or req

    def _why_dead(self, params: list[torch.Tensor]) -> dict[str, str]:
        """Why each parameter got no gradient: the layer never ran, ran without grad, had its output
        detached, or ran and nobody used its output ('unused', the only harmless one)."""
        owner, parent = {}, {}
        for r in self.roots:
            for m in r.modules():
                for c in m.children():
                    parent.setdefault(id(c), m)
                for p in m.parameters(recurse=False):
                    owner.setdefault(id(p), m)
        got, detached = defaultdict(bool), defaultdict(bool)
        for ref, mids, g, d in [*self._outs.values(), *self._freed]:
            for mid in mids:
                got[mid] |= g
                detached[mid] |= d and not g
        why = {}
        for p in params:
            m = owner.get(id(p))
            chain = []
            while m is not None:
                chain.append(id(m))
                m = parent.get(id(m))
            if not chain or chain[0] not in self._ran:
                w = "never_ran"
            elif not self._ran[chain[0]]:
                w = "no_grad"
            elif any(detached[mid] for mid in chain):
                w = "detached"
            elif got[chain[0]]:
                w = "reached"  # its output got a gradient, the parameter did not: not a dropped output
            else:
                w = "unused"
            why[self.param_names[id(p)]] = w
        return why

    def _set_loss(self, t):
        if isinstance(t, torch.Tensor) and t.numel() == 1 and id(t) != self._scaled_id:
            self._loss = float(self._real_detach(t))

    def _step_pre(self, optimizer, args, kwargs):
        self._watch_off()  # watch the user's forward and backward, not our statistics or the optimizer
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
        if not self.steps and self.external is None:
            from .frameworks import total_from_stack
            self.external = total_from_stack()
        lr = optimizer.param_groups[0].get("lr") if optimizer.param_groups else None
        self._pending[id(optimizer)] = {
            "i": len(self.steps),
            "opt": self._opts.setdefault(id(optimizer), len(self._opts)),
            "t": time.perf_counter() - self.t0,
            "loss": self._loss,
            "grads": grads,
            "none_grads": [self.param_names[id(p)] for p in live if p.grad is None],
            "nonfinite": nonfinite,
            "mem": memory_now()[1],
            "wait": wait,
            "lr": float(lr) if lr is not None else None,
        }
        if self._tracking:
            self._pending[id(optimizer)]["dead_why"] = self._why_dead([p for p in live if p.grad is None])
        self._loss = None
        self._scaled_id = None

    def _step_post(self, optimizer, args, kwargs):
        self._updates_since_step = 0
        self._outs, self._freed, self._ran = {}, [], {}  # each step's outputs are judged on their own
        if self._tracking and len(self.steps) + 1 >= DEAD_TRACK_STEPS:
            self._tracking = False
        record = self._pending.pop(id(optimizer), None)
        if record is not None:
            record["i"] = len(self.steps)
            self.steps.append(record)
        self._watch_off()
        if len(self.steps) >= self.max_steps:
            raise StopProbe()
        if self.watch is not None and len(self.steps) in self.watch_steps and (self.watch_compiled or not self.compiled):
            self.watch.__enter__()  # on for the forward and backward of the next step
            self._watch_on = True
            self.watched_steps += 1

    def _compiling(self):
        if not self.compiled and self.on_compile is not None:
            self.on_compile()
        self.compiled = True
        self._tracking = False

    def _watch_off(self):
        if self._watch_on:
            self._watch_on = False
            self.watch.__exit__(None, None, None)

    # install / remove

    def __enter__(self):
        self.t0 = time.perf_counter()
        if self.watch is not None and 0 in self.watch_steps:
            self.watch.__enter__()
            self._watch_on = True
            self.watched_steps += 1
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

        real_detach = self._real_detach

        def detach(t, *args, **kwargs):
            if self._outs:
                rec = self._outs.get(id(t))
                if rec is not None and rec[0]() is t:
                    rec[3] = True
            return real_detach(t, *args, **kwargs)

        torch.Tensor.backward = tensor_backward
        torch.autograd.backward = autograd_backward
        torch.Tensor.detach = detach
        # shortcut: only .detach() counts as cutting an output off; .data and torch.detach() read as unused
        self._restore = [(torch.Tensor, "backward", real_tensor_backward),
                         (torch.autograd, "backward", real_autograd_backward),
                         (torch.Tensor, "detach", real_detach)]
        real_compile = torch.compile

        def compile_(model=None, *args, **kwargs):
            out = real_compile(model, *args, **kwargs)
            if model is None:  # torch.compile(mode=...) as a decorator: it calls torch.compile again on the function
                return out
            if isinstance(model, torch.nn.Module):
                self._compiling()
                return out

            # a function counts once it runs: libraries (bitsandbytes) compile helpers at import that training never calls
            @functools.wraps(model)
            def compiled(*a, **k):
                self._compiling()
                return out(*a, **k)

            return compiled

        torch.compile = compile_
        self._restore.append((torch, "compile", real_compile))
        if hasattr(torch.nn.Module, "compile"):
            real_module_compile = torch.nn.Module.compile

            def module_compile(module, *args, **kwargs):
                self._compiling()
                return real_module_compile(module, *args, **kwargs)

            torch.nn.Module.compile = module_compile
            self._restore.append((torch.nn.Module, "compile", real_module_compile))
        scalers = {getattr(torch.amp, "GradScaler", None)}
        if torch.cuda.is_available() or hasattr(torch.cuda, "amp"):
            scalers.add(getattr(torch.cuda.amp, "GradScaler", None))
        for cls in scalers - {None}:
            if "scale" not in vars(cls):  # a subclass that inherits scale(): patched through its base
                continue
            real_scale = cls.scale

            def scale(scaler, outputs, *args, _real=real_scale, **kwargs):
                scaled = _real(scaler, outputs, *args, **kwargs)
                if not any(s is scaler for s in self.scalers):
                    self.scalers.append(scaler)
                if isinstance(outputs, torch.Tensor):
                    self._scaled_id = None  # ids are reused after a tensor is freed: never compare with a stale one
                    self._set_loss(outputs)
                    self._scaled_id = id(scaled)
                return scaled

            cls.scale = scale
            if "update" in vars(cls):
                real_update = cls.update

                def update(scaler, *args, _real=real_update, **kwargs):
                    before = scaler.get_scale()
                    out = _real(scaler, *args, **kwargs)
                    if scaler.is_enabled():
                        self.scaler.append([len(self.steps), before, scaler.get_scale()])
                        self._updates_since_step += 1
                        if self.stall_limit is not None and self._updates_since_step >= self.stall_limit:
                            self.stalled = True  # every step skipped: the scale halves toward 0 and nothing trains
                            raise StopProbe()
                    return out

                cls.update = update
                self._restore.append((cls, "update", real_update))
            self._restore.append((cls, "scale", real_scale))
        return self

    def __exit__(self, *exc):
        self._watch_off()
        for h in self._handles:
            h.remove()
        for obj, attr, real in self._restore:
            setattr(obj, attr, real)
        self._handles, self._restore = [], []
        return False

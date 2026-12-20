"""Slow trends measured in the baseline: memory per step and how much memory there is."""

import os


_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Least-squares slope, intercept and R^2."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    r2 = sxy * sxy / (sxx * syy) if sxx and syy else 0.0
    return slope, my - slope * mx, r2


def rss_bytes() -> int | None:
    """Resident memory of this process (Linux); None elsewhere."""
    try:
        with open("/proc/self/statm", "rb") as f:
            return int(f.read().split()[1]) * _PAGE
    except (OSError, ValueError, IndexError):
        return None


def memory_now() -> tuple[str, int | None]:
    import torch  # only probes measure memory; goodnight's own process does not load torch
    if torch.cuda.is_initialized():
        return "cuda", torch.cuda.memory_allocated()
    return "rss", rss_bytes()


def memory_limit(kind: str, used: int | None) -> int | None:
    """Bytes the series can grow to: the GPU's memory, or what the OS had available plus what we hold."""
    if kind == "cuda":
        import torch
        return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    try:
        with open("/proc/meminfo", "rb") as f:
            for line in f:
                if line.startswith(b"MemAvailable:"):
                    return int(line.split()[1]) * 1024 + (used or 0)
    except (OSError, ValueError):
        pass
    return None

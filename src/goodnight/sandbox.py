"""Keep a probe from touching the user's files.

Writes outside the probe's temp directory and the cache directories are redirected into it, a
pre-existing file is never deleted or moved, and uploads to the Hugging Face Hub are blocked.
"""

import builtins
import getpass
import io
import os
import sys
import shutil
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# the sandbox's own checks read the real disk: once installed, os.stat and os.lstat follow redirects
_lstat, _stat = os.lstat, os.stat


def _lexists(p) -> bool:
    try:
        _lstat(p)
    except (OSError, ValueError):
        return False
    return True


SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}
# HfApi methods that only read; every other public method changes something on the Hub and is blocked
HUB_READS = ("list_", "get_", "repo_info", "model_info", "dataset_info", "space_info", "file_exists",
             "repo_exists", "revision_exists", "whoami", "hf_hub_download", "snapshot_download",
             "auth_check", "parse_safetensors_file_metadata", "paper_info", "file_metadata", "run_as_future")


@dataclass
class Policy:
    tmpdir: Path
    session_start_ns: int
    exempt: tuple[Path, ...]


@dataclass
class SideEffectLog:
    redirected: dict[str, str] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    watched: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    created_dirs: list[str] = field(default_factory=list)
    saves: list[dict] = field(default_factory=list)  # checkpoints: real path, where it went, writer
    # the script's __main__ module at save time, so a pickled class defined in the script loads back later
    main: object = field(default=None, repr=False, compare=False)
    step_of: object = field(default=None, repr=False, compare=False)  # optimizer steps so far, set by the runner

    def step(self) -> int | None:
        return self.step_of() if self.step_of is not None else None

    def to_dict(self) -> dict:
        return {"redirected": self.redirected, "skipped": self.skipped, "blocked": self.blocked,
                "watched": self.watched, "created_dirs": self.created_dirs, "saves": self.saves}


class Blocked(Exception):
    pass


def default_exempt() -> tuple[Path, ...]:
    """Cache directories stay writable, so probes do not re-download models or re-compile kernels."""
    home = Path.home()
    # ~/.triton: triton compiles kernels there and a compiler subprocess reads them back by path
    roots = [Path(os.environ.get("XDG_CACHE_HOME", home / ".cache")), home / ".triton"]
    for var in ("HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        if os.environ.get(var):
            roots.append(Path(os.environ[var]))
    # inductor's default cache sits in shared /tmp: trust it only as our own real directory, not a
    # symlink someone else planted, which would turn writes into their target into in-place writes
    inductor = Path("/tmp") / f"torchinductor_{getpass.getuser()}"
    try:  # create it ourselves when missing, so it is ours and compile can use it in place
        os.mkdir(inductor, 0o700)
    except FileExistsError:
        pass
    try:
        st = os.lstat(inductor)
        if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o022:
            roots.append(inductor)
    except FileNotFoundError:
        pass
    return tuple(roots)


def _shared_dirs() -> set[str]:
    return {os.path.realpath(p) for p in (Path.home(), "/", "/tmp", tempfile.gettempdir())}


def watchable(directory: str, shared: set[str] | None = None) -> bool:
    """Shared directories change under other programs (shell history, other tmp files): never diff them."""
    return os.path.realpath(directory) not in (shared if shared is not None else _shared_dirs())


def _inside(path: str, root: Path) -> bool:
    root_real = os.path.realpath(root)
    return os.path.commonpath([os.path.realpath(path), root_real]) == root_real


def redirect_path(path, policy: Policy) -> Path | None:
    """Where a write to `path` must go; None means write in place."""
    p = os.path.abspath(os.fsdecode(os.fspath(path)))
    if _inside(p, policy.tmpdir) or any(_inside(p, r) for r in policy.exempt):
        return None
    return Path(policy.tmpdir) / "redirect" / p.lstrip(os.sep)


def _is_old(path: str, policy: Policy) -> bool:
    """A file or directory that holds data from before the session: protected from delete and move.
    A directory's own mtime is not enough, since creating a subdirectory in it bumps it."""
    try:
        is_dir = stat.S_ISDIR(_stat(path).st_mode)
    except (OSError, ValueError):
        is_dir = False
    return is_protected(path, policy) or (is_dir and _has_old_file(path, policy))


def is_protected(path, policy: Policy) -> bool:
    p = os.path.abspath(os.fsdecode(os.fspath(path)))
    if not _lexists(p) or redirect_path(p, policy) is None:
        return False
    return _lstat(p).st_mtime_ns < policy.session_start_ns


def _has_old_file(directory: str, policy: Policy) -> bool:
    for root, _, files in os.walk(directory):
        if any(_lstat(os.path.join(root, f)).st_mtime_ns < policy.session_start_ns for f in files):
            return True
    return False


def snapshot_dir(directory) -> dict[str, list[int]]:
    """Size and mtime of the files directly in `directory` (not recursive)."""
    out = {}
    try:
        with os.scandir(directory) as it:
            for e in it:
                if e.is_file(follow_symlinks=False):
                    st = e.stat(follow_symlinks=False)
                    out[e.path] = [st.st_size, st.st_mtime_ns, st.st_mode]
    except OSError:
        pass
    return out


def snapshot_tree(root: Path, exempt: tuple[Path, ...], limit: int = 200_000) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS
                       and not any(_inside(os.path.join(dirpath, d), r) for r in exempt)]
        for f in filenames:
            p = os.path.join(dirpath, f)
            try:
                st = _lstat(p)
            except OSError:
                continue
            out[p] = [st.st_size, st.st_mtime_ns, st.st_mode]
            if len(out) >= limit:
                return out
    return out


def changed_files(before: dict, after: dict) -> list[str]:
    return sorted(p for p, meta in before.items() if after.get(p) != meta)


def install(policy: Policy, log: SideEffectLog) -> None:
    """Patch file, delete, rename and upload functions for the rest of this process."""
    # before any patch: tempfile's first use holds a non-reentrant lock while it calls os.open
    shared = _shared_dirs()
    real_open, real_os_open = builtins.open, os.open
    real_remove, real_unlink, real_rmdir = os.remove, os.unlink, os.rmdir
    real_mkdir, real_utime, real_chmod = os.mkdir, os.utime, os.chmod
    real_copymode, real_copystat = shutil.copymode, shutil.copystat
    real_rename, real_replace, real_rmtree = os.rename, os.replace, shutil.rmtree
    real_stat, real_lstat = os.stat, os.lstat

    def key(path) -> str:
        return os.path.abspath(os.fsdecode(os.fspath(path)))

    def write_target(path, copy_existing: bool) -> str | None:
        k = key(path)
        if k in log.redirected:
            return log.redirected[k]
        target = redirect_path(k, policy)
        if target is None:
            return None
        parent = os.path.dirname(k)
        if parent not in log.watched and watchable(parent, shared):
            log.watched[parent] = snapshot_dir(parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        if copy_existing and os.path.isfile(k):
            shutil.copyfile(k, target)
        log.redirected[k] = str(target)
        return str(target)

    def note_checkpoint(path, target) -> None:
        # checkpoints written as bytes (Lightning: torch.save into a buffer, then a file) are saves too
        real = key(path)
        if real.endswith(CHECKPOINT_EXTS) and not any(s["real"] == real for s in log.saves):
            log.saves.append({"real": real, "target": key(target), "step": log.step(), "sniff": True,
                              "kind": "safetensors" if real.endswith(".safetensors") else "torch"})

    def gn_open(file, mode="r", *args, **kwargs):
        if isinstance(file, int):
            return real_open(file, mode, *args, **kwargs)
        if any(c in mode for c in "wax+"):
            target = write_target(file, copy_existing=any(c in mode for c in "a+"))
            note_checkpoint(file, target or file)
            if target is not None:
                return real_open(target, mode, *args, **kwargs)
        elif key(file) in log.redirected:
            return real_open(log.redirected[key(file)], mode, *args, **kwargs)
        return real_open(file, mode, *args, **kwargs)

    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def gn_os_open(path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is None and flags & write_flags:
            keep = bool(flags & (os.O_APPEND | os.O_RDWR)) and not flags & os.O_TRUNC
            path = write_target(path, copy_existing=keep) or path
        elif dir_fd is None and key(path) in log.redirected:
            path = log.redirected[key(path)]
        return real_os_open(path, flags, mode, dir_fd=dir_fd)

    def gn_mkdir(path, mode=0o777, *args, **kwargs):
        k = key(path)
        existed = _lexists(k)
        real_mkdir(path, mode, *args, **kwargs)
        if not existed and redirect_path(k, policy) is not None:
            log.created_dirs.append(k)  # removed after the probe if still empty

    def gn_utime(path, *args, **kwargs):
        if not isinstance(path, int) and key(path) in log.redirected:
            return real_utime(log.redirected[key(path)], *args, **kwargs)
        if not isinstance(path, int) and is_protected(path, policy):
            return None  # touching an old file would change its mtime
        return real_utime(path, *args, **kwargs)

    def gn_chmod(path, *args, **kwargs):
        # fsspec (Lightning checkpoints) moves a temp file into place, then sets the target's mode
        if not isinstance(path, int) and key(path) in log.redirected:
            return real_chmod(log.redirected[key(path)], *args, **kwargs)
        if not isinstance(path, int) and is_protected(path, policy):
            return None
        return real_chmod(path, *args, **kwargs)

    def seen(real):
        # os.path.exists, isfile, getsize and pathlib all go through os.stat: a script that saved a
        # checkpoint must find it where it put it
        def stat(path, *args, dir_fd=None, **kwargs):
            if log.redirected and dir_fd is None and not isinstance(path, int):
                path = log.redirected.get(key(path), path)
            return real(path, *args, dir_fd=dir_fd, **kwargs)
        return stat

    def metadata_copy(real):
        # copy/copy2 send the bytes through open() (redirected) and then chmod/utime the destination
        def copy_meta(src, dst, *args, **kwargs):
            return real(src, write_target(dst, copy_existing=True) or dst, *args, **kwargs)
        return copy_meta

    def guarded_delete(real):
        def delete(path, *args, **kwargs):
            k = key(path)
            if k in log.redirected:
                return real(log.redirected.pop(k))
            if is_protected(k, policy):
                log.skipped.append(k)
                return None
            return real(path, *args, **kwargs)
        return delete

    def gn_rmtree(path, *args, **kwargs):
        k = key(path)
        if _is_old(k, policy):
            log.skipped.append(k)
            return None
        return real_rmtree(path, *args, **kwargs)

    def guarded_move(real):
        # shortcut: a directory renamed after files were redirected into it loses that mapping; fine until HF Trainer's checkpoint dirs (plan 4)
        def move(src, dst, *args, **kwargs):
            s = key(src)
            if s in log.redirected:
                src_real = log.redirected.pop(s)
            elif _is_old(s, policy):
                log.skipped.append(s)
                return None
            else:
                src_real = src
            dst_real = write_target(dst, copy_existing=False) or dst
            out = real(src_real, dst_real, *args, **kwargs)
            for save in log.saves:  # atomic saves: torch.save(sd, "last.pt.tmp"); os.replace(..., "last.pt")
                if save["target"] == key(src_real):
                    save["real"], save["target"] = key(dst), key(dst_real)
            note_checkpoint(dst, dst_real)  # fsspec: a temp file moved into place
            return out
        return move

    # shortcut: os.listdir and glob do not list redirected files; fine until a script rotates its own checkpoints by listing them
    builtins.open = io.open = gn_open
    os.open, os.mkdir, os.utime, os.chmod = gn_os_open, gn_mkdir, gn_utime, gn_chmod
    os.stat, os.lstat = seen(real_stat), seen(real_lstat)
    shutil.copymode, shutil.copystat = metadata_copy(real_copymode), metadata_copy(real_copystat)
    _patch_bound_opens(gn_open)
    os.remove, os.unlink = guarded_delete(real_remove), guarded_delete(real_unlink)
    os.rmdir = guarded_delete(real_rmdir)
    os.rename, os.replace = guarded_move(real_rename), guarded_move(real_replace)
    shutil.rmtree = gn_rmtree
    _patch_writers(write_target, log)
    _patch_hub(log)


CHECKPOINT_EXTS = (".ckpt", ".pt", ".pth", ".bin", ".safetensors")


def _patch_bound_opens(gn_open) -> None:
    """tarfile, bz2 and lzma keep their own reference to open() from import time."""
    import bz2
    import tarfile

    tarfile.bltn_open = gn_open
    bz2._builtin_open = gn_open
    try:
        import lzma
        lzma._builtin_open = gn_open
    except ImportError:  # Python built without lzma
        pass


def _size(path: str) -> int | None:
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _patch_writers(write_target, log: SideEffectLog) -> None:
    """torch.save and safetensors write from C++/Rust when given a path, bypassing open()."""
    import importlib.util

    import torch
    import torch.serialization

    real_save = torch.serialization.save

    def gn_save(obj, f, *args, **kwargs):
        if isinstance(f, (str, bytes, os.PathLike)):
            real = os.path.abspath(os.fsdecode(f))
            f = write_target(f, copy_existing=False) or f
            row = {"real": real, "target": os.path.abspath(os.fsdecode(f)), "kind": "torch", "step": log.step()}
            log.saves.append(row)
            log.main = sys.modules.get("__main__")
            out = real_save(obj, f, *args, **kwargs)
            row["size"] = _size(row["target"])
            return out
        return real_save(obj, f, *args, **kwargs)

    torch.save = torch.serialization.save = gn_save

    if importlib.util.find_spec("safetensors") is not None:
        import safetensors.torch as st

        real_save_file = st.save_file

        def gn_save_file(tensors, filename, *args, **kwargs):
            target = write_target(filename, copy_existing=False) or filename
            row = {"real": os.path.abspath(os.fsdecode(filename)), "target": os.path.abspath(os.fsdecode(target)),
                   "kind": "safetensors", "step": log.step()}
            log.saves.append(row)
            out = real_save_file(tensors, target, *args, **kwargs)
            row["size"] = _size(row["target"])
            return out

        st.save_file = gn_save_file


def _patch_hub(log: SideEffectLog) -> None:
    import importlib.util

    if importlib.util.find_spec("huggingface_hub") is None:
        return
    import inspect

    import huggingface_hub

    def make_blocked(name):
        def blocked(*args, **kwargs):
            log.blocked.append(name)
            raise Blocked(f"Hugging Face Hub call {name}() blocked during a goodnight probe")
        return blocked

    def writes(name: str) -> bool:
        return not name.startswith("_") and not name.startswith(HUB_READS)

    api = huggingface_hub.HfApi
    for name, fn in list(vars(api).items()):
        if callable(fn) and writes(name):
            setattr(api, name, make_blocked(name))
    # module-level functions are methods bound to a default HfApi before we patched the class
    for mod in (huggingface_hub, getattr(huggingface_hub, "hf_api", None)):
        for name, obj in list(vars(mod).items()) if mod is not None else ():
            if inspect.ismethod(obj) and isinstance(obj.__self__, api) and writes(name):
                setattr(mod, name, make_blocked(name))
    repo = getattr(huggingface_hub, "Repository", None)  # legacy git API, gone in new versions
    for name in ("push_to_hub", "git_push", "git_commit"):
        if repo is not None and hasattr(repo, name):
            setattr(repo, name, make_blocked(f"Repository.{name}"))

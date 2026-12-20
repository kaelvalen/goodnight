"""[tool.goodnight] in pyproject.toml, or goodnight.toml: warnings the owner silenced on purpose."""

import tomllib
from pathlib import Path

from .findings import Finding


class ConfigError(Exception):
    pass


def load(start: Path) -> tuple[list[dict], Path | None]:
    """The first goodnight.toml, or pyproject.toml with a [tool.goodnight] table, from `start` upward;
    the walk stops after the folder that holds .git (the repository's root)."""
    for folder in [start, *start.parents]:
        for name in ("goodnight.toml", "pyproject.toml"):
            path = folder / name
            if not path.is_file():
                continue
            try:
                data = tomllib.loads(path.read_text())
            except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
                raise ConfigError(f"goodnight could not read {path}: {e}") from None
            if name == "pyproject.toml":
                if "goodnight" not in data.get("tool", {}):
                    continue
                data = data["tool"]["goodnight"]
            rules = data.get("ignore", [])
            if not isinstance(rules, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rules):
                raise ConfigError(f'{path}: each ignore rule needs an id, like ignore = [{{ id = "grad_dead" }}]')
            return rules, path
        if (folder / ".git").exists():
            break
    return [], None


def _at(where: str | None, rule_where: str | None, config_dir: Path | None, base: Path | None) -> bool:
    if not rule_where:
        return True
    if not where:
        return False
    if ":" not in rule_where.rsplit("/", 1)[-1]:  # no line in the rule: compare files only
        where = where.split(":", 1)[0]
    if where == rule_where or where.endswith("/" + rule_where):
        return True
    if config_dir is None or base is None:
        return False
    # the rule is written from the config file's folder, the finding's location from the script's folder
    (wf, _, wl), (rf, _, rl) = where.partition(":"), rule_where.partition(":")
    return wl == rl and (base / wf).resolve() == (config_dir / rf).resolve()


def apply(findings: list[Finding], rules: list[dict], config_dir: Path | None = None,
          base: Path | None = None) -> tuple[list[Finding], list[Finding], list[dict]]:
    """(kept, silenced, refused). FAIL findings are facts and are never silenced: a rule that names one is refused."""
    fail_ids = {f.id for f in findings if f.level == "FAIL"}
    refused = [r for r in rules if r["id"] in fail_ids]
    kept, silenced = [], []
    for f in findings:
        hit = f.level != "FAIL" and any(r["id"] == f.id and _at(f.where, r.get("where"), config_dir, base) for r in rules)
        (silenced if hit else kept).append(f)
    return kept, silenced, refused

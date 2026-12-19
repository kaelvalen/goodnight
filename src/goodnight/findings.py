from dataclasses import asdict, dataclass
from typing import Literal

Level = Literal["FAIL", "WARN", "UNSEEN"]


@dataclass(frozen=True)
class Finding:
    level: Level
    id: str
    title: str
    evidence: tuple[str, ...] = ()
    where: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence"] = list(self.evidence)
        return d


def duration(s: float) -> str:
    """41s, 2m05s, 1h15m, 3d4h."""
    s = round(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    if s < 86400:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 86400}d{s % 86400 // 3600}h"

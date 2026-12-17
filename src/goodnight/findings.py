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

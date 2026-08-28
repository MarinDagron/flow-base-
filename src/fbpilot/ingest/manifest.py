"""Journal d'ingestion : ce qui a ete telecharge, quand, avec quel resultat.

Un fichier JSONL en append. Chaque ligne est un evenement immuable. Cela permet :
  - de reprendre un telechargement interrompu sans tout refaire,
  - de savoir *a posteriori* d'ou vient chaque fichier (API ou miroir),
  - de reperer les journees systematiquement en echec.

On n'ecrase jamais une ligne : on en ajoute une nouvelle. L'etat courant d'une
(journee, dataset) est le dernier evenement enregistre pour cette cle.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Entry:
    day: str  # YYYY-MM-DD, journee de livraison en heure marche
    dataset: str  # final_domain | shadow_prices | net_positions | ...
    status: str  # ok | empty | error
    source: str = ""  # api | mirror | ""
    rows: int = 0
    path: str = ""
    duration_s: float = 0.0
    error: str = ""
    fetched_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def key(self) -> tuple[str, str]:
        return (self.day, self.dataset)


class Manifest:
    """Journal d'ingestion, utilisable depuis plusieurs threads.

    ``append`` est protege par un verrou : l'ecriture d'une ligne enchaine
    open / write / close, et deux threads qui s'entrelacent produiraient une
    ligne corrompue. La mutation du dictionnaire d'etat, elle, est atomique
    sous le GIL de CPython et n'a pas besoin d'etre protegee -- c'est bien
    l'ecriture fichier que le verrou couvre.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._state: dict[tuple[str, str], Entry] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = Entry(**json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    # Une ligne corrompue ne doit pas bloquer la reprise.
                    continue
                self._state[entry.key] = entry

    def append(self, entry: Entry) -> None:
        line = json.dumps(asdict(entry), ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            self._state[entry.key] = entry

    def status_of(self, day: str, dataset: str) -> str | None:
        entry = self._state.get((day, dataset))
        return entry.status if entry else None

    def is_done(self, day: str, dataset: str) -> bool:
        """Une journee vide est un resultat legitime : on ne la retelecharge pas."""
        return self.status_of(day, dataset) in {"ok", "empty"}

    def failures(self) -> list[Entry]:
        return [e for e in self._state.values() if e.status == "error"]

    def last_fetched_at(self) -> str | None:
        """Horodatage ISO 8601 de la derniere ecriture, ou None si vide.

        Le tri lexicographique suffit : ``fetched_at`` est toujours au format
        ISO 8601 UTC (``Entry.fetched_at``), qui trie correctement en chaine.
        """
        if not self._state:
            return None
        return max(e.fetched_at for e in self._state.values())

    def summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for entry in self._state.values():
            bucket = out.setdefault(entry.dataset, {})
            bucket[entry.status] = bucket.get(entry.status, 0) + 1
        return out

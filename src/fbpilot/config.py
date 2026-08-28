"""Chargement de la configuration du projet.

Un seul point d'entree : ``load_config()``. Aucun parametre de perimetre ne doit
etre ecrit en dur ailleurs dans le code.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


def find_project_root(start: Path | None = None) -> Path:
    """Remonte l'arborescence jusqu'au dossier contenant config.toml."""
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config.toml").exists():
            return parent
    raise FileNotFoundError(
        "config.toml introuvable. Lancez les scripts depuis la racine du projet."
    )


@dataclass(frozen=True)
class Config:
    root: Path
    region: str
    horizon: str

    pilot_start: date
    pilot_end: date
    probes: tuple[date, ...]

    domain_source: str
    fetch_shadow_prices: bool
    fetch_net_positions: bool
    fetch_maxbex: bool
    fetch_minmax_np: bool
    fetch_lta: bool

    max_retries: int
    backoff_seconds: float
    rate_limit_handler_seconds: int
    sleep_between_days: float
    max_workers: int

    entsoe_enabled: bool
    entsoe_zones: tuple[str, ...]
    entsoe_fetch_prices: bool
    entsoe_fetch_load: bool
    entsoe_fetch_generation: bool
    entsoe_fetch_crossborder: bool

    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    manifest_path: Path

    market_tz: str

    raw_meta: dict = field(default_factory=dict, repr=False)

    # -- jours a telecharger -------------------------------------------------

    def pilot_days(self) -> list[pd.Timestamp]:
        """Jours du mois pilote, horodates a minuit heure marche."""
        return list(pd.date_range(self.pilot_start, self.pilot_end, freq="D", tz=self.market_tz))

    def probe_days(self) -> list[pd.Timestamp]:
        return [pd.Timestamp(d, tz=self.market_tz) for d in self.probes]

    def all_days(self) -> list[pd.Timestamp]:
        """Jours pilote + sondes, dedupliques et tries."""
        seen: dict[str, pd.Timestamp] = {}
        for d in [*self.pilot_days(), *self.probe_days()]:
            seen.setdefault(d.strftime("%Y-%m-%d"), d)
        return [seen[k] for k in sorted(seen)]

    # -- chemins -------------------------------------------------------------

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.interim_dir, self.processed_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | None = None) -> Config:
    root = find_project_root()
    # Un seul chargement, ici : tout appelant (CLI, scripts, tests) passe par
    # load_config(), donc ENTSOE_API_KEY est disponible partout sans que
    # personne n'ait a se souvenir d'appeler load_dotenv() soi-meme. On ne veut
    # jamais ecraser une variable deja presente dans l'environnement (CI, shell).
    load_dotenv(root / ".env", override=False)

    cfg_path = path or (root / "config.toml")
    with cfg_path.open("rb") as fh:
        raw = tomllib.load(fh)

    def _date(value: str | date) -> date:
        return value if isinstance(value, date) else date.fromisoformat(value)

    storage = raw["storage"]
    entsoe = raw.get("entsoe", {})
    return Config(
        root=root,
        region=raw["project"]["region"],
        horizon=raw["project"]["horizon"],
        pilot_start=_date(raw["pilot"]["start"]),
        pilot_end=_date(raw["pilot"]["end"]),
        probes=tuple(_date(d) for d in raw["pilot"].get("probes", [])),
        domain_source=raw["sources"]["domain_source"],
        fetch_shadow_prices=raw["sources"]["fetch_shadow_prices"],
        fetch_net_positions=raw["sources"]["fetch_net_positions"],
        fetch_maxbex=raw["sources"]["fetch_maxbex"],
        fetch_minmax_np=raw["sources"]["fetch_minmax_np"],
        fetch_lta=raw["sources"]["fetch_lta"],
        max_retries=raw["fetch"]["max_retries"],
        backoff_seconds=raw["fetch"]["backoff_seconds"],
        rate_limit_handler_seconds=raw["fetch"]["rate_limit_handler_seconds"],
        sleep_between_days=raw["fetch"]["sleep_between_days"],
        max_workers=raw["fetch"].get("max_workers", 1),
        entsoe_enabled=entsoe.get("enabled", False),
        entsoe_zones=tuple(entsoe.get("zones", [])),
        entsoe_fetch_prices=entsoe.get("fetch_day_ahead_prices", False),
        entsoe_fetch_load=entsoe.get("fetch_load", False),
        entsoe_fetch_generation=entsoe.get("fetch_generation", False),
        entsoe_fetch_crossborder=entsoe.get("fetch_crossborder_flows", False),
        raw_dir=root / storage["raw_dir"],
        interim_dir=root / storage["interim_dir"],
        processed_dir=root / storage["processed_dir"],
        manifest_path=root / storage["manifest_path"],
        market_tz=raw["time"]["market_tz"],
        raw_meta=raw,
    )

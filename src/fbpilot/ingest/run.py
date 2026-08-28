"""Boucle d'ingestion : jour par jour, dataset par dataset, avec reprise.

Principe directeur : la couche ``data/raw`` est un depot fidele. On y ecrit ce
que l'API a renvoye, avec pour seules additions des colonnes de tracabilite
(``_source``, ``_fetched_at``). Aucun nettoyage. Toute la logique de
transformation vit dans ``fbpilot.normalize`` et peut etre rejouee sans
retelecharger quoi que ce soit.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

from fbpilot.config import Config
from fbpilot.ingest.entsoe_client import EmptyResult as EntsoeEmptyResult
from fbpilot.ingest.entsoe_client import EntsoeSource
from fbpilot.ingest.entsoe_client import Fetched as EntsoeFetched
from fbpilot.ingest.jao_client import EmptyResult, Fetched, JaoSource
from fbpilot.ingest.manifest import Entry, Manifest

log = logging.getLogger(__name__)
console = Console()

JAO_DATASETS = [
    "shadow_prices",
    "final_domain",
    "net_positions",
    "maxbex",
    "minmax_np",
    "lta",
]

# Univers JAO seul, conserve pour compatibilite avec le texte d'aide statique
# de la CLI (evalue a l'import, avant qu'un Config ne soit disponible). Les
# datasets ENTSO-E dependent des zones configurees (config.toml [entsoe]) et
# se calculent avec entsoe_dataset_names(cfg) / dataset_universe(cfg).
DATASETS = JAO_DATASETS

# Separateur choisi pour rester analysable meme si le code de zone contient
# lui-meme un underscore ("de_lu") : dataset.split("__", 1) est sans ambiguite,
# contrairement a un simple partitionnement sur "_".
_ENTSOE_PREFIX = "entsoe_"
_ENTSOE_SEP = "__"

ENTSOE_KINDS = ("prices", "load", "generation", "crossborder")


def entsoe_dataset_name(kind: str, zone: str) -> str:
    return f"{_ENTSOE_PREFIX}{kind}{_ENTSOE_SEP}{zone.lower()}"


def parse_entsoe_dataset_name(dataset: str) -> tuple[str, str]:
    """``"entsoe_prices__de_lu"`` -> ``("prices", "DE_LU")``."""
    body = dataset.removeprefix(_ENTSOE_PREFIX)
    kind, _, zone = body.partition(_ENTSOE_SEP)
    return kind, zone.upper()


def is_entsoe_dataset(dataset: str) -> bool:
    return dataset.startswith(_ENTSOE_PREFIX)


def entsoe_dataset_names(cfg: Config) -> list[str]:
    """Noms de dataset ``entsoe_<indicateur>__<zone>`` actives par la config."""
    if not cfg.entsoe_enabled:
        return []
    names: list[str] = []
    if cfg.entsoe_fetch_prices:
        names += [entsoe_dataset_name("prices", z) for z in cfg.entsoe_zones]
    if cfg.entsoe_fetch_load:
        names += [entsoe_dataset_name("load", z) for z in cfg.entsoe_zones]
    if cfg.entsoe_fetch_generation:
        names += [entsoe_dataset_name("generation", z) for z in cfg.entsoe_zones]
    if cfg.entsoe_fetch_crossborder:
        names += [entsoe_dataset_name("crossborder", z) for z in cfg.entsoe_zones]
    return names


def dataset_universe(cfg: Config) -> list[str]:
    """Tous les datasets connaissables pour cette config : JAO + ENTSO-E."""
    return JAO_DATASETS + entsoe_dataset_names(cfg)


def raw_path(cfg: Config, dataset: str, day: pd.Timestamp) -> Path:
    """Partitionnement par dataset puis par mois : lisible et interrogeable.

    ``data/raw/shadow_prices/month=2025-05/2025-05-14.parquet``
    """
    return (
        cfg.raw_dir
        / dataset
        / f"month={day.strftime('%Y-%m')}"
        / f"{day.strftime('%Y-%m-%d')}.parquet"
    )


def _write(df: pd.DataFrame, path: Path, source: str) -> int:
    """Ecrit un Parquet de facon ATOMIQUE : fichier temporaire puis renommage.

    Sans cela, tout lecteur concurrent (notebook, tableau de bord, second
    script) peut tomber sur un fichier a moitie ecrit et lever
    « Parquet magic bytes not found in footer » -- constate en lisant le
    catalogue pendant qu'une collecte tournait en arriere-plan. ``os.replace``
    est atomique sur un meme systeme de fichiers, sous Windows comme sous
    POSIX : le fichier final n'existe qu'une fois complet.

    Le nom temporaire se termine par ``.tmp`` et n'est donc jamais capte par
    les recherches en ``*.parquet``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
    df["_source"] = source
    df["_fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    # Les colonnes d'objets heterogenes font echouer pyarrow : on les force en
    # texte plutot que de perdre la journee entiere.
    for col in df.columns:
        if df[col].dtype == object:
            try:
                pd.api.types.infer_dtype(df[col], skipna=True)
            except Exception:  # noqa: BLE001
                df[col] = df[col].astype("string")
    tmp = path.parent / f"{path.name}.tmp"
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
    return len(df)


def _dispatch_jao(src: JaoSource, dataset: str, day: pd.Timestamp, cfg: Config) -> Fetched:
    if dataset == "final_domain":
        return src.fetch_final_domain(day, strategy=cfg.domain_source)
    if dataset == "shadow_prices":
        return src.fetch_shadow_prices(day)
    if dataset == "net_positions":
        return src.fetch_net_positions(day)
    if dataset == "maxbex":
        return src.fetch_maxbex(day)
    if dataset == "minmax_np":
        return src.fetch_minmax_np(day)
    if dataset == "lta":
        return src.fetch_lta(day)
    raise ValueError(f"Dataset JAO inconnu : {dataset}")


def _dispatch_entsoe(src: EntsoeSource, dataset: str, day: pd.Timestamp) -> EntsoeFetched:
    kind, zone = parse_entsoe_dataset_name(dataset)
    if kind == "prices":
        return src.fetch_day_ahead_prices(zone, day)
    if kind == "load":
        return src.fetch_load(zone, day)
    if kind == "generation":
        return src.fetch_generation(zone, day)
    if kind == "crossborder":
        return src.fetch_crossborder_flows(zone, day)
    raise ValueError(f"Indicateur ENTSO-E inconnu : {kind!r} (dataset={dataset!r})")


def enabled_datasets(cfg: Config) -> list[str]:
    flags = {
        "shadow_prices": cfg.fetch_shadow_prices,
        "final_domain": True,
        "net_positions": cfg.fetch_net_positions,
        "maxbex": cfg.fetch_maxbex,
        "minmax_np": cfg.fetch_minmax_np,
        "lta": cfg.fetch_lta,
    }
    jao = [d for d in JAO_DATASETS if flags.get(d, False)]
    return jao + entsoe_dataset_names(cfg)


# ---------------------------------------------------------------------------
# Parallelisme
# ---------------------------------------------------------------------------
# Les deux bibliotheques clientes tiennent une ``requests.Session`` partagee
# (verifie dans leur source). Une Session n'est PAS garantie thread-safe : le
# pool de connexions urllib3 sous-jacent l'est, mais la Session elle-meme mute
# des etats (cookies, en-tetes). On donne donc a chaque thread SON client, via
# un stockage thread-local -- jamais un client partage entre workers.
_local = threading.local()


def _jao_for_thread(cfg: Config) -> JaoSource:
    if not hasattr(_local, "jao"):
        _local.jao = JaoSource(cfg.region, cfg)
    return _local.jao


def _entsoe_for_thread(cfg: Config) -> EntsoeSource:
    if not hasattr(_local, "entsoe"):
        _local.entsoe = EntsoeSource(cfg)
    return _local.entsoe


# ``final_domain`` interroge l'API MTU par MTU et jao-py parallelise cette
# pagination avec un multiprocessing.Pool. L'imbriquer dans un pool de threads
# multiplierait les pools de processus (et on a deja vu cette combinaison se
# bloquer). Ce dataset reste donc sequentiel : il porte deja son propre
# parallelisme.
_SEQUENTIAL_DATASETS = {"final_domain"}


def _run_one(cfg: Config, dataset: str, day: pd.Timestamp, force: bool) -> Entry:
    """Telecharge une paire (jour, dataset) et renvoie son entree de manifeste.

    Ne leve jamais : toute erreur devient une entree ``error``. Une journee en
    echec ne doit pas interrompre les autres, a fortiori en parallele.
    """
    day_str = day.strftime("%Y-%m-%d")
    started = time.perf_counter()
    path = raw_path(cfg, dataset, day)
    try:
        if is_entsoe_dataset(dataset):
            fetched = _dispatch_entsoe(_entsoe_for_thread(cfg), dataset, day)
        else:
            fetched = _dispatch_jao(_jao_for_thread(cfg), dataset, day, cfg)
        rows = _write(fetched.df, path, fetched.source)
        return Entry(
            day=day_str,
            dataset=dataset,
            status="ok",
            source=fetched.source,
            rows=rows,
            path=str(path.relative_to(cfg.root)),
            duration_s=round(time.perf_counter() - started, 2),
        )
    except (EmptyResult, EntsoeEmptyResult) as exc:
        return Entry(
            day=day_str,
            dataset=dataset,
            status="empty",
            duration_s=round(time.perf_counter() - started, 2),
            error=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - une tache ne doit pas tout arreter
        log.exception("Echec %s / %s", day_str, dataset)
        return Entry(
            day=day_str,
            dataset=dataset,
            status="error",
            duration_s=round(time.perf_counter() - started, 2),
            error=f"{type(exc).__name__}: {exc}"[:500],
        )


def ingest(
    cfg: Config,
    days: list[pd.Timestamp] | None = None,
    datasets: list[str] | None = None,
    force: bool = False,
    max_workers: int | None = None,
) -> Manifest:
    """Telecharge et depose en couche brute. Idempotent par defaut.

    Deux sources cohabitent : JAO (region entiere, sans cle) et ENTSO-E (une
    zone a la fois, cle requise). Le travail est majoritairement en attente
    reseau, donc parallelise par threads -- avec un client par thread et un
    manifeste verrouille (cf. commentaires ci-dessus).

    ``max_workers`` prime sur ``[fetch].max_workers`` de config.toml. A 1, le
    comportement est strictement sequentiel.
    """
    cfg.ensure_dirs()
    days = days if days is not None else cfg.all_days()
    datasets = datasets if datasets is not None else enabled_datasets(cfg)
    workers = max_workers if max_workers is not None else cfg.max_workers

    manifest = Manifest(cfg.manifest_path)

    # Echouer tot si une cle manque, plutot qu'au premier appel dans un worker.
    if any(is_entsoe_dataset(d) for d in datasets):
        _entsoe_for_thread(cfg)

    todo = [
        (day, ds)
        for day in days
        for ds in datasets
        if force or not manifest.is_done(day.strftime("%Y-%m-%d"), ds)
    ]
    done_already = len(days) * len(datasets) - len(todo)

    # Les taches sequentielles gardent leur propre parallelisme interne.
    parallel = [(d, ds) for d, ds in todo if ds not in _SEQUENTIAL_DATASETS]
    sequential = [(d, ds) for d, ds in todo if ds in _SEQUENTIAL_DATASETS]

    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Ingestion", total=len(todo))

        if parallel and workers > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fetch") as pool:
                futures = {
                    pool.submit(_run_one, cfg, ds, day, force): (day, ds)
                    for day, ds in parallel
                }
                for fut in as_completed(futures):
                    day, ds = futures[fut]
                    manifest.append(fut.result())
                    progress.update(task, description=f"{day:%Y-%m-%d} · {ds}", advance=1)
        else:
            for day, ds in parallel:
                progress.update(task, description=f"{day:%Y-%m-%d} · {ds}")
                manifest.append(_run_one(cfg, ds, day, force))
                progress.advance(task)
                time.sleep(cfg.sleep_between_days)

        for day, ds in sequential:
            progress.update(task, description=f"{day:%Y-%m-%d} · {ds} (sequentiel)")
            manifest.append(_run_one(cfg, ds, day, force))
            progress.advance(task)
            time.sleep(cfg.sleep_between_days)

    if done_already:
        console.print(f"[dim]{done_already} tache(s) deja faite(s), ignoree(s).[/dim]")
    return manifest


def load_raw(
    cfg: Config,
    dataset: str,
    month: str | None = None,
    columns: list[str] | None = None,
    derniers_jours: int | None = None,
) -> pd.DataFrame:
    """Relit la couche brute d'un dataset (tout ou un mois donne).

    ``derniers_jours`` ne garde que les N dernieres journees du perimetre
    retenu. Combine a ``columns``, c'est ce qui rend `final_domain` consultable
    depuis un tableau de bord sur une machine ordinaire.

    ``columns`` restreint la lecture, et ce n'est pas un detail sur les gros
    datasets : un mois de ``final_domain`` occupe 9,3 Go en memoire avec ses
    70 colonnes, contre une fraction de cela avec la dizaine reellement lue
    par les analyses. Parquet etant colonnaire, les colonnes ecartees ne sont
    meme pas decompressees.

    Les colonnes demandees mais absentes d'un fichier sont ignorees plutot que
    de lever : le schema de ``final_domain`` a change en cours de collecte, et
    une lecture qui exige une colonne absente d'un seul fichier echouerait sur
    toute la periode.
    """
    base = cfg.raw_dir / dataset
    pattern = f"month={month}/*.parquet" if month else "month=*/*.parquet"
    files = sorted(base.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Aucun fichier sous {base / pattern}")
    if derniers_jours:
        # Un fichier = une journee : les N derniers suffisent a une statistique
        # agregee, et evitent de tenir un mois entier en memoire. Sur
        # `final_domain`, un mois represente 9,4 millions de lignes contre
        # 2,2 pour une semaine.
        files = files[-derniers_jours:]

    morceaux = []
    for f in files:
        cols = None
        if columns is not None:
            presentes = set(pq.ParquetFile(f).schema_arrow.names)
            cols = [c for c in columns if c in presentes] or None
        morceaux.append(pd.read_parquet(f, columns=cols))
    return pd.concat(morceaux, ignore_index=True)

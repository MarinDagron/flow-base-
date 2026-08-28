#!/usr/bin/env python
"""Recuperation + mise au propre des donnees JAO / ENTSO-E, par batch temporel.

    python get_data/run.py --start 2025-05-01 --end 2025-05-31
    python get_data/run.py --start 2025-05-01 --end 2025-09-30 --source jao --mode fetch
    python get_data/run.py --start 2025-05-01 --end 2025-05-31 --mode process --force
    python get_data/run.py --start 2025-05-01 --end 2025-05-07 --source entsoe \
        --datasets entsoe_prices__fr,entsoe_prices__de_lu -v

Pourquoi un script separe de ``fbpilot fetch`` plutot qu'une option de plus sur
la CLI existante : celle-ci charge un dataset ENTIER en memoire d'un coup
(``load_raw`` fait ``pd.concat`` sur tous les fichiers bruts). Pour
``final_domain``, ca a fini en ``MemoryError`` des que le nombre de jours
accumules est devenu consequent (2,5 M lignes pour 11 jours). Ce script decoupe
la periode demandee en batches temporels : chaque batch est recupere PUIS
nettoye avant de passer au suivant, de sorte qu'on ne tient jamais en memoire
plus qu'un batch a la fois, quelle que soit la longueur totale de la periode.

Deux etapes independantes, dans le meme script :
  1. FETCH   -- telecharge la couche brute (data/raw/), inchange par rapport a
                ``fbpilot fetch`` : meme ``ingest()``, meme manifeste, meme
                reprise sur incident. Un batch = un sous-ensemble de jours
                passe a ``ingest()``.
  2. PROCESS -- relit UNIQUEMENT les fichiers bruts du batch, les nettoie
                (``normalize_domain`` pour JAO ; passage tel quel pour
                ENTSO-E, deja propre a l'ecriture -- voir README, section
                "Suite") et ecrit le resultat dans data/processed/, un
                fichier par (dataset, batch).

``--mode fetch|process|both`` choisit lesquelles des deux tourner. Idempotent
dans les deux cas : un batch deja fait (fichier de sortie present pour
process, entree "ok"/"empty" au manifeste pour fetch) est saute sauf
``--force``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # defensif : fbpilot est deja installe en editable

from fbpilot.config import Config, load_config  # noqa: E402
from fbpilot.ingest.entsoe_client import MissingApiKey  # noqa: E402
from fbpilot.ingest.manifest import Manifest  # noqa: E402
from fbpilot.ingest.run import (  # noqa: E402
    JAO_DATASETS,
    dataset_universe,
    entsoe_dataset_names,
    ingest,
    is_entsoe_dataset,
    raw_path,
)

# Normalisation en Polars : ~50x plus rapide que la version pandas sur
# final_domain (243 s -> 4,9 s sur une journee), pour des cles strictement
# identiques -- verifie colonne par colonne.
from fbpilot.normalize.schema_pl import add_time_columns, normalize_domain  # noqa: E402

log = logging.getLogger("get_data")

# Seuls ces deux datasets JAO sont structures par CNEC (une ligne par CNEC x
# MTU) : ce sont les seuls que ``normalize_domain`` sait traiter, et les seuls
# sur lesquels ``cli.py analyze`` l'applique.
#
# Les autres (net_positions, maxbex, minmax_np, lta) sont LARGES : une ligne
# par MTU, une colonne par zone ou par frontiere -- "ALBE", "AT>BE",
# "minALBE", "border_AT_CZ"... Leur passer ``normalize_domain`` est doublement
# faux : le snake_case y detruit les codes de zone en capitales ("ALBE" ->
# "a_l_b_e", constate en executant le script), et la construction de la cle
# CNEC echoue faute de colonnes CNEC. Or ces noms de colonnes SONT la donnee.
# On se contente donc d'y ajouter les colonnes de temps, sans rien renommer.
CNEC_SHAPED = {"shadow_prices", "final_domain"}


# ---------------------------------------------------------------------------
# Batches temporels
# ---------------------------------------------------------------------------


def make_batches(start: date, end: date, batch_days: int) -> list[tuple[date, date]]:
    """Decoupe [start, end] en tranches consecutives d'au plus ``batch_days``
    jours. Le dernier batch peut etre plus court -- on ne deborde jamais de
    ``end``."""
    if batch_days < 1:
        raise ValueError("batch_days doit etre >= 1")
    batches: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        b_end = min(cur + timedelta(days=batch_days - 1), end)
        batches.append((cur, b_end))
        cur = b_end + timedelta(days=1)
    return batches


def batch_days_list(start: date, end: date, market_tz: str) -> list[pd.Timestamp]:
    """Jours d'un batch, horodates a minuit heure marche -- meme convention
    que ``Config.all_days()``."""
    return list(pd.date_range(start, end, freq="D", tz=market_tz))


# ---------------------------------------------------------------------------
# Selection des datasets
# ---------------------------------------------------------------------------


def select_datasets(cfg: Config, source: str, datasets_arg: str) -> list[str]:
    """Univers de depart selon --source, puis restriction optionnelle via
    --datasets (sous-ensemble, separes par des virgules)."""
    if source == "jao":
        universe = list(JAO_DATASETS)
    elif source == "entsoe":
        universe = entsoe_dataset_names(cfg)
    else:
        universe = dataset_universe(cfg)

    if not datasets_arg:
        return universe

    requested = {d.strip() for d in datasets_arg.split(",") if d.strip()}
    unknown = requested - set(universe)
    if unknown:
        raise SystemExit(
            f"Dataset(s) inconnu(s) pour --source={source} : {sorted(unknown)}\n"
            f"Disponibles : {', '.join(universe)}"
        )
    return [d for d in universe if d in requested]


# ---------------------------------------------------------------------------
# Etape FETCH
# ---------------------------------------------------------------------------


def _batch_fetch_summary(
    manifest: Manifest, days: list[pd.Timestamp], datasets: list[str]
) -> dict[str, dict[str, int]]:
    """Compte ok/vide/erreur pour CE batch uniquement, via l'API publique du
    manifeste (``status_of``) -- ``summary()`` agregerait sur toute la duree
    de vie du manifeste, pas sur le batch qu'on vient de jouer."""
    out = {ds: {"ok": 0, "empty": 0, "error": 0} for ds in datasets}
    for d in days:
        day_str = d.strftime("%Y-%m-%d")
        for ds in datasets:
            status = manifest.status_of(day_str, ds)
            if status in out[ds]:
                out[ds][status] += 1
    return out


def run_fetch_batch(
    cfg: Config, datasets: list[str], days: list[pd.Timestamp], label: str, force: bool
) -> None:
    # La liste complete des datasets est deja affichee une fois au demarrage :
    # la repeter a chaque batch noierait le log des qu'on depasse quelques
    # datasets (26 pour --source all).
    log.info("[fetch]    %s | %d dataset(s)", label, len(datasets))
    manifest = ingest(cfg, days=days, datasets=datasets, force=force)
    summary = _batch_fetch_summary(manifest, days, datasets)
    for ds, counts in summary.items():
        log.info(
            "[fetch]      %-28s ok=%-3d vide=%-3d erreur=%-3d",
            ds,
            counts["ok"],
            counts["empty"],
            counts["error"],
        )


# ---------------------------------------------------------------------------
# Etape PROCESS
# ---------------------------------------------------------------------------


def processed_path(cfg: Config, dataset: str, start: date, end: date) -> Path:
    """Un fichier par (dataset, batch) -- pas par jour : c'est le batch qui
    est l'unite de traitement, pas la journee. Glob-able en aval exactement
    comme ``data/raw`` (``processed_dir/<dataset>/batch_*.parquet``)."""
    return cfg.processed_dir / dataset / f"batch_{start:%Y-%m-%d}_{end:%Y-%m-%d}.parquet"


def jours_deja_traites(cfg: Config, dataset: str) -> set[date]:
    """Journees deja presentes dans la couche processed, tous lots confondus.

    Le nom d'un lot encode ses bornes (``batch_2025-01-01_2025-01-07``). Tester
    l'existence de CE fichier ne dit donc rien de ce qui est deja traite : relancer
    la meme periode avec ``--batch-days 4`` au lieu de 7 produit d'autres noms,
    le test ne mord pas, et les journees se retrouvent DEUX fois dans la couche.

    Constate a l'audit : 266 fichiers redondants, 33 journees de ``final_domain``
    presentes en double, soit 120,2 millions de lignes pour 109,6 reellement
    collectees. Aucune analyse n'etait faussee — les notebooks lisent ``raw`` —
    mais un simple changement de parametre aurait suffi.

    On raisonne donc sur les JOURNEES couvertes, seule unite qui ne depende pas
    du decoupage choisi.
    """
    couverts: set[date] = set()
    dossier = cfg.processed_dir / dataset
    if not dossier.exists():
        return couverts
    for f in dossier.glob("batch_*.parquet"):
        morceaux = f.stem.split("_")
        if len(morceaux) < 3:
            continue
        try:
            d, fin = date.fromisoformat(morceaux[1]), date.fromisoformat(morceaux[2])
        except ValueError:
            continue
        while d <= fin:
            couverts.add(d)
            d += timedelta(days=1)
    return couverts


def run_process_batch(
    cfg: Config, datasets: list[str], days: list[pd.Timestamp], start: date, end: date,
    label: str, force: bool,
) -> None:
    log.info("[process]  %s | %d dataset(s)", label, len(datasets))
    for ds in datasets:
        out_path = processed_path(cfg, ds, start, end)
        vises = {d.date() for d in days}
        deja = jours_deja_traites(cfg, ds)
        manquants = vises - deja
        if not manquants and not force:
            log.info("[process]    %-28s deja traite (%d jours couverts)", ds, len(vises))
            continue
        if manquants != vises and not force:
            # Recouvrement partiel : ecrire ce lot dupliquerait les journees
            # deja presentes. On refuse plutot que de gonfler la couche en
            # silence, et on indique quoi faire.
            log.warning(
                "[process]    %-28s %d/%d jours deja traites dans d'autres lots "
                "— ignore. Utiliser --force, ou traiter %s a %s.",
                ds, len(vises) - len(manquants), len(vises),
                min(manquants), max(manquants),
            )
            continue

        files = [p for p in (raw_path(cfg, ds, d) for d in days) if p.exists()]
        if not files:
            log.info("[process]    %-28s aucune donnee brute pour ce batch (fetch d'abord)", ds)
            continue

        # « diagonal_relaxed » et non « vertical » : les fichiers d'un meme
        # dataset n'ont pas tous le meme schema (reponse tronquee, journee
        # venue du miroir plutot que de l'API). Une concatenation stricte
        # echouerait sur ces melanges ; ici les colonnes absentes deviennent
        # nulles et les types divergents sont elargis.
        raw = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")

        if is_entsoe_dataset(ds):
            # Deja propre a l'ecriture (EntsoeSource._finish) ; pas de schema
            # commun etabli pour ENTSO-E aujourd'hui -- voir README, "Suite".
            clean = raw
        elif ds in CNEC_SHAPED:
            clean = normalize_domain(raw, market_tz=cfg.market_tz)
        else:
            # JAO large : on ajoute mtu_utc/business_day pour rendre la table
            # joignable, et on ne touche a rien d'autre (voir CNEC_SHAPED).
            clean = add_time_columns(raw, market_tz=cfg.market_tz)

        # Ecriture atomique, meme raison que pour la couche brute : un
        # lecteur concurrent ne doit jamais voir un fichier a moitie ecrit.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.parent / f"{out_path.name}.tmp"
        clean.write_parquet(tmp, compression="zstd")
        os.replace(tmp, out_path)
        log.info(
            "[process]    %-28s %d fichier(s) brut(s) -> %d lignes -> %s",
            ds,
            len(files),
            len(clean),
            out_path.relative_to(cfg.root),
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument(
        "--source", choices=["jao", "entsoe", "all"], default="all",
        help="Origine des donnees",
    )
    p.add_argument(
        "--datasets", default="",
        help="Sous-ensemble de --source, separes par des virgules (defaut : tous)",
    )
    p.add_argument(
        "--mode", choices=["fetch", "process", "both"], default="both",
        help="fetch = brut seul, process = nettoyage seul (sur le brut deja present), "
        "both = les deux",
    )
    p.add_argument(
        "--batch-days", type=int, default=7,
        help="Taille d'un batch en jours -- controle la memoire consommee par "
        "'process', pas seulement le nombre de requetes de 'fetch'",
    )
    p.add_argument("--force", action="store_true", help="Reecrit meme si deja fait")
    p.add_argument("-v", "--verbose", action="store_true")

    args = p.parse_args(argv)
    if args.end < args.start:
        p.error("--end doit etre posterieur ou egal a --start")
    return args


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    # Les deux clients HTTP sont bavards en DEBUG ; on garde le log de ce
    # script lisible meme avec -v.
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("entsoe").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _setup_logging(args.verbose)

    cfg = load_config()
    cfg.ensure_dirs()

    datasets = select_datasets(cfg, args.source, args.datasets)
    if not datasets:
        log.warning(
            "Aucun dataset selectionne (source=%s, datasets=%s) -- rien a faire.",
            args.source, args.datasets or "*",
        )
        return

    batches = make_batches(args.start, args.end, args.batch_days)
    log.info(
        "Perimetre %s -> %s | %d batch(s) de %d j max | source=%s | mode=%s",
        args.start, args.end, len(batches), args.batch_days, args.source, args.mode,
    )
    log.info("Datasets : %s", ", ".join(datasets))

    try:
        for i, (b_start, b_end) in enumerate(batches, start=1):
            days = batch_days_list(b_start, b_end, cfg.market_tz)
            label = f"batch {i}/{len(batches)} [{b_start} -> {b_end}, {len(days)}j]"

            if args.mode in ("fetch", "both"):
                run_fetch_batch(cfg, datasets, days, label, args.force)
            if args.mode in ("process", "both"):
                run_process_batch(cfg, datasets, days, b_start, b_end, label, args.force)
    except MissingApiKey as exc:
        log.error(str(exc))
        raise SystemExit(1) from None

    log.info("Termine : %d batch(s) traite(s).", len(batches))


if __name__ == "__main__":
    # jao-py parallelise sa pagination avec multiprocessing.Pool : ce garde
    # est requis sous peine de fork en boucle sous Windows/macOS (meme piege
    # que src/fbpilot/cli.py, voir sa docstring).
    main()

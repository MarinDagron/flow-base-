#!/usr/bin/env python
"""Recuperation des donnees de production renouvelable, par batch temporel.

    python get_data/run_renouvelable.py --etape parc-osm
    python get_data/run_renouvelable.py --etape parc-mastr --stichtag 20250701
    python get_data/run_renouvelable.py --start 2025-01-01 --end 2026-12-31 \\
        --etape meteo --batch-days 7
    python get_data/run_renouvelable.py --start 2025-06-01 --end 2025-06-30 \\
        --etape entsoe
    python get_data/run_renouvelable.py --start 2025-01-01 --end 2025-12-31 \\
        --etape tout --dry-run

Meme formalisme que ``run.py`` : une periode decoupee en batches, chaque batch
traite puis oublie, reprise sur incident, ``--force`` pour refaire.

Quatre etapes, dans cet ordre de dependance :

``parc-osm``
    Centrales eoliennes et solaires des treize pays Core, via Overpass. Long
    (une dizaine de minutes) mais fait une fois. Sans periode : le parc est un
    etat, pas une serie.

``parc-mastr``
    Registre allemand a une date de reference. ~2,5 Go telecharges une fois,
    par plages paralleles avec reprise. Preferer une date proche de la periode
    etudiee : chaque unite porte sa date de mise en service, donc un export
    posterieur decrit exactement le parc anterieur.

``meteo``
    Vent et rayonnement aux cellules occupees par le parc, une journee par
    fichier. Depend de ``parc``.

``entsoe``
    Production eolienne et solaire REALISEE par zone, reference du recalage.
    Depend de ``ENTSOE_API_KEY``.

Deux points qui gouvernent l'usage de ce script :

**L'idempotence porte sur la JOURNEE, jamais sur le lot.** L'audit de la couche
``processed`` a montre ou menait l'autre convention : le nom du lot encodait ses
bornes, changer ``--batch-days`` produisait d'autres noms, le test ne mordait
plus, et trente-trois journees se retrouvaient en double. Ici un batch ne
redemande que les journees absentes du cache, quelle que soit sa taille.

**Le quota est la contrainte, pas le disque.** Open-Meteo compte les POINTS, pas
les requetes : une journee de meteo sur le parc Core pese ~1 500 appels sur un
quota gratuit de 10 000 par jour, soit environ six journees quotidiennes. Deux
ans d'historique demandent donc des mois par cette voie, quand le volume tient
sous le gigaoctet. Le script l'annonce avant de commencer, s'arrete proprement
quand le quota tombe, et reprend exactement ou il en etait. Pour un historique
long, la bonne source est le Climate Data Store (grilles ERA5, ~1,6 Go pour la
region Core sur deux ans, sans quota par point) — au prix du calcul de la
position du soleil, qu'Open-Meteo nous evite.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run import make_batches  # noqa: E402  -- meme decoupage que la pipeline JAO

from fbpilot.config import load_config  # noqa: E402
from fbpilot.renouvelable import meteo as m_meteo  # noqa: E402
from fbpilot.renouvelable import parc as m_parc  # noqa: E402

log = logging.getLogger("renouvelable")

# Les treize pays de la region Core. L'ordre place les plus petits d'abord :
# une erreur de configuration se voit en trois minutes plutot qu'en trente.
CORE = ["BE", "NL", "SI", "SK", "CH", "AT", "HU", "HR", "CZ", "RO", "FR", "PL", "DE"]

# Correspondance pays -> zone de marche ENTSO-E, pour le recalage.
ZONES_ENTSOE = {
    "FR": "FR", "DE": "DE_LU", "BE": "BE", "NL": "NL", "AT": "AT",
    "CZ": "CZ", "PL": "PL", "SK": "SK", "HU": "HU", "SI": "SI",
    "HR": "HR", "RO": "RO", "CH": "CH",
}

# Quota quotidien de l'offre gratuite Open-Meteo, pour l'annonce de budget.
QUOTA_JOUR = 10_000


def jours_de(debut: date, fin: date) -> list[date]:
    return [debut + timedelta(days=i) for i in range((fin - debut).days + 1)]


# --------------------------------------------------------------------------
# Parc — un etat, pas une serie : ces deux etapes ignorent la periode
# --------------------------------------------------------------------------

def etape_parc_osm(cfg, pays: list[str], force: bool, sec: bool) -> None:
    if not force and m_parc.reference_path(cfg).exists():
        deja = pl.read_parquet(m_parc.reference_path(cfg))
        colonne = "boite" if "boite" in deja.columns else "pays"
        presents = set(deja.filter(pl.col("source") == "osm")[colonne].unique())
        pays = [p for p in pays if p not in presents]
        if not pays:
            log.info("[parc-osm]   deja complet — --force pour rappeler")
            return
        log.info("[parc-osm]   boites manquantes : %s", ", ".join(pays))
    if sec:
        log.info("[parc-osm]   %d boite(s) a interroger (2 requetes chacune)", len(pays))
        return
    t = time.time()
    df = m_parc.telecharger_osm(cfg, pays=pays)
    log.info("[parc-osm]   %d actifs, %.0f MW en %.0f s",
             df.height, df["puissance_mw"].sum(), time.time() - t)


def etape_parc_mastr(cfg, stichtag: str, force: bool, sec: bool) -> None:
    if not force and m_parc.reference_path(cfg).exists():
        deja = pl.read_parquet(m_parc.reference_path(cfg))
        if deja.filter(pl.col("source") == "mastr").height:
            log.info("[parc-mastr] deja present — --force pour rappeler")
            return
    if sec:
        log.info("[parc-mastr] export %s a telecharger (~2,5 Go)", stichtag)
        return
    t = time.time()
    df = m_parc.telecharger_mastr(cfg, stichtag=stichtag)
    mastr = df.filter(pl.col("source") == "mastr")
    log.info("[parc-mastr] %d unites, %.0f MW en %.0f s",
             mastr.height, mastr["puissance_mw"].sum(), time.time() - t)


# --------------------------------------------------------------------------
# Meteo — une journee par fichier, batch par batch
# --------------------------------------------------------------------------

def variables_de(profil: str) -> list[str]:
    """Jeu de variables meteo correspondant au profil demande."""
    return (m_meteo.VARIABLES_MINIMALES if profil == "minimal"
            else m_meteo.VARIABLES)


def budget_meteo(cfg, jours: list[date], profil: str) -> tuple[int, int, float]:
    """Journees restantes, cellules concernees, cout en appels de quota."""
    manquants = m_meteo.jours_manquants(cfg, jours)
    if not manquants:
        return 0, 0, 0.0
    actifs = m_parc.charger(cfg, au=max(manquants))
    n_cellules = m_meteo.cellules(actifs).height
    cout = m_meteo.poids_appels(n_cellules, len(manquants),
                                len(variables_de(profil)))
    return len(manquants), n_cellules, cout


def etape_meteo(cfg, jours: list[date], label: str, force: bool, sec: bool,
                profil: str = "minimal") -> bool:
    """Recupere la meteo du batch. Rend False si le quota a coupe la seance."""
    a_faire = jours if force else m_meteo.jours_manquants(cfg, jours)
    if not a_faire:
        log.info("[meteo]      %s | %d journee(s) deja en cache", label, len(jours))
        return True

    # Le parc est arrete a la FIN du batch : une unite mise en service en cours
    # de batch est ainsi presente pour tout le batch. L'approximation joue sur
    # quelques jours et evite de recalculer les cellules a chaque journee.
    actifs = m_parc.charger(cfg, au=max(a_faire))
    cellules = m_meteo.cellules(actifs)
    variables = variables_de(profil)
    cout = m_meteo.poids_appels(cellules.height, len(a_faire), len(variables))
    log.info("[meteo]      %s | %d/%d journee(s) · %d cellules · %d variables "
             "(%s) · ~%.0f appels", label, len(a_faire), len(jours),
             cellules.height, len(variables), profil, cout)
    if sec:
        return True

    for j in a_faire:
        if force:
            chemin = m_meteo.cache_path(cfg, j)
            if chemin.exists():
                chemin.unlink()
        t = time.time()
        try:
            df = m_meteo.recuperer(cfg, cellules, j, variables=variables)
        except m_meteo.QuotaEpuise as exc:
            log.warning("[meteo]      %s : %s", j, exc)
            return False
        log.info("[meteo]        %s -> %d lignes en %.0f s", j, df.height, time.time() - t)
    return True


# --------------------------------------------------------------------------
# ENTSO-E — production realisee, une journee et une zone a la fois
# --------------------------------------------------------------------------

def etape_entsoe(cfg, jours: list[date], pays: list[str], label: str,
                 force: bool, sec: bool) -> None:
    from fbpilot.ingest.entsoe_client import EntsoeSource, MissingApiKey
    from fbpilot.ingest.run import raw_path

    zones = [(c, ZONES_ENTSOE[c]) for c in pays if c in ZONES_ENTSOE]
    a_faire = [
        (j, zone) for j in jours for _, zone in zones
        if force or not raw_path(
            cfg, f"entsoe_generation__{zone.lower()}", pd.Timestamp(j, tz=cfg.market_tz)
        ).exists()
    ]
    if not a_faire:
        log.info("[entsoe]     %s | tout est deja en cache", label)
        return
    log.info("[entsoe]     %s | %d couple(s) journee x zone a recuperer",
             label, len(a_faire))
    if sec:
        return

    try:
        client = EntsoeSource(cfg)
    except MissingApiKey as exc:
        log.error("[entsoe]     %s — etape ignoree", exc)
        return

    ok = vide = erreur = 0
    for j, zone in a_faire:
        ts = pd.Timestamp(j, tz=cfg.market_tz)
        chemin = raw_path(cfg, f"entsoe_generation__{zone.lower()}", ts)
        try:
            res = client.fetch_generation(zone, ts)
            if res.df is None or res.df.empty:
                vide += 1
                continue
            chemin.parent.mkdir(parents=True, exist_ok=True)
            tmp = chemin.parent / f"{chemin.name}.tmp"
            # L'horodatage vit dans l'INDEX (nomme mtu_local par _finish) :
            # ecrire avec index=False le supprimerait purement, et le tableau
            # n'aurait plus aucune notion de temps. Ecriture atomique ensuite :
            # un lecteur ne doit jamais voir un parquet a moitie ecrit.
            res.df.reset_index().to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(chemin)
            ok += 1
        except Exception as exc:  # noqa: BLE001 - une zone qui echoue n'arrete rien
            erreur += 1
            log.warning("[entsoe]       %s %s : %s — %s", j, zone,
                        type(exc).__name__, str(exc)[:70])
        time.sleep(0.5)
    log.info("[entsoe]     %s | ok=%d vide=%d erreur=%d", label, ok, vide, erreur)


# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Recuperation des donnees de production renouvelable, par batch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--etape", required=True,
                   choices=["parc-osm", "parc-mastr", "meteo", "entsoe", "tout"])
    p.add_argument("--start", type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument("--end", type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument("--batch-days", type=int, default=7,
                   help="taille des lots temporels (defaut : 7)")
    p.add_argument("--pays", default=",".join(CORE),
                   help=f"codes separes par des virgules (defaut : {','.join(CORE)})")
    p.add_argument("--stichtag", default="20250701",
                   help="date de reference de l'export MaStR (AAAAMMJJ)")
    p.add_argument("--variables", default="minimal", choices=["minimal", "complet"],
                   help="minimal = les 3 variables du modele (defaut, 2,3x moins "
                        "de quota) ; complet = les 7, dont 4 de diagnostic")
    p.add_argument("--force", action="store_true",
                   help="rappelle meme si deja en cache")
    p.add_argument("--dry-run", action="store_true",
                   help="annonce ce qui serait fait, sans rien telecharger")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
    )
    cfg = load_config()
    pays = [x.strip().upper() for x in a.pays.split(",") if x.strip()]
    avec_periode = a.etape in ("meteo", "entsoe", "tout")

    if avec_periode and (a.start is None or a.end is None):
        p.error("--start et --end sont requis pour les etapes meteo, entsoe et tout")
    if a.start and a.end and a.end < a.start:
        p.error("--end est anterieur a --start")

    if a.etape in ("parc-osm", "tout"):
        etape_parc_osm(cfg, pays, a.force, a.dry_run)
    if a.etape in ("parc-mastr", "tout"):
        etape_parc_mastr(cfg, a.stichtag, a.force, a.dry_run)
    if not avec_periode:
        return

    batches = make_batches(a.start, a.end, a.batch_days)
    jours_total = jours_de(a.start, a.end)
    log.info("Periode %s -> %s | %d jour(s), %d batch(s) de %d",
             a.start, a.end, len(jours_total), len(batches), a.batch_days)

    if a.etape in ("meteo", "tout"):
        n_j, n_c, cout = budget_meteo(cfg, jours_total, a.variables)
        if n_j:
            seances = cout / QUOTA_JOUR
            log.info("Budget meteo : %d journee(s) restante(s) · %d cellules · "
                     "~%.0f appels", n_j, n_c, cout)
            log.info("             soit ~%.1f seance(s) de quota quotidien "
                     "(%d appels/jour). Volume estime : %.2f Go.",
                     seances, QUOTA_JOUR, n_j * n_c * 321 / 1e9)
            if seances > 1.5:
                log.warning("             Le quota coupera avant la fin. Le script "
                            "s'arretera proprement et reprendra ou il en est.")
        else:
            log.info("Budget meteo : tout est deja en cache")

    interrompu = False
    for i, (b_start, b_end) in enumerate(batches, 1):
        label = f"batch {i}/{len(batches)} [{b_start} -> {b_end}]"
        jours = jours_de(b_start, b_end)
        if a.etape in ("meteo", "tout") and not interrompu:
            if not etape_meteo(cfg, jours, label, a.force, a.dry_run, a.variables):
                interrompu = True
        if a.etape in ("entsoe", "tout"):
            etape_entsoe(cfg, jours, pays, label, a.force, a.dry_run)

    if interrompu:
        n_j, _, cout = budget_meteo(cfg, jours_total, a.variables)
        log.warning("Quota epuise. Il reste %d journee(s) de meteo (~%.0f appels, "
                    "~%.1f seance(s)). Relancer la MEME commande demain : "
                    "elle repartira exactement d'ici.", n_j, cout, cout / QUOTA_JOUR)
    else:
        log.info("Termine : %d batch(s).", len(batches))


if __name__ == "__main__":
    main()

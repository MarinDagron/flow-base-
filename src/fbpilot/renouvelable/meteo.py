"""Champs meteo : vent et rayonnement, aux emplacements du parc.

Une carte de production renouvelable n'a pas besoin d'une grille meteo dense.
Elle a besoin du vent et du rayonnement **la ou se trouvent les actifs**. On
agrege donc le parc sur une grille grossiere et on n'interroge que les cellules
occupees : sur les treize pays Core, cela divise le nombre de points par un
facteur important sans rien changer au resultat a 10 km d'agregation.

Source : **Open-Meteo Archive** (ERA5 / ERA5-Land). Retenue pour la premiere
carte parce qu'elle ne demande ni compte, ni cle, ni pile NetCDF, et qu'elle
accepte plusieurs points par requete. Mesure : trois points rendus en 1,5 s,
avec toutes les variables voulues sur la date cible.

Ses limites sont assumees et connues :

- **Maille 9 a 31 km**, la ou CERRA offrirait 5,5 km. Pour une carte agregee a
  10 km c'est la contrainte reelle sur la finesse, et il faut le dire.
- **API par point**, pas des grilles. Suffisant ici puisqu'on echantillonne aux
  emplacements du parc, insuffisant pour peindre un champ continu.

``FOURNISSEURS`` isole ce choix : brancher un backend CDS/CERRA revient a
ajouter une fonction rendant le meme tableau, sans toucher au reste.
"""

from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import polars as pl
import requests

from fbpilot.config import Config

log = logging.getLogger(__name__)

__all__ = [
    "VARIABLES", "VARIABLES_MINIMALES", "QuotaEpuise", "cellules", "recuperer",
    "charger", "cache_path",
    "poids_appels", "jours_manquants",
]


class QuotaEpuise(RuntimeError):
    """Le quota Open-Meteo est atteint et les reprises n'ont pas suffi.

    Distincte d'une erreur ordinaire : elle n'appelle ni correction ni
    diagnostic, seulement de la patience. Le pilote la rattrape pour s'arreter
    proprement en annoncant ce qui reste a faire, plutot que de derouler des
    centaines d'echecs.
    """

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
UA = "fb-core-pilot/0.1 (projet etudiant)"

# Le vent est demande a 100 m : c'est l'ordre de grandeur d'un moyeu moderne,
# et Open-Meteo le fournit NATIVEMENT. On evite ainsi l'extrapolation depuis
# 10 m par loi logarithmique, qui introduit une hypothese de rugosite dont on
# n'a aucune mesure.
VARIABLES = [
    "wind_speed_100m",
    "wind_speed_10m",
    "shortwave_radiation",         # GHI, plan horizontal
    "direct_normal_irradiance",    # DNI
    "diffuse_radiation",           # DHI
    "global_tilted_irradiance",    # GTI, plan incline -- voir INCLINAISON
    "temperature_2m",
]

# Les SEULES variables que le modele consomme (voir ``facteur``). Les quatre
# autres de ``VARIABLES`` ne servent qu'au diagnostic : elles sont affichees
# dans le notebook mais n'entrent dans aucun calcul.
#
# La distinction n'est pas cosmetique. Le quota Open-Meteo est pondere par le
# NOMBRE DE VARIABLES : demander sept variables au lieu de trois multiplie le
# cout par 2,3. Sur deux ans d'historique cela fait la difference entre ~110 et
# ~47 seances de quota quotidien. Pour une collecte de masse, on ne demande que
# le necessaire ; pour explorer une journee, le jeu complet ne coute rien.
VARIABLES_MINIMALES = [
    "wind_speed_100m",
    "global_tilted_irradiance",
    "temperature_2m",
]

# Le rayonnement sur plan incline est demande a la source plutot que calcule
# ici : cela evite d'implementer la position du soleil, donc une source
# d'erreur de plus. Contrepartie assumee : une seule inclinaison pour toute
# l'Europe, alors que l'optimum varie avec la latitude. 30 degres plein sud est
# la convention des installations europeennes au sol.
INCLINAISON = 30
AZIMUT = 0  # 0 = plein sud dans la convention Open-Meteo

# Pas d'echantillonnage meteo, en degres. 0,25 degre vaut ~28 km en latitude :
# c'est la maille d'ERA5, interroger plus fin n'apporterait aucune information
# supplementaire, seulement des requetes.
PAS_DEG = 0.25

# Open-Meteo accepte plusieurs coordonnees par requete, mais chaque point est
# decompte separement dans le quota : un lot de 100 points pese 100 appels, pas
# un seul. Un lot de 100 a declenche un HTTP 429 des la deuxieme requete.
# 50 points, avec une pause entre lots, tient sous la limite par minute.
LOT = 50

# Pause minimale entre deux lots. Le service gratuit borne le debit a 600
# points par minute : avec des lots de 50, cela impose cinq secondes entre deux
# envois, temps de reponse inclus. A 3 secondes on depassait la limite et l'on
# encaissait un HTTP 429 toutes les vingt requetes — soit vingt secondes de
# penalite chacune. Ralentir un peu va plus vite.
PAUSE_LOT = 4.0

# Sur un HTTP 429, on respecte l'en-tete Retry-After s'il est present, sinon on
# double l'attente a chaque essai.
ESSAIS = 5
ATTENTE_429 = 20.0


# Modele par defaut. La CONSTANTE existe pour que ``cache_path``, ``recuperer``
# et ``charger`` ne puissent pas diverger : la valeur par defaut de cache_path
# etait « openmeteo » quand les fichiers s'ecrivaient sous « era5_seamless »,
# de sorte qu'un appel sans modele explicite renvoyait un chemin inexistant —
# et que le ``--force`` du pilote ne supprimait jamais le cache qu'il visait.
MODELE_DEFAUT = "era5_seamless"


def cache_path(cfg: Config, jour: date, modele: str = MODELE_DEFAUT) -> Path:
    """Chemin du cache d'une journee. Un fichier par journee et par modele."""
    return cfg.root / "data" / "raw" / "meteo" / f"{modele}_{jour:%Y%m%d}.parquet"


def cellules(actifs: pl.DataFrame, pas: float = PAS_DEG) -> pl.DataFrame:
    """Cellules meteo occupees par le parc, une ligne par cellule.

    Rend ``cellule_lat``/``cellule_lon`` (le centre) pour chaque cellule
    contenant au moins un actif. Le meme tableau sert ensuite de cle de
    jointure entre le parc et la meteo.
    """
    return (
        actifs.with_columns(
            ((pl.col("lat") / pas).round() * pas).round(4).alias("cellule_lat"),
            ((pl.col("lon") / pas).round() * pas).round(4).alias("cellule_lon"),
        )
        .group_by("cellule_lat", "cellule_lon")
        .agg(pl.len().alias("actifs"), pl.col("puissance_mw").sum().alias("mw"))
        .sort("mw", descending=True)
    )


def rattacher(actifs: pl.DataFrame, pas: float = PAS_DEG) -> pl.DataFrame:
    """Ajoute a chaque actif la cellule meteo dont il depend."""
    return actifs.with_columns(
        ((pl.col("lat") / pas).round() * pas).round(4).alias("cellule_lat"),
        ((pl.col("lon") / pas).round() * pas).round(4).alias("cellule_lon"),
    )


def _lot(lats: list[float], lons: list[float], jour: date,
         modele: str, timeout_s: int, variables: list[str]) -> list[dict]:
    """Un lot de points pour une journee. Rend une liste de reponses."""
    params = {
        "latitude": ",".join(f"{x:.4f}" for x in lats),
        "longitude": ",".join(f"{x:.4f}" for x in lons),
        "start_date": jour.isoformat(),
        "end_date": jour.isoformat(),
        "hourly": ",".join(variables),
        "models": modele,
        "timezone": "UTC",
        # Sans cette unite, Open-Meteo rend des km/h : la courbe de puissance
        # eolienne recevrait des vitesses 3,6 fois trop grandes et tous les
        # parcs paraitraient a pleine charge.
        "wind_speed_unit": "ms",
        "tilt": INCLINAISON,
        "azimuth": AZIMUT,
    }
    attente = ATTENTE_429
    for essai in range(ESSAIS):
        r = requests.get(ARCHIVE, params=params, headers={"User-Agent": UA},
                         timeout=timeout_s)
        if r.status_code == 429:
            # Le service indique parfois lui-meme le delai a respecter.
            entete = r.headers.get("Retry-After")
            pause = float(entete) if entete and entete.isdigit() else attente
            log.warning("  quota atteint (429), pause de %.0f s "
                        "[essai %d/%d]", pause, essai + 1, ESSAIS)
            time.sleep(pause)
            attente *= 2
            continue
        r.raise_for_status()
        d = r.json()
        return d if isinstance(d, list) else [d]
    raise QuotaEpuise(
        f"quota Open-Meteo toujours atteint apres {ESSAIS} essais. "
        "Reprendre plus tard : le cache conserve les journees deja obtenues, "
        "et la reprise repart exactement ou elle s'est arretee."
    )


def recuperer(
    cfg: Config,
    grille: pl.DataFrame,
    jour: date,
    modele: str = MODELE_DEFAUT,
    timeout_s: int = 120,
    pause_s: float = PAUSE_LOT,
    variables: list[str] | None = None,
) -> pl.DataFrame:
    """Recupere la meteo horaire des cellules demandees, pour une journee.

    Le resultat est ecrit en cache : une journee ne se retelecharge pas. Le
    tableau est en format long — une ligne par cellule et par heure — ce qui
    se joint directement au parc et se filtre par instant.

    La correspondance entre le point demande et la maille rendue est etablie
    par l'ORDRE : Open-Meteo repond dans l'ordre des coordonnees soumises. Une
    premiere version appariait par proximite, via un produit cartesien de
    2 000 x 2 000 lignes — qui a fait tomber la machine sur une allocation de
    13 Mo. Un controle d'ecart garde le filet : si le service reordonnait un
    jour ses reponses, on s'en apercevrait au lieu de melanger les cellules.
    """
    chemin = cache_path(cfg, jour, modele)
    if chemin.exists():
        log.info("meteo %s deja en cache (%s)", jour, chemin.name)
        return pl.read_parquet(chemin)

    demandees = list(variables) if variables else VARIABLES
    lats = grille["cellule_lat"].to_list()
    lons = grille["cellule_lon"].to_list()
    morceaux: list[pl.DataFrame] = []
    n_lots = (len(lats) + LOT - 1) // LOT
    ecart_max = 0.0

    for i in range(0, len(lats), LOT):
        bloc_lat, bloc_lon = lats[i:i + LOT], lons[i:i + LOT]
        reponses = _lot(bloc_lat, bloc_lon, jour, modele, timeout_s, demandees)
        if len(reponses) != len(bloc_lat):
            raise RuntimeError(
                f"lot {i // LOT + 1} : {len(reponses)} reponses pour "
                f"{len(bloc_lat)} points demandes — appariement impossible"
            )
        lignes: list[dict] = []
        for rep, cl, co in zip(reponses, bloc_lat, bloc_lon, strict=True):
            ecart = max(abs((rep.get("latitude") or cl) - cl),
                        abs((rep.get("longitude") or co) - co))
            ecart_max = max(ecart_max, ecart)
            h = rep.get("hourly") or {}
            for k, t in enumerate(h.get("time") or []):
                ligne = {
                    "mtu_utc": t,
                    "cellule_lat": cl,
                    "cellule_lon": co,
                    "grille_lat": rep.get("latitude"),
                    "grille_lon": rep.get("longitude"),
                }
                for v in demandees:
                    serie = h.get(v) or []
                    ligne[v] = serie[k] if k < len(serie) else None
                lignes.append(ligne)
        # On convertit lot par lot : accumuler toutes les lignes en Python
        # avant de construire le tableau est ce qui saturait la memoire.
        morceaux.append(pl.DataFrame(lignes))
        log.info("  lot %d/%d : %d points", i // LOT + 1, n_lots, len(reponses))
        time.sleep(pause_s)

    if ecart_max > PAS_DEG:
        raise RuntimeError(
            f"ecart de {ecart_max:.2f} deg entre point demande et maille rendue, "
            f"superieur au pas ({PAS_DEG}) : l'ordre des reponses est douteux"
        )
    log.info("ecart max point demande / maille rendue : %.3f deg", ecart_max)

    df = pl.concat(morceaux, how="vertical_relaxed").with_columns(
        pl.col("mtu_utc").str.to_datetime("%Y-%m-%dT%H:%M").dt.replace_time_zone("UTC")
    )
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.parent / f"{chemin.name}.tmp"
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(chemin)
    # n_unique() sur la seule latitude compterait les paralleles, pas les
    # cellules : il faut le couple.
    n_cellules = df.select("cellule_lat", "cellule_lon").unique().height
    log.info("meteo ecrite : %s (%d lignes, %d cellules, %d heures)",
             chemin, df.height, n_cellules, df["mtu_utc"].n_unique())
    return df


def charger(cfg: Config, jour: date, modele: str = MODELE_DEFAUT) -> pl.DataFrame:
    """Relit la meteo en cache pour une journee."""
    chemin = cache_path(cfg, jour, modele)
    if not chemin.exists():
        raise FileNotFoundError(
            f"Meteo absente : {chemin}. Lancez d'abord `meteo.recuperer(...)`."
        )
    return pl.read_parquet(chemin)


def poids_appels(n_cellules: int, n_jours: int = 1,
                 n_variables: int | None = None) -> float:
    """Cout approximatif en « appels » au sens du quota Open-Meteo.

    L'offre gratuite ne compte pas les REQUETES mais les points : un lot de
    cinquante coordonnees pese cinquante fois, pondere par le nombre de
    variables demandees. C'est ce qui rend un historique long impraticable par
    cette voie, alors que le volume disque, lui, est negligeable (~320 octets
    par cellule-jour, soit moins d'un gigaoctet pour deux ans).
    """
    v = len(VARIABLES) if n_variables is None else n_variables
    return n_cellules * n_jours * v / 10.0


def jours_manquants(cfg: Config, jours, modele: str = MODELE_DEFAUT) -> list:
    """Parmi les journees demandees, celles qui ne sont pas deja en cache.

    L'idempotence porte sur la JOURNEE, jamais sur un nom de lot : c'est la
    lecon de l'audit de la couche processed, ou un simple changement de
    ``--batch-days`` avait suffi a dupliquer trente-trois journees.
    """
    return [j for j in jours if not cache_path(cfg, j, modele).exists()]

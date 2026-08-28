"""Couche de donnees du tableau de bord : chargement mis en cache, invalide
automatiquement des qu'une ingestion progresse.

Convention Streamlit : un parametre dont le nom commence par ``_`` n'entre pas
dans la cle de cache. ``Config`` porte un champ ``raw_meta: dict`` non
hachable -- on utilise donc ``_cfg`` partout.

Deux granularites de fraicheur, pas une seule :

- ``data_version(cfg)`` -- globale, sur le manifeste entier. Reservee au
  panneau lateral (etat de la collecte, toutes sources confondues).
- ``dataset_version(cfg, dataset)`` -- PAR DATASET, sur les fichiers Parquet
  de ce dataset seulement. C'est celle-ci que chaque onglet doit utiliser.

Piege reel rencontre : lier TOUS les caches a ``data_version`` (le manifeste
entier) les invalide tous des qu'une SEULE collecte ecrit une ligne -- ce qui
arrive toutes les 1-2 secondes pendant qu'un `fetch` tourne en arriere-plan.
Chaque rechargement de page recalculait alors tout depuis zero (shadow_prices,
final_domain, les cinq zones ENTSO-E...) au lieu de servir le cache, y compris
pour des onglets qui n'avaient rien a voir avec ce qui venait d'etre ecrit.
L'onglet Carte, dernier du script, n'avait jamais l'occasion de finir de
s'afficher : le symptome ("la carte ne charge pas") n'etait pas un bug de la
carte elle-meme, mais un cache qui recalculait sans fin sur des donnees sans
rapport.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from fbpilot.config import Config
from fbpilot.ingest.manifest import Manifest
from fbpilot.ingest.run import entsoe_dataset_name, load_raw
from fbpilot.normalize.schema import normalize_domain


def data_version(cfg: Config) -> str:
    """Cle de cache globale : change des que le manifeste est modifie."""
    path = cfg.manifest_path
    if not path.exists():
        return "vide"
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def dataset_version(cfg: Config, dataset: str) -> str:
    """Cle de cache PROPRE A UN DATASET : ne change que si SES fichiers
    changent, pas ceux d'un autre dataset ecrit au meme moment ailleurs."""
    base = cfg.raw_dir / dataset
    if not base.exists():
        return "absent"
    mtimes = [f.stat().st_mtime_ns for f in base.rglob("*.parquet")]
    if not mtimes:
        return "vide"
    return f"{max(mtimes)}:{len(mtimes)}"


def entsoe_version(cfg: Config, kind: str, zone: str) -> str:
    """Raccourci : ``dataset_version`` pour un indicateur ENTSO-E donne."""
    return dataset_version(cfg, entsoe_dataset_name(kind, zone))


@st.cache_data(show_spinner=False)
def manifest_summary_table(_cfg: Config, version: str) -> pd.DataFrame:
    """Etat du manifeste sous forme de tableau, pret pour st.dataframe."""
    manifest = Manifest(_cfg.manifest_path)
    rows = [
        {"dataset": dataset, "ok": counts.get("ok", 0), "vide": counts.get("empty", 0),
         "erreur": counts.get("error", 0)}
        for dataset, counts in sorted(manifest.summary().items())
    ]
    return pd.DataFrame(rows, columns=["dataset", "ok", "vide", "erreur"])


@st.cache_data(show_spinner=False)
def last_update(_cfg: Config, version: str) -> str | None:
    return Manifest(_cfg.manifest_path).last_fetched_at()


@st.cache_data(show_spinner=False)
def mois_disponibles(_cfg: Config, dataset: str, version: str) -> list[str]:
    """Mois presents dans la couche brute, du plus recent au plus ancien."""
    base = _cfg.raw_dir / dataset
    if not base.exists():
        return []
    return sorted(
        (d.name.removeprefix("month=") for d in base.glob("month=*") if d.is_dir()),
        reverse=True,
    )


# Colonnes suffisantes aux analyses A5 (decomposition du RAM, part d'AMR) et a
# la construction des cles. Les alias coexistent : `final_domain` a change de
# nomenclature en cours de collecte, et load_raw ignore celles qui manquent.
COLONNES_DOMAINE = [
    "mtu", "cnec_name", "cne_name", "contingency_name", "cont_name",
    "direction", "tso", "presolved",
    "fmax", "fref", "frm", "fav", "amr", "ram",
]


@st.cache_data(show_spinner="Chargement et normalisation...")
def load_normalized_jao(
    _cfg: Config, dataset: str, version: str, month: str | None = None,
    columns: list[str] | None = None, derniers_jours: int | None = None,
) -> pd.DataFrame | None:
    """Charge un dataset JAO brut et le normalise. ``None`` si rien n'a encore
    ete telecharge pour ce dataset.

    ``columns`` restreint les colonnes lues : un mois de ``final_domain``
    occupe 9,34 Go avec ses 70 colonnes contre 1,52 Go avec les 11 utiles, et
    se charge en 1,8 s au lieu de 33,9.

    ``month`` ("2025-06") borne le chargement. Le laisser a ``None`` charge
    TOUT le dataset, ce qui n'est raisonnable que pour les petits : sur
    ``final_domain`` cela represente 109,6 millions de lignes et 5,6 Go, et
    faisait tomber l'onglet A5 en ArrowMemoryError. Un mois suffit largement
    a des statistiques agregees, et l'onglet laisse choisir lequel.

    Reserve aux datasets JAO : ``normalize_domain`` suppose le schema JAO
    (colonne ``mtu``, alias connus dans ``COLUMN_ALIASES``). Les datasets
    ENTSO-E ne sont pas encore integres a la normalisation commune -- voir
    README, section "Suite", etape 3.
    """
    try:
        raw = load_raw(_cfg, dataset, month=month, columns=columns,
                       derniers_jours=derniers_jours)
    except FileNotFoundError:
        return None
    return normalize_domain(raw, market_tz=_cfg.market_tz)


@st.cache_data(show_spinner=False)
def load_entsoe_raw(_cfg: Config, kind: str, zone: str, version: str) -> pd.DataFrame | None:
    """Charge un dataset ENTSO-E brut (prices/load/generation/crossborder).

    Pas de ``normalize_domain`` ici : reserve au schema JAO. Les fichiers
    ENTSO-E sont deja propres a l'ecriture (``mtu_local``, ``zone``, valeurs),
    voir ``EntsoeSource._finish``.
    """
    try:
        return load_raw(_cfg, entsoe_dataset_name(kind, zone))
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def mean_crossborder_flow(
    _cfg: Config, version: str, from_zone: str, to_zone: str
) -> float | None:
    """Flux moyen (MW) de ``from_zone`` vers ``to_zone`` sur les jours collectes.

    Renvoie ``None``, jamais NaN, quand la donnee manque -- que ce soit parce
    que la colonne n'existe pas du tout (les deux TSO ne rapportent pas
    forcement la meme interconnexion sous ce endpoint : BE liste `DE_LU`,
    DE_LU ne liste pas `BE` en retour, cas reel observe sur ALEGrO) ou parce
    qu'elle existe mais n'est remplie d'aucune valeur exploitable. Un appelant
    qui ferait ``valeur or 0.0`` se ferait pieger par un NaN, qui est "vrai" en
    Python -- d'ou l'importance de ne jamais laisser sortir de NaN d'ici.
    """
    from fbpilot.dashboard.geo import crossborder_long

    df = load_entsoe_raw(_cfg, "crossborder", from_zone, version)
    if df is None:
        return None
    long = crossborder_long(df, from_zone)
    values = long.loc[long["to_zone"] == to_zone.upper(), "flow_mw"]
    mean_value = values.mean()
    return float(mean_value) if pd.notna(mean_value) else None

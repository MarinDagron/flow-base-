"""Frontieres nationales, pour donner un repere geographique aux cartes.

Un semis de postes dessine bien la silhouette de l'Europe, mais on ne sait pas
lire OU tombe une contrainte sans trait de cote ni frontiere. Ce module fournit
ce fond de carte.

Source : **Natural Earth**, echelle 1:50 m, jeu ``admin_0_countries``. Deux
raisons de le preferer aux alternatives :

1. **Domaine public.** Aucune attribution requise, aucune clause de partage a
   l'identique — contrairement aux postes OSM sous ODbL, dont l'attribution
   doit figurer sur chaque figure diffusee.
2. **Aucune dependance lourde.** Le GeoJSON se lit avec la bibliotheque
   standard et se trace avec ``ax.plot``. Installer *cartopy* ou *geopandas*
   supposerait les binaires GEOS/PROJ, penibles sous Windows, pour un service
   qui se reduit ici a tracer des polygones en coordonnees geographiques.

L'echelle 1:50 m est un choix : le 1:110 m (600 Ko) efface la Slovenie et le
Luxembourg, le 1:10 m (4,7 Mo) apporte un detail cotier invisible a l'echelle
continentale. 1,0 Mo au telechargement, ~1,5 Mo en cache.

Le cache suit la meme convention que ``geo.osm`` : un parquet dans
``data/reference/``, ecrit atomiquement, relu ensuite sans reseau.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import polars as pl
import requests

from fbpilot.config import Config

log = logging.getLogger(__name__)

__all__ = ["telecharger", "charger", "tracer", "EUROPE"]

SOURCE = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_50m_admin_0_countries.geojson"
)

# Emprise de conservation, volontairement large : on filtre au trace, pas au
# cache. Reduire ici obligerait a retelecharger pour toute carte plus large.
EUROPE = (33.0, -13.0, 72.0, 42.0)  # sud, ouest, nord, est


def reference_path(cfg: Config) -> Path:
    return cfg.root / "data" / "reference" / "frontieres_ne50m.parquet"


def _anneaux(geom: dict) -> list[list[list[float]]]:
    """Anneaux exterieurs d'une geometrie GeoJSON.

    Les anneaux interieurs (trous : enclaves, lacs) sont ecartes. A l'echelle
    continentale ils ne se voient pas, et les garder doublerait le volume.
    """
    t = geom.get("type")
    if t == "Polygon":
        return [geom["coordinates"][0]]
    if t == "MultiPolygon":
        return [p[0] for p in geom["coordinates"]]
    return []


def telecharger(cfg: Config, emprise: tuple[float, float, float, float] = EUROPE) -> pl.DataFrame:
    """Telecharge les frontieres, restreint a l'emprise, et ecrit le cache."""
    log.info("telechargement Natural Earth 1:50m...")
    r = requests.get(SOURCE, timeout=120)
    r.raise_for_status()
    fc = json.loads(r.text)

    s, w, n, e = emprise
    lignes: list[dict] = []
    for feat in fc.get("features", []):
        props = feat.get("properties", {})
        nom = props.get("NAME") or props.get("ADMIN") or "?"
        # Natural Earth ecrit « -99 » — et non une valeur vide — dans ISO_A2
        # pour la France, la Norvege et le Kosovo, dont le code vit dans
        # ISO_A2_EH. Un simple `or` ne bascule pas, « -99 » etant une chaine
        # non vide : la France se retrouvait sans code pays.
        iso = props.get("ISO_A2")
        if not iso or iso == "-99":
            iso = props.get("ISO_A2_EH")
        if not iso or iso == "-99":
            iso = "??"
        for i, anneau in enumerate(_anneaux(feat.get("geometry") or {})):
            lons = [float(p[0]) for p in anneau]
            lats = [float(p[1]) for p in anneau]
            # Un anneau est garde des qu'il touche l'emprise : le rogner
            # couperait les traits en plein milieu, matplotlib s'en charge
            # proprement via set_xlim/set_ylim.
            if max(lons) < w or min(lons) > e or max(lats) < s or min(lats) > n:
                continue
            lignes.append(
                {"pays": nom, "iso": iso, "anneau": i, "lon": lons, "lat": lats}
            )

    df = pl.DataFrame(lignes)
    chemin = reference_path(cfg)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.parent / f"{chemin.name}.tmp"
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(chemin)
    log.info(
        "frontieres ecrites : %s (%d anneaux, %d pays)",
        chemin,
        df.height,
        df["pays"].n_unique(),
    )
    return df


def charger(cfg: Config, telecharger_si_absent: bool = True) -> pl.DataFrame:
    """Relit le cache, en le constituant au premier appel si besoin."""
    chemin = reference_path(cfg)
    if not chemin.exists():
        if not telecharger_si_absent:
            raise FileNotFoundError(f"Frontieres absentes : {chemin}")
        return telecharger(cfg)
    return pl.read_parquet(chemin)


def _rayon_croise(lat: float, lon: float, lons, lats) -> bool:
    """Test point-dans-polygone par lancer de rayon.

    Compte les intersections d'un rayon horizontal partant du point avec les
    aretes de l'anneau : un nombre impair signifie que le point est dedans.
    Ecrit a la main plutot qu'importe de shapely, qui exigerait les binaires
    GEOS pour un test qui tient en dix lignes.
    """
    dedans = False
    n = len(lons)
    j = n - 1
    for i in range(n):
        yi, yj = lats[i], lats[j]
        if (yi > lat) != (yj > lat):
            xi, xj = lons[i], lons[j]
            if lon < xi + (lat - yi) / (yj - yi) * (xj - xi):
                dedans = not dedans
        j = i
    return dedans


def pays_de(frontieres: pl.DataFrame, lat, lon,
            rattacher_mer: bool = True) -> list[str | None]:
    """Code ISO du pays contenant chaque point, ou ``None`` en mer.

    Necessaire des lors que le pays sert a autre chose qu'un libelle : les
    boites de requete debordent largement sur les voisins, et un parc espagnol
    compte comme francais fausserait tout recalage par zone.

    Un parc EN MER rend ``None`` — c'est correct et il faut le traiter comme
    tel : l'eolien offshore appartient a une zone de marche, pas a un polygone
    terrestre. ``rattacher_offshore`` s'en charge par proximite.
    """
    import numpy as np

    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    out: list[str | None] = [None] * len(lat)

    # Pre-filtre par boite englobante : sans lui, chaque point serait teste
    # contre les 227 anneaux du referentiel.
    anneaux = []
    for r in frontieres.iter_rows(named=True):
        lons, lats = r["lon"], r["lat"]
        anneaux.append(
            (r["iso"], min(lons), max(lons), min(lats), max(lats), lons, lats)
        )

    for k in range(len(lat)):
        y, x = lat[k], lon[k]
        for iso, wmin, wmax, smin, smax, lons, lats in anneaux:
            if x < wmin or x > wmax or y < smin or y > smax:
                continue
            if _rayon_croise(y, x, lons, lats):
                out[k] = iso
                break

    if rattacher_mer and any(v is None for v in out):
        out = _rattacher_littoral(anneaux, lat, lon, out)
    return out


def _rattacher_littoral(anneaux, lat, lon, out) -> list[str | None]:
    """Rattache les points en mer au littoral le plus proche.

    L'eolien offshore appartient a une zone de marche, pas a un polygone
    terrestre : le laisser sans pays l'exclurait du recalage, alors qu'il pese
    lourd (Fecamp, Saint-Brieuc, Saint-Nazaire depassent chacun 480 MW).
    On prend le sommet d'anneau le plus proche, ce qui suffit : un parc
    offshore est a quelques dizaines de kilometres de sa cote.
    """
    import numpy as np

    manquants = [k for k, v in enumerate(out) if v is None]
    if not manquants:
        return out
    sommets_lon, sommets_lat, sommets_iso = [], [], []
    for iso, _, _, _, _, lons, lats in anneaux:
        sommets_lon.extend(lons)
        sommets_lat.extend(lats)
        sommets_iso.extend([iso] * len(lons))
    slon = np.asarray(sommets_lon)
    slat = np.asarray(sommets_lat)
    for k in manquants:
        # Distance euclidienne en degres, corrigee en longitude : suffisante
        # pour departager des cotes distantes de centaines de kilometres.
        dx = (slon - lon[k]) * np.cos(np.radians(lat[k]))
        dy = slat - lat[k]
        out[k] = sommets_iso[int(np.argmin(dx * dx + dy * dy))]
    return out


def tracer(
    ax,
    frontieres: pl.DataFrame,
    couleur: str = "#9FB0BA",
    terre: str | None = "#FFFFFF",
    mer: str | None = "#E7EEF2",
    lw: float = 0.6,
    zorder: float = 0.5,
) -> None:
    """Trace les frontieres sur un axe matplotlib.

    Convention cartographique : la **mer** teinte le fond de l'axe, les
    **terres** sont peintes en blanc par-dessus. L'inverse — terres grisees sur
    fond blanc — a ete essaye puis abandonne : le gris des terres se
    rapprochait trop de celui des postes, qui devenaient illisibles. Ici les
    donnees se detachent sur du blanc, et la cote reste visible par contraste.

    ``zorder`` bas par defaut : le fond passe DERRIERE les postes et les
    contraintes. ``terre=None`` ou ``mer=None`` desactive l'aplat correspondant.
    """
    if mer:
        ax.set_facecolor(mer)
    for r in frontieres.iter_rows(named=True):
        lon, lat = r["lon"], r["lat"]
        if terre:
            ax.fill(lon, lat, color=terre, zorder=zorder, linewidth=0)
        ax.plot(lon, lat, color=couleur, lw=lw, zorder=zorder + 0.1)

"""Couches cartographiques de l'onglet Atlas.

Ce module construit les COUCHES ; ``app.py`` ne fait que les assembler et
poser les commandes. C'est la meme separation que le reste du tableau de bord :
aucune logique n'est dupliquee ici, tout vient de ``fbpilot.renouvelable``,
``fbpilot.geo`` et de la couche brute.

Sept couches, de trois natures differentes, et la distinction gouverne le
rendu :

``vent``, ``rayonnement``
    Champs meteo, definis sur les cellules occupees par le parc. Ce sont des
    grandeurs PHYSIQUES : on les interpole entre cellules, cela a un sens.

``solaire``, ``eolien``, ``renouvelable``
    Production modelisee, agregee puis lissee. Ce sont des grandeurs
    EXTENSIVES : lisser conserve le total mais etale la localisation. Une zone
    coloree ne dit pas « il y a un parc ici » mais « il y a du parc dans les
    environs ».

``cnec``, ``cnec_actifs``
    Ouvrages ponctuels et lineaires, jamais interpoles. Les tracer autrement
    que par des segments serait leur preter une etendue qu'ils n'ont pas.

Le fond de carte est trace en traits, sans tuiles : le projet n'appelle aucun
serveur de tuiles, ce qui evite le *tile leeching* et laisse l'application
fonctionner hors ligne.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl

from fbpilot.config import Config
from fbpilot.geo import frontieres, match, osm
from fbpilot.renouvelable import facteur, grille, meteo, parc

__all__ = [
    "COUCHES",
    "EMPRISE",
    "jours_meteo",
    "jours_cnec",
    "champ_couche",
    "segments_cnec",
    "figure_atlas",
]

# Emprise par defaut : la region Core et ses voisins immediats.
EMPRISE = (42.0, -5.0, 56.0, 26.0)

# Une couche = un libelle, une nature, une unite, une palette. La nature
# commande le rendu ; l'unite commande la legende.
COUCHES: dict[str, dict] = {
    "vent": {
        "libelle": "Vent a 100 m",
        "nature": "meteo",
        "colonne": "wind_speed_100m",
        "unite": "m/s",
        "palette": "Teal",
    },
    "rayonnement": {
        "libelle": "Rayonnement (plan incline)",
        "nature": "meteo",
        "colonne": "global_tilted_irradiance",
        "unite": "W/m2",
        "palette": "YlOrBr",
    },
    "solaire": {
        "libelle": "Production solaire",
        "nature": "production",
        "filiere": "solaire",
        "unite": "MW / 1 000 km2",
        "palette": "YlOrBr",
    },
    "eolien": {
        "libelle": "Production eolienne",
        "nature": "production",
        "filiere": "eolien",
        "unite": "MW / 1 000 km2",
        "palette": "Teal",
    },
    "renouvelable": {
        "libelle": "Production renouvelable (total)",
        "nature": "production",
        "filiere": None,  # les deux filieres additionnees
        "unite": "MW / 1 000 km2",
        "palette": "Turbo",
    },
}


def _dossier_meteo(cfg: Config) -> Path:
    return cfg.root / "data" / "raw" / "meteo"


def jours_meteo(cfg: Config) -> list[dt.date]:
    """Journees pour lesquelles la meteo est en cache.

    Les couches meteo et production n'existent que ces jours-la. Le selecteur
    de date s'y restreint : proposer une journee sans donnee produirait une
    carte vide sans expliquer pourquoi.
    """
    dossier = _dossier_meteo(cfg)
    if not dossier.exists():
        return []
    jours = []
    for f in dossier.glob("*.parquet"):
        try:
            jours.append(dt.datetime.strptime(f.stem[-8:], "%Y%m%d").date())
        except ValueError:
            continue
    return sorted(set(jours))


def jours_cnec(cfg: Config) -> tuple[dt.date, dt.date] | None:
    """Bornes de la periode couverte par les prix ombres."""
    from fbpilot import explore as ex

    refs = ex.files_for(cfg, "shadow_prices", "raw")
    if not refs:
        return None
    return min(r.start for r in refs), max(r.end for r in refs)


def champ_couche(
    cfg: Config,
    couche: str,
    jour: dt.date,
    heure: int,
    emprise: tuple[float, float, float, float] = EMPRISE,
    pas_deg: float = 0.05,
    lissage_km: float = 18.0,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Champ 2D d'une couche continue, pret pour un ``go.Heatmap``.

    Rend ``None`` si la donnee du jour manque, plutot que de lever : une
    couche absente doit pouvoir se signaler sans faire tomber la carte.
    """
    spec = COUCHES[couche]
    instant = dt.datetime(jour.year, jour.month, jour.day, heure, tzinfo=dt.UTC)
    try:
        m = meteo.charger(cfg, jour)
    except FileNotFoundError:
        return None

    if spec["nature"] == "meteo":
        mi = m.filter(pl.col("mtu_utc") == instant)
        if mi.height == 0:
            return None
        # Les cellules meteo forment deja une grille reguliere : on les lisse
        # peu, juste assez pour combler l'intervalle entre deux cellules.
        return grille.champ_lisse(
            mi.rename({"cellule_lat": "maille_lat", "cellule_lon": "maille_lon"}),
            spec["colonne"], emprise, pas_deg=pas_deg, sigma_km=lissage_km,
        )

    mailles = _mailles_production(cfg, jour, instant)
    if mailles is None:
        return None
    if spec["filiere"]:
        mailles = mailles.filter(pl.col("filiere") == spec["filiere"])
    if mailles.height == 0:
        return None
    somme = (
        mailles.group_by("maille_lat", "maille_lon")
        .agg(pl.col("mw_recale").sum().alias("mw"))
    )
    return grille.champ_lisse(somme, "mw", emprise, pas_deg=pas_deg,
                              sigma_km=lissage_km)


def _mailles_production(
    cfg: Config, jour: dt.date, instant: dt.datetime
) -> pl.DataFrame | None:
    """Production modelisee par maille, recalee sur ENTSO-E si possible.

    Le recalage est tente mais non exige : sans production realisee pour la
    journee, on rend le modele brut plutot que rien, et l'onglet le signale.
    """
    from fbpilot.renouvelable import recalage

    try:
        actifs = meteo.rattacher(parc.charger(cfg, au=jour))
        m = facteur.appliquer(meteo.charger(cfg, jour))
        prod = grille.producible(actifs, m, instant)
    except (FileNotFoundError, KeyError, ValueError):
        return None

    mailles = grille.agreger(prod)
    zones = {
        "FR": "FR", "DE": "DE_LU", "BE": "BE", "NL": "NL", "AT": "AT",
        "CZ": "CZ", "PL": "PL", "SK": "SK", "HU": "HU", "SI": "SI",
        "HR": "HR", "RO": "RO", "CH": "CH",
    }
    try:
        obs = recalage.charger_observe(cfg, jour, zones)
        f = recalage.facteurs(prod, obs, instant)
        return recalage.appliquer(mailles, f)
    except Exception:  # noqa: BLE001 - le recalage est un bonus, pas une exigence
        return mailles.with_columns(pl.col("mw_produit").alias("mw_recale"))


def segments_cnec(
    cfg: Config, jour: dt.date, heure: int, actifs_seulement: bool = True,
    eps: float = 0.01,
) -> pl.DataFrame | None:
    """CNEC geolocalises de l'heure, avec leur prix ombre.

    ``actifs_seulement`` distingue les deux couches demandees : tous les CNEC
    publies dans les prix ombres de l'heure, ou seulement ceux dont le prix
    depasse ``eps`` — c'est-a-dire ceux qui ont EFFECTIVEMENT contraint le
    marche a cet instant.
    """
    from fbpilot import explore as ex

    try:
        sp = ex.load(cfg, "shadow_prices", layer="raw", start=jour, end=jour,
                     columns=["mtu", "cnec_name", "tso", "shadow_price"])
    except Exception:  # noqa: BLE001 - journee absente : couche vide, pas d'erreur
        return None
    if sp.height == 0:
        return None

    sp = sp.with_columns(
        pl.col("mtu").dt.convert_time_zone("UTC").dt.hour().alias("_h")
    ).filter(pl.col("_h") == heure)
    if actifs_seulement:
        sp = sp.filter(pl.col("shadow_price") > eps)
    if sp.height == 0:
        return None

    agg = (
        sp.group_by("cnec_name")
        .agg(pl.col("shadow_price").max(), pl.col("tso").first())
        .sort("shadow_price", descending=True)
    )
    geo = match.geocoder_cnec(cfg, agg)
    return geo.filter(pl.col("geocode"))


def _traces_fond(fond: pl.DataFrame) -> list[go.Scatter]:
    """Frontieres en un seul trace, separees par des NaN.

    Un trace par anneau donnerait 227 traces et une legende illisible ; les
    valeurs manquantes coupent la ligne sans multiplier les objets.
    """
    lons: list[float | None] = []
    lats: list[float | None] = []
    for r in fond.iter_rows(named=True):
        lons.extend([*r["lon"], None])
        lats.extend([*r["lat"], None])
    return [
        go.Scatter(
            x=lons, y=lats, mode="lines",
            line={"color": "#9FB0BA", "width": 0.8},
            hoverinfo="skip", showlegend=False, name="frontieres",
        )
    ]


def figure_atlas(
    cfg: Config,
    jour: dt.date,
    heure: int,
    couche_fond: str | None,
    montrer_cnec: bool,
    cnec_actifs_seulement: bool,
    emprise: tuple[float, float, float, float] = EMPRISE,
    saturation: float = 99.0,
) -> tuple[go.Figure, dict]:
    """Construit la carte. Rend la figure et un compte rendu de ce qui manque."""
    s, w, n, e = emprise
    fig = go.Figure()
    notes: dict[str, str] = {}

    if couche_fond:
        champ = champ_couche(cfg, couche_fond, jour, heure, emprise)
        if champ is None:
            notes[couche_fond] = "donnee absente pour cette journee"
        else:
            valeurs, (x0, x1, y0, y1) = champ
            spec = COUCHES[couche_fond]
            positifs = valeurs[valeurs > 0]
            vmax = float(np.percentile(positifs, saturation)) if positifs.size else 1.0
            # Sous le seuil, on n'affiche RIEN : le fond de carte doit rester
            # lisible la ou il n'y a pas de donnee, faute de quoi on ne
            # distingue plus « zero » de « pas de donnee ».
            seuil = vmax * 0.01
            z = np.where(valeurs > seuil, valeurs, np.nan)
            fig.add_trace(
                go.Heatmap(
                    z=z,
                    x=np.linspace(x0, x1, z.shape[1]),
                    y=np.linspace(y0, y1, z.shape[0]),
                    colorscale=spec["palette"], zmin=0, zmax=vmax,
                    zsmooth="best",  # interpolation : plus de mosaique de pixels
                    colorbar={"title": spec["unite"], "thickness": 14},
                    hovertemplate=f"%{{z:.1f}} {spec['unite']}<extra></extra>",
                    name=spec["libelle"],
                )
            )

    for trace in _traces_fond(frontieres.charger(cfg)):
        fig.add_trace(trace)

    if montrer_cnec:
        cnec = segments_cnec(cfg, jour, heure, cnec_actifs_seulement)
        if cnec is None or cnec.height == 0:
            notes["cnec"] = (
                "aucun CNEC actif geolocalise a cette heure"
                if cnec_actifs_seulement else "aucun CNEC a cette heure"
            )
        else:
            fig.add_traces(_traces_cnec(cnec))
            notes["cnec_n"] = f"{cnec.height} CNEC traces"

    fig.update_layout(
        height=640, margin={"l": 10, "r": 10, "t": 30, "b": 10},
        plot_bgcolor="#EEF3F5", paper_bgcolor="white",
        legend={"orientation": "h", "y": -0.08},
        title=f"{jour:%d/%m/%Y} {heure:02d}:00 UTC",
    )
    fig.update_xaxes(range=[w, e], title="longitude", showgrid=False, zeroline=False)
    # scaleanchor : sans lui l'Europe apparait horizontalement etiree, un degre
    # de longitude valant moins qu'un degre de latitude a nos latitudes.
    fig.update_yaxes(
        range=[s, n], title="latitude", showgrid=False, zeroline=False,
        scaleanchor="x", scaleratio=1 / np.cos(np.radians((s + n) / 2)),
    )
    return fig, notes


def _traces_cnec(cnec: pl.DataFrame) -> list[go.Scatter]:
    """Segments des CNEC, epaisseur croissante avec le prix ombre."""
    pmax = max(float(cnec["shadow_price"].max() or 1.0), 1e-6)
    lignes: list[go.Scatter] = []
    xs: list[float | None] = []
    ys: list[float | None] = []
    survol: list[str] = []
    px: list[float] = []
    py: list[float] = []

    for r in cnec.iter_rows(named=True):
        degenere = r["cle_a"] == r["cle_b"]
        etiquette = (
            f"{r['cnec_name'].strip()}<br>{r['tso']} · "
            f"{r['shadow_price']:.1f} EUR/MWh<br>"
            f"{osm.nom_affichage(r['osm_a'] or '')}"
            + ("" if degenere else f" → {osm.nom_affichage(r['osm_b'] or '')}")
        )
        if not degenere:
            xs.extend([r["lon_a"], r["lon_b"], None])
            ys.extend([r["lat_a"], r["lat_b"], None])
        px.append((r["lon_a"] + r["lon_b"]) / 2)
        py.append((r["lat_a"] + r["lat_b"]) / 2)
        survol.append(etiquette)

    if xs:
        lignes.append(
            go.Scatter(
                x=xs, y=ys, mode="lines",
                line={"color": "#8E2F22", "width": 2},
                hoverinfo="skip", name="CNEC", showlegend=True,
            )
        )
    # Un point au milieu porte l'infobulle et la taille : sur un segment, le
    # survol ne fonctionne qu'au pixel pres, et un ouvrage tres actif mais
    # court resterait invisible.
    lignes.append(
        go.Scatter(
            x=px, y=py, mode="markers",
            marker={
                "size": 8 + 22 * (cnec["shadow_price"].to_numpy() / pmax),
                "color": cnec["shadow_price"].to_list(),
                "colorscale": "Reds", "opacity": 0.85,
                "line": {"color": "#8E2F22", "width": 1},
                "showscale": False,
            },
            text=survol, hovertemplate="%{text}<extra></extra>",
            name="prix ombre", showlegend=True,
        )
    )
    return lignes

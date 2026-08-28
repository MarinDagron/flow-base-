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
    "cnec_du_jour",
    "COUCHES_ZONE",
    "valeurs_zone",
    "etat_cnec",
    "ETATS",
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


# Grandeurs definies PAR ZONE DE MARCHE, et non en tout point. Elles se
# peignent par aplat sur le polygone du pays : les interpoler suggererait une
# variation continue a l'interieur d'une zone, alors qu'un prix zonal est le
# meme partout dans la zone — c'est toute la definition d'une zone de marche.
COUCHES_ZONE: dict[str, dict] = {
    "prix": {
        "libelle": "Prix spot (day-ahead)",
        "unite": "EUR/MWh",
        "palette": "RdYlBu_r",
        "divergente": False,
    },
    "position": {
        "libelle": "Position nette",
        "unite": "MW",
        "palette": "RdBu_r",
        # Le zero a un sens : exportateur d'un cote, importateur de l'autre.
        # L'echelle doit donc etre centree, sans quoi la couleur du milieu
        # tomberait sur une valeur arbitraire.
        "divergente": True,
    },
}

# Zones du fichier `net_positions` qui ne sont pas des pays : hubs virtuels et
# frontieres ALEGrO. Elles n'ont pas de polygone et ne se peignent pas.
_NON_PAYS = {"ALBE", "ALDE"}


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


# Etat d'un CNEC a un instant, du plus general au plus contraignant. L'ordre
# compte : il gouverne l'empilement des traces, un CNEC actif devant rester
# visible par-dessus les centaines de CNEC simplement publies.
ETATS: dict[str, dict] = {
    "publie": {
        "libelle": "Publie",
        "couleur": "#9AAAB4",
        "aide": "Present au domaine final, sans contrainte active.",
    },
    "presolve": {
        "libelle": "Presolve",
        "couleur": "#E08A2B",
        "aide": "Retenu apres presolve : non redondant, donc susceptible de "
                "contraindre. C'est le vivier des contraintes actives.",
    },
    "actif": {
        "libelle": "Actif (congestionne)",
        "couleur": "#B32D1E",
        "aide": "Prix ombre strictement positif : la contrainte a EFFECTIVEMENT "
                "borne le marche a cette heure.",
    },
}


def cnec_du_jour(cfg: Config, jour: dt.date) -> pl.DataFrame | None:
    """Tous les CNEC publies de la journee, geocodes une fois pour toutes.

    Le geocodage coute ~3 s pour 606 noms et ne depend PAS de l'heure : le
    sortir de la boucle horaire est ce qui rend le curseur utilisable. Mesure
    sur le 1er juin 2025 : 555 CNEC localises sur 606, soit 92 %.
    """
    from fbpilot import explore as ex

    try:
        fd = ex.load(cfg, "final_domain", layer="raw", start=jour, end=jour,
                     columns=["cne_name"])
    except Exception:  # noqa: BLE001 - journee absente : couche vide, pas d'erreur
        return None
    if fd.height == 0:
        return None
    noms = fd.select("cne_name").unique()
    geo = match.geocoder_cnec(cfg, noms, colonne="cne_name")
    return geo.filter(pl.col("geocode"))


def etat_cnec(
    cfg: Config, jour: dt.date, heure: int, eps: float = 0.01
) -> pl.DataFrame | None:
    """CNEC de l'heure, avec leur etat et leur prix ombre.

    Trois etats emboites : tout CNEC est ``publie``, certains sont
    ``presolve``, et parmi eux ceux dont le prix ombre est positif sont
    ``actif``. On ne garde que le plus contraignant par ouvrage.
    """
    from fbpilot import explore as ex

    base = cnec_du_jour(cfg, jour)
    if base is None or base.height == 0:
        return None

    try:
        fd = ex.load(cfg, "final_domain", layer="raw", start=jour, end=jour,
                     columns=["mtu", "cne_name", "tso", "presolved"])
    except Exception:  # noqa: BLE001
        return None
    fd = fd.with_columns(
        pl.col("mtu").dt.convert_time_zone("UTC").dt.hour().alias("_h")
    ).filter(pl.col("_h") == heure)
    if fd.height == 0:
        return None
    heure_ci = (
        fd.group_by("cne_name")
        .agg(pl.col("presolved").any(), pl.col("tso").first())
    )

    # Le prix ombre vient d'un AUTRE jeu : final_domain ne le porte pas.
    prix = pl.DataFrame(
        schema={"cne_name": pl.String, "shadow_price": pl.Float64}
    )
    try:
        sp = ex.load(cfg, "shadow_prices", layer="raw", start=jour, end=jour,
                     columns=["mtu", "cnec_name", "shadow_price"])
        sp = sp.with_columns(
            pl.col("mtu").dt.convert_time_zone("UTC").dt.hour().alias("_h")
        ).filter(pl.col("_h") == heure)
        if sp.height:
            prix = (
                sp.group_by("cnec_name").agg(pl.col("shadow_price").max())
                .rename({"cnec_name": "cne_name"})
            )
    except Exception:  # noqa: BLE001 - sans prix ombre, aucun CNEC n'est « actif »
        pass

    out = (
        base.join(heure_ci, on="cne_name", how="inner")
        .join(prix, on="cne_name", how="left")
        .with_columns(pl.col("shadow_price").fill_null(0.0))
        .with_columns(
            pl.when(pl.col("shadow_price") > eps).then(pl.lit("actif"))
            .when(pl.col("presolved")).then(pl.lit("presolve"))
            .otherwise(pl.lit("publie"))
            .alias("etat")
        )
    )
    return out


def valeurs_zone(
    cfg: Config, quoi: str, jour: dt.date, heure: int
) -> dict[str, float] | None:
    """Valeur zonale a l'heure demandee, par code pays ISO.

    Les deux sources ont des formes opposees. ``net_positions`` est LARGE — une
    colonne par zone — tandis que les prix vivent dans un fichier par zone. On
    ramene les deux au meme dictionnaire.

    A partir du 1er octobre 2025 ces jeux passent au quart d'heure ; on moyenne
    sur l'heure pour rester joignable a la meteo, qui reste horaire.
    """
    from fbpilot import explore as ex

    if quoi == "position":
        try:
            df = ex.load(cfg, "net_positions", layer="raw", start=jour, end=jour)
        except Exception:  # noqa: BLE001 - journee absente : couche vide
            return None
        if df.height == 0:
            return None
        df = df.with_columns(
            pl.col("mtu").dt.convert_time_zone("UTC").dt.hour().alias("_h")
        ).filter(pl.col("_h") == heure)
        if df.height == 0:
            return None
        out = {}
        for c in df.columns:
            if c.startswith("_") or c in {"mtu"} or c in _NON_PAYS:
                continue
            # Les hubs virtuels portent un underscore (DE_NO2_BigHub) ; seul
            # DE_LU est une vraie zone a deux lettres composee.
            iso = "DE" if c == "DE_LU" else c
            if len(iso) != 2:
                continue
            v = df[c].mean()
            if v is not None:
                out[iso] = float(v)
        return out or None

    zones = {
        "FR": "FR", "DE": "DE_LU", "BE": "BE", "NL": "NL", "AT": "AT",
        "CZ": "CZ", "PL": "PL", "SK": "SK", "HU": "HU", "SI": "SI",
        "HR": "HR", "RO": "RO", "CH": "CH",
    }
    out = {}
    for iso, zone in zones.items():
        try:
            df = ex.load(cfg, f"entsoe_prices__{zone.lower()}", layer="raw",
                         start=jour, end=jour,
                         columns=["mtu_local", "price_eur_mwh"])
        except Exception:  # noqa: BLE001 - zone non collectee : simplement absente
            continue
        if df.height == 0:
            continue
        df = df.with_columns(
            pl.col("mtu_local").dt.convert_time_zone("UTC").dt.hour().alias("_h")
        ).filter(pl.col("_h") == heure)
        if df.height:
            v = df["price_eur_mwh"].mean()
            if v is not None:
                out[iso] = float(v)
    return out or None


def _traces_zone(fond: pl.DataFrame, valeurs: dict[str, float],
                 spec: dict) -> list[go.Scatter]:
    """Aplat colore par pays, un trace par pays pour porter l'infobulle."""
    import plotly.colors as pc

    vals = list(valeurs.values())
    if spec["divergente"]:
        borne = max(abs(min(vals)), abs(max(vals))) or 1.0
        vmin, vmax = -borne, borne
    else:
        vmin, vmax = min(vals), max(vals)
    etendue = (vmax - vmin) or 1.0

    traces = []
    for r in fond.iter_rows(named=True):
        v = valeurs.get(r["iso"])
        if v is None:
            continue
        couleur = pc.sample_colorscale(
            spec["palette"], [(v - vmin) / etendue], colortype="rgb"
        )[0]
        traces.append(
            go.Scatter(
                x=r["lon"], y=r["lat"], fill="toself",
                fillcolor=couleur, opacity=0.75,
                line={"color": "rgba(0,0,0,0)", "width": 0},
                hoveron="fills",
                text=f"<b>{r['pays']}</b><br>{v:,.1f} {spec['unite']}"
                     .replace(",", " "),
                hoverinfo="text", showlegend=False, zorder=2,
            )
        )
    return traces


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
    etats_montres: tuple[str, ...] = ("actif",),
    couche_zone: str | None = None,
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

    fond = frontieres.charger(cfg)

    # L'aplat zonal se pose SOUS les traits de frontiere : peint par-dessus, il
    # effacerait le decoupage qu'il est justement cense qualifier.
    if couche_zone:
        valeurs = valeurs_zone(cfg, couche_zone, jour, heure)
        if not valeurs:
            notes[couche_zone] = "donnee absente pour cette heure"
        else:
            spec = COUCHES_ZONE[couche_zone]
            fig.add_traces(_traces_zone(fond, valeurs, spec))
            notes["zone_n"] = f"{len(valeurs)} zones : {spec['libelle'].lower()}"

    for trace in _traces_fond(fond):
        fig.add_trace(trace)

    if etats_montres:
        cnec = etat_cnec(cfg, jour, heure)
        if cnec is None or cnec.height == 0:
            notes["cnec"] = "aucun CNEC geolocalise a cette heure"
        else:
            garde = cnec.filter(pl.col("etat").is_in(list(etats_montres)))
            fig.add_traces(_traces_cnec(garde))
            compte = (
                cnec.group_by("etat").len()
                .sort("len", descending=True).iter_rows()
            )
            notes["cnec_n"] = " · ".join(
                f"{n} {ETATS[e]['libelle'].lower()}" for e, n in compte
            )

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
    """Un trace par ETAT, chacun de sa couleur.

    Un trace par etat plutot qu'un par CNEC : cinq cents traces feraient une
    legende illisible et une figure lourde. Les valeurs manquantes coupent la
    ligne entre deux ouvrages sans multiplier les objets.

    Les etats sont empiles du plus general au plus contraignant, pour qu'un
    CNEC actif reste visible par-dessus les centaines de CNEC publies.
    """
    traces: list[go.Scatter] = []
    for etat, spec in ETATS.items():
        sous = cnec.filter(pl.col("etat") == etat)
        if sous.height == 0:
            continue
        xs: list[float | None] = []
        ys: list[float | None] = []
        px: list[float] = []
        py: list[float] = []
        survol: list[str] = []
        for r in sous.iter_rows(named=True):
            degenere = r["cle_a"] == r["cle_b"]
            if not degenere:
                xs.extend([r["lon_a"], r["lon_b"], None])
                ys.extend([r["lat_a"], r["lat_b"], None])
            px.append((r["lon_a"] + r["lon_b"]) / 2)
            py.append((r["lat_a"] + r["lat_b"]) / 2)
            prix = r.get("shadow_price") or 0.0
            survol.append(
                f"<b>{r['cne_name'].strip()}</b><br>{r.get('tso', '')} · "
                f"{spec['libelle']}"
                + (f"<br>{prix:.1f} EUR/MWh" if prix > 0 else "")
                + f"<br>{osm.nom_affichage(r['osm_a'] or '')}"
                + ("" if degenere else f" &#8594; {osm.nom_affichage(r['osm_b'] or '')}")
            )
        if xs:
            traces.append(
                go.Scatter(
                    x=xs, y=ys, mode="lines",
                    line={"color": spec["couleur"],
                          "width": 3 if etat == "actif" else 1.2},
                    opacity=1.0 if etat == "actif" else 0.55,
                    hoverinfo="skip", showlegend=False,
                    legendgroup=etat,
                )
            )
        # Un marqueur au milieu porte l'infobulle : sur un segment, le survol
        # ne fonctionne qu'au pixel pres, et un ouvrage court resterait
        # inatteignable.
        traces.append(
            go.Scatter(
                x=px, y=py, mode="markers",
                marker={
                    "size": 11 if etat == "actif" else 6,
                    "color": spec["couleur"],
                    "opacity": 0.95 if etat == "actif" else 0.5,
                    "line": {"color": "white", "width": 1 if etat == "actif" else 0},
                },
                text=survol, hovertemplate="%{text}<extra></extra>",
                name=f"{spec['libelle']} ({sous.height})",
                legendgroup=etat, showlegend=True,
            )
        )
    return traces

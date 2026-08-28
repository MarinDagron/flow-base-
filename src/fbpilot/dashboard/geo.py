"""Geographie des zones : coordonnees, adjacence, mise en forme pour le graphe.

Les coordonnees sont des CENTROIDES APPROXIMATIFS a but illustratif -- un seul
point par zone, pas une frontiere reelle. Suffisant pour positionner des noeuds
sur une carte, pas pour toute analyse spatiale fine. A l'image des figures du
cours source : "schema illustratif, non representatif d'une cotation reelle".

L'adjacence est saisie a la main pour le sous-ensemble CWE par defaut de
``config.toml`` (``DE_LU, FR, BE, NL, AT``) -- ce sont les interconnexions
physiques reelles de cette region. Etendre ``ADJACENT_PAIRS`` est necessaire
avant d'ajouter une zone hors de ce sous-ensemble (PL, CZ, HU, RO, SI, SK, HR),
sans quoi elle apparaitrait sur la carte sans aucune arete.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Un seul point par zone (centroide approximatif, WGS84).
ZONE_COORDS: dict[str, tuple[float, float]] = {
    "DE_LU": (50.9, 9.5),
    "FR": (46.6, 2.5),
    "BE": (50.6, 4.5),
    "NL": (52.3, 5.5),
    "AT": (47.6, 14.0),
    "PL": (52.0, 19.5),
    "CZ": (49.8, 15.5),
    "HU": (47.2, 19.5),
    "RO": (45.9, 24.9),
    "SI": (46.1, 14.8),
    "SK": (48.7, 19.5),
    "HR": (45.1, 15.2),
}

# Interconnexions physiques reelles couvertes par le sous-ensemble CWE par
# defaut. Non oriente : chaque paire n'apparait qu'une fois.
ADJACENT_PAIRS: list[tuple[str, str]] = [
    ("FR", "BE"),
    ("FR", "DE_LU"),
    ("BE", "NL"),
    ("BE", "DE_LU"),
    ("NL", "DE_LU"),
    ("AT", "DE_LU"),
]


def zone_coords(zone: str) -> tuple[float, float] | None:
    return ZONE_COORDS.get(zone.upper())


def adjacent_pairs(zones: list[str]) -> list[tuple[str, str]]:
    """Paires adjacentes dont les DEUX zones font partie de ``zones``."""
    z = {zz.upper() for zz in zones}
    return [(a, b) for a, b in ADJACENT_PAIRS if a in z and b in z]


def crossborder_long(df: pd.DataFrame, from_zone: str) -> pd.DataFrame:
    """Remet en forme longue un fichier ``entsoe_crossborder__<zone>`` brut.

    Le fichier brut a une colonne par voisin (export ``from_zone -> voisin``,
    en MW) plus ``sum``. On la transforme en (mtu_local, from_zone, to_zone,
    flow_mw), une ligne par (heure, voisin) -- plus facile a agreger et a
    joindre pour construire les aretes du graphe.
    """
    ignore = {"mtu_local", "zone", "sum", "_source", "_fetched_at"}
    neighbor_cols = [c for c in df.columns if c not in ignore]
    long = df.melt(
        id_vars=["mtu_local"],
        value_vars=neighbor_cols,
        var_name="to_zone",
        value_name="flow_mw",
    )
    long["from_zone"] = from_zone.upper()
    long["to_zone"] = long["to_zone"].str.upper()
    long["flow_mw"] = pd.to_numeric(long["flow_mw"], errors="coerce")
    return long


def build_figure(
    node_values: dict[str, float],
    edges: list[dict],
    node_label: str = "€/MWh",
) -> go.Figure:
    """Carte d'Europe : un noeud par zone, une arete par frontiere adjacente.

    ``edges`` : liste de dicts ``{"from": zone, "to": zone, "value": float,
    "label": str}``. ``value`` pilote l'epaisseur du trait (en valeur
    absolue) ; ``label`` est le texte affiche au survol.

    Rendu volontairement simple : des droites, pas de fleches. Plotly ne trace
    pas nativement de fleches sur des traces geographiques sans artifice
    lourd ; le sens du flux est donne par le texte au survol, pas par le
    dessin. A ameliorer si besoin, pas un prealable a la premiere version.
    """
    fig = go.Figure()

    # Garde-fou : un NaN egare (une moyenne sur une colonne vide, par exemple)
    # ferait planter Plotly sur la largeur du trait plutot que de simplement
    # etre ignore. Les appelants sont censes ne jamais produire de NaN ici
    # (voir mean_crossborder_flow), mais le cout de la verification est nul.
    edges = [e for e in edges if pd.notna(e.get("value"))]

    if edges:
        max_abs = max(abs(e["value"]) for e in edges) or 1.0
        for e in edges:
            if e["from"] not in ZONE_COORDS or e["to"] not in ZONE_COORDS:
                continue
            lat0, lon0 = ZONE_COORDS[e["from"]]
            lat1, lon1 = ZONE_COORDS[e["to"]]
            width = 1.5 + 7.0 * abs(e["value"]) / max_abs
            fig.add_trace(
                go.Scattergeo(
                    lon=[lon0, lon1],
                    lat=[lat0, lat1],
                    mode="lines",
                    line={"width": width, "color": "rgba(198, 93, 39, 0.75)"},
                    hoverinfo="text",
                    text=e["label"],
                    showlegend=False,
                )
            )

    zones = [z for z in node_values if z in ZONE_COORDS]
    if zones:
        lats = [ZONE_COORDS[z][0] for z in zones]
        lons = [ZONE_COORDS[z][1] for z in zones]
        vals = [node_values[z] for z in zones]
        fig.add_trace(
            go.Scattergeo(
                lon=lons,
                lat=lats,
                mode="markers+text",
                text=zones,
                textposition="top center",
                marker={
                    "size": 24,
                    "color": vals,
                    "colorscale": "YlOrRd",
                    "showscale": True,
                    "colorbar": {"title": node_label},
                    "line": {"width": 1, "color": "rgba(20,20,20,0.4)"},
                },
                hovertext=[f"{z} : {v:.1f} {node_label}" for z, v in zip(zones, vals, strict=True)],
                hoverinfo="text",
                showlegend=False,
            )
        )

    fig.update_geos(
        scope="europe",
        resolution=50,
        showcountries=True,
        countrycolor="rgba(120,120,120,0.5)",
        showland=True,
        landcolor="rgba(240,240,240,1)",
        showocean=True,
        oceancolor="rgba(225,235,240,1)",
        lataxis_range=[36, 62],
        lonaxis_range=[-6, 26],
    )
    fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0})
    return fig

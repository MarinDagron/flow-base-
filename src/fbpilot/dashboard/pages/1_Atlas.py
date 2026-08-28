"""Page Atlas : carte de la region Core a un instant.

Page SEPAREE, et non onglet, pour une raison mesuree. Streamlit reexecute le
corps de tous les onglets a chaque interaction — ``st.tabs`` ne fait que les
masquer en CSS. Bouger le curseur d'une heure relancait donc les six autres
onglets, dont celui qui charge ``final_domain`` : 15,2 s par deplacement, pour
une carte qui se construit en 1,3 s. Quatre-vingt-douze pour cent du temps
passe ailleurs que dans ce qu'on regarde.

Une page ne s'execute que lorsqu'elle est ouverte. Le reste du tableau de bord
ne tourne plus du tout tant qu'on est ici.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit execute chaque page comme un script independant : le paquet n'est
# pas forcement sur le chemin si l'application tourne depuis les sources.
_RACINE = Path(__file__).resolve().parents[4]
if str(_RACINE / "src") not in sys.path:
    sys.path.insert(0, str(_RACINE / "src"))

from fbpilot.config import Config, load_config  # noqa: E402
from fbpilot.dashboard import atlas  # noqa: E402
from fbpilot.dashboard.data import data_version  # noqa: E402


@st.cache_data(show_spinner=False)
def _jours(_cfg: Config, version: str) -> list:
    """Journees pour lesquelles la meteo existe.

    ``version`` n'est pas lu dans le corps : il n'est la que pour ENTRER dans
    la cle de cache. Sans lui, l'ajout d'une journee resterait invisible
    jusqu'au redemarrage.
    """
    return atlas.jours_meteo(_cfg)


# max_entries dimensionne pour deux journees completes (24 h x 2) plus les
# variantes de couche : le precalcul ci-dessous n'a d'interet que si le cache
# ne se vide pas au fur et a mesure qu'il se remplit.
@st.cache_data(show_spinner=False, max_entries=128)
def _figure(_cfg: Config, jour, heure, couche, etats, version: str):
    return atlas.figure_atlas(_cfg, jour, heure, couche, etats)


def _precalculer(cfg: Config, jour, couche, etats, version: str) -> None:
    """Remplit le cache pour les 24 heures de la journee.

    Le curseur devient alors instantane : chaque heure est deja construite.
    Le cout est paye une fois, visiblement, avec une barre de progression —
    plutot que ressenti a chaque deplacement sans qu'on sache pourquoi.
    """
    barre = st.progress(0.0, "Precalcul des 24 heures...")
    for h in range(24):
        _figure(cfg, jour, h, couche, etats, version)
        barre.progress((h + 1) / 24, f"Precalcul... {h + 1}/24 heures")
    barre.empty()


def main() -> None:
    st.set_page_config(page_title="Atlas -- Core CCR", layout="wide")
    cfg = load_config()

    st.title("Atlas")
    st.caption(
        "Carte a un instant. Le fond continu porte une grandeur au choix ; les "
        "CNEC se superposent, colores selon leur etat. Aucune tuile n'est "
        "appelee : la carte fonctionne hors ligne."
    )

    version = data_version(cfg)
    jours = _jours(cfg, version)
    if not jours:
        st.info(
            "Aucune journee de meteo en cache. Lancez par exemple : "
            "`python get_data/run_renouvelable.py --start 2025-06-01 "
            "--end 2025-06-01 --etape meteo`"
        )
        return

    gauche, droite = st.columns([3, 1])
    with droite:
        st.markdown("**Fond continu**")
        libelles = {c: v["libelle"] for c, v in atlas.COUCHES.items()}
        couche = st.radio(
            "Grandeur affichee",
            options=[None, *libelles],
            format_func=lambda c: "Aucun" if c is None else libelles[c],
            index=3, label_visibility="collapsed",
        )
        st.markdown("**CNEC**")
        etats = [
            cle for cle, spec in atlas.ETATS.items()
            if st.checkbox(spec["libelle"], value=(cle == "actif"),
                           help=spec["aide"], key=f"etat_{cle}")
        ]

    with gauche:
        # Les commandes de temps sont SOUS la carte : c'est la carte qu'on
        # regarde en deplacant le curseur. Streamlit rend dans l'ordre du
        # code, on reserve donc l'emplacement avant de lire l'heure.
        emplacement = st.empty()
        c1, c2 = st.columns([2, 3])
        with c1:
            if len(jours) > 1:
                jour = st.select_slider(
                    "Date", options=jours, value=jours[len(jours) // 2],
                    format_func=lambda d: f"{d:%d/%m/%Y}",
                )
            else:
                jour = jours[0]
                st.caption(f"Une seule journee disponible : {jour:%d/%m/%Y}")
        with c2:
            heure = st.slider("Heure (UTC)", 0, 23, 12, format="%d h")

    cles = tuple(etats)
    if st.sidebar.button("Precalculer les 24 heures", width="stretch",
                         help="Construit et met en cache les 24 cartes de la "
                              "journee. Le curseur devient instantane ensuite."):
        _precalculer(cfg, jour, couche, cles, version)

    fig, notes = _figure(cfg, jour, heure, couche, cles, version)
    emplacement.plotly_chart(fig, width="stretch")

    messages = [notes.pop("cnec_n")] if "cnec_n" in notes else []
    messages += [f"{k} : {v}" for k, v in notes.items()]
    if messages:
        st.caption(" · ".join(messages))

    bornes = atlas.jours_cnec(cfg)
    st.caption(
        f"Meteo : {len(jours)} journee(s), de {min(jours):%d/%m/%Y} a "
        f"{max(jours):%d/%m/%Y}."
        + (f" CNEC : de {bornes[0]:%d/%m/%Y} a {bornes[1]:%d/%m/%Y}." if bornes else "")
    )
    st.caption(
        "Parc : (c) contributeurs OpenStreetMap (ODbL) et MaStR · "
        "Meteo : Open-Meteo/ERA5 · Realise : ENTSO-E · "
        "Fond : Natural Earth (domaine public)"
    )


main()

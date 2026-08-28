"""Tableau de bord Streamlit -- Atlas du Core CCR.

Lancement :

    uv run fbpilot dashboard
    # equivalent a :
    uv run streamlit run src/fbpilot/dashboard/app.py

L'application se reduit pour l'instant a l'Atlas : une carte de la region Core
a un instant, avec un fond continu au choix et les CNEC en surimpression.

Les onglets d'analyse (Apercu, A1, A3, A4, graphe de zones) vivent dans
``analyses.py``, qui n'est plus charge. Le module est intact et son contenu
redevient une page en le deposant sous ``pages/`` ou en appelant sa fonction
``main``. Il a ete mis de cote, pas supprime.

Une lecon de la version precedente merite d'etre gardee sous les yeux :
Streamlit reexecute le corps de TOUS les onglets a chaque interaction --
``st.tabs`` ne fait que les masquer en CSS. Bouger le curseur d'une heure
relancait donc tous les autres onglets : 15,2 s par deplacement pour une carte
qui se construit en 1,3 s. Toute reintroduction d'onglets devra en tenir
compte.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit execute chaque page comme un script independant : le paquet n'est
# pas forcement sur le chemin si l'application tourne depuis les sources.
_RACINE = Path(__file__).resolve().parents[3]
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
@st.cache_data(show_spinner=False, max_entries=256)
def _figure(_cfg: Config, jour, heure, couche, etats, zone, version: str):
    return atlas.figure_atlas(_cfg, jour, heure, couche, etats, zone)


def _precalculer(cfg: Config, jour, couche, etats, zone, version: str) -> None:
    """Remplit le cache pour les 24 heures de la journee.

    Le curseur — et surtout la lecture automatique — devient alors fluide :
    chaque heure est deja construite. Le cout est paye une fois, visiblement,
    avec une barre de progression, plutot que ressenti a chaque pas sans qu'on
    sache pourquoi.
    """
    barre = st.progress(0.0, "Precalcul des 24 heures...")
    for h in range(24):
        _figure(cfg, jour, h, couche, etats, zone, version)
        barre.progress((h + 1) / 24, f"Precalcul... {h + 1}/24 heures")
    barre.empty()


def _carte(cfg: Config, jours: list, version: str) -> None:
    """Carte, commandes de temps et lecture automatique.

    Le tout dans UN fragment : la lecture avance l'heure toutes les N secondes,
    et seul ce bloc est reexecute. Sans fragment, chaque pas relancerait la
    page entiere.
    """
    st.session_state.setdefault("heure", 12)
    st.session_state.setdefault("lecture", False)

    with st.sidebar:
        st.markdown("**Fond continu**")
        libelles = {c: v["libelle"] for c, v in atlas.COUCHES.items()}
        couche = st.radio(
            "Grandeur affichee", options=[None, *libelles],
            format_func=lambda c: "Aucun" if c is None else libelles[c],
            index=3, label_visibility="collapsed",
        )
        st.markdown("**Aplat par zone de marche**")
        zonaux = {c: v["libelle"] for c, v in atlas.COUCHES_ZONE.items()}
        zone = st.radio(
            "Grandeur zonale", options=[None, *zonaux],
            format_func=lambda c: "Aucun" if c is None else zonaux[c],
            index=0, label_visibility="collapsed",
            help="Un prix ou une position nette vaut pour TOUTE la zone : on "
                 "les peint par aplat, sans interpolation. C'est la definition "
                 "meme d'une zone de marche.",
        )
        st.markdown("**CNEC**")
        etats = tuple(
            cle for cle, spec in atlas.ETATS.items()
            if st.checkbox(spec["libelle"], value=(cle == "actif"),
                           help=spec["aide"], key=f"etat_{cle}")
        )

    if len(jours) > 1:
        jour = st.select_slider(
            "Date", options=jours, value=jours[len(jours) // 2],
            format_func=lambda d: f"{d:%d/%m/%Y}",
        )
    else:
        jour = jours[0]

    with st.sidebar:
        st.divider()
        if st.button("Precalculer les 24 heures", width="stretch",
                     help="Construit et met en cache les 24 cartes. "
                          "A lancer avant la lecture pour qu'elle soit fluide."):
            _precalculer(cfg, jour, couche, etats, zone, version)

    _animation(cfg, jour, couche, etats, zone, version, len(jours) == 1)


def _animation(cfg, jour, couche, etats, zone, version, jour_unique) -> None:
    lecture = st.session_state["lecture"]
    # run_every n'est arme que pendant la lecture : une page au repos ne doit
    # rien recalculer.
    vitesse = st.session_state.get("vitesse", 1.0)

    @st.fragment(run_every=vitesse if lecture else None)
    def _bloc() -> None:
        if st.session_state["lecture"]:
            # L'heure avance AVANT le trace : le premier rafraichissement
            # montre ainsi l'heure suivante, et non deux fois la meme.
            st.session_state["heure"] = (st.session_state["heure"] + 1) % 24

        fig, notes = _figure(cfg, jour, st.session_state["heure"], couche,
                             etats, zone, version)
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns([1, 4, 2])
        with c1:
            libelle = "Pause" if st.session_state["lecture"] else "Lecture"
            if st.button(libelle, width="stretch", key="bouton_lecture"):
                st.session_state["lecture"] = not st.session_state["lecture"]
                st.rerun()
        with c2:
            # Le curseur est desactive pendant la lecture : deux sources
            # concurrentes pour la meme valeur donneraient un affichage qui
            # saute d'avant en arriere.
            h = st.slider("Heure (UTC)", 0, 23, st.session_state["heure"],
                          format="%d h", disabled=st.session_state["lecture"],
                          key="curseur_heure")
            if not st.session_state["lecture"] and h != st.session_state["heure"]:
                st.session_state["heure"] = h
                st.rerun(scope="fragment")
        with c3:
            st.select_slider(
                "Vitesse", options=[0.5, 1.0, 2.0, 3.0], value=vitesse,
                format_func=lambda v: f"{v:g} s/h", key="vitesse",
                disabled=st.session_state["lecture"],
                help="Delai entre deux heures pendant la lecture. Regler avant "
                     "de lancer.",
            )

        if jour_unique:
            st.caption(f"Une seule journee disponible : {jour:%d/%m/%Y}")
        messages = [notes.pop("cnec_n")] if "cnec_n" in notes else []
        messages += [notes.pop("zone_n")] if "zone_n" in notes else []
        messages += [f"{k} : {v}" for k, v in notes.items()]
        if messages:
            st.caption(" · ".join(messages))

    _bloc()


def main() -> None:
    st.set_page_config(page_title="Atlas -- Core CCR", layout="wide")
    cfg = load_config()

    st.title("Atlas -- Core CCR")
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

    _carte(cfg, jours, version)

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


if __name__ == "__main__":
    main()

"""Tableau de bord Streamlit -- pilote flow-based Core CCR.

Lancement :

    uv run fbpilot dashboard
    # equivalent a :
    uv run streamlit run src/fbpilot/dashboard/app.py

Squelette : une page, six onglets qui suivent le plan d'analyse du README
(Apercu, A1, A3, A5, A4, Carte). Chaque onglet appelle directement les fonctions de
``fbpilot.analysis`` -- aucune logique d'analyse n'est dupliquee ici, ce
module n'est qu'une couche de presentation interactive par-dessus.

Fraicheur des donnees : le panneau lateral affiche l'etat du manifeste et
permet de lancer ``ingest()`` sur un perimetre choisi directement depuis la
page. Chaque onglet lit avec une cle de cache PROPRE A SON DATASET
(``dataset_version`` / ``entsoe_version`` dans ``fbpilot.dashboard.data``),
pas sur le manifeste entier : une collecte qui progresse sur un autre dataset
n'invalide pas ce qui est deja affiche. C'etait initialement cle sur le
manifeste entier, et ca ne devrait plus jamais l'etre pour un onglet qui
charge des donnees : le manifeste change a chaque ligne ecrite par n'importe
quelle collecte en cours (potentiellement toutes les 1-2 secondes en
arriere-plan), ce qui invalidait TOUT a chaque rechargement -- y compris des
onglets sans rapport avec ce qui venait d'etre ecrit -- et pouvait donner
l'impression qu'un onglet tardif dans le script (Carte, le dernier) ne
chargeait jamais. Pour une collecte large, preferez toujours la CLI en
arriere-plan : ce panneau est fait pour completer un sous-ensemble cible, pas
pour porter les 700+ taches du pilote complet dans un thread Streamlit.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from fbpilot.analysis.concentration import (
    activity_by_cnec,
    by_tso,
    concentration_curve,
    concentration_metrics,
)
from fbpilot.analysis.value import (
    amr_share,
    congestion_hours_profile,
    hourly_pattern,
    link_amr_to_activity,
    ram_decomposition,
    shadow_price_distribution,
    summarize_period,
)
from fbpilot.config import Config, load_config
from fbpilot.dashboard import atlas, geo
from fbpilot.dashboard.data import (
    data_version,
    dataset_version,
    entsoe_version,
    last_update,
    load_entsoe_raw,
    load_normalized_jao,
    manifest_summary_table,
    mean_crossborder_flow,
)
from fbpilot.ingest.run import dataset_universe, ingest

# -- panneau lateral : etat + collecte ciblee --------------------------------


def _refresh_panel(cfg: Config) -> None:
    st.sidebar.subheader("Donnees")
    version = data_version(cfg)
    updated = last_update(cfg, version)
    st.sidebar.caption(f"Derniere ecriture : {updated or 'aucune'}")
    st.sidebar.dataframe(
        manifest_summary_table(cfg, version), hide_index=True, width="stretch"
    )

    with st.sidebar.expander("Completer la collecte"):
        st.caption(
            "Pour une collecte large, preferez `fbpilot fetch` en arriere-plan : "
            "ici, la page reste bloquee le temps du telechargement."
        )
        datasets = st.multiselect(
            "Datasets", dataset_universe(cfg), default=["shadow_prices"]
        )
        date_range = st.date_input(
            "Periode", value=(cfg.pilot_start, cfg.pilot_end)
        )
        include_probes = st.checkbox("Inclure les journees sondes", value=False)

        if st.button("Lancer / reprendre", type="primary"):
            if not datasets:
                st.warning("Choisissez au moins un dataset.")
            elif not isinstance(date_range, tuple) or len(date_range) != 2:
                st.warning("Choisissez une date de debut et une date de fin.")
            else:
                start, end = date_range
                days = list(pd.date_range(start, end, freq="D", tz=cfg.market_tz))
                if include_probes:
                    days += cfg.probe_days()
                with st.spinner(f"{len(days)} jour(s) x {len(datasets)} dataset(s)..."):
                    try:
                        ingest(cfg, days=days, datasets=datasets, force=False)
                    except Exception as exc:  # noqa: BLE001 - remonte a l'utilisateur, pas au log
                        st.error(f"{type(exc).__name__} : {exc}")
                    else:
                        st.success("Termine.")
                        st.cache_data.clear()
                        st.rerun()


# -- onglets ------------------------------------------------------------------


def _tab_apercu(cfg: Config) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Region", cfg.region.upper())
    c2.metric("Mois pilote", f"{cfg.pilot_start} -> {cfg.pilot_end}")
    c3.metric("Journees sondes", str(len(cfg.probes)))

    df = load_normalized_jao(cfg, "shadow_prices", dataset_version(cfg, "shadow_prices"))
    if df is None:
        st.info(
            "Aucune donnee `shadow_prices` pour l'instant. Lancez une collecte "
            "depuis le panneau lateral, ou `fbpilot fetch` en ligne de commande."
        )
        return

    stats = summarize_period(df)
    cols = st.columns(4)
    cols[0].metric("MTU couverts", stats["n_mtu"])
    cols[1].metric("CNEC observes", stats["n_cnec_observes"])
    cols[2].metric("MTU avec congestion", f"{stats['part_mtu_avec_congestion']:.1%}")
    cols[3].metric("Activations / MTU", f"{stats['activations_par_mtu']:.2f}")
    st.caption(stats["periode"])


def _tab_a1(cfg: Config) -> None:
    df = load_normalized_jao(cfg, "shadow_prices", dataset_version(cfg, "shadow_prices"))
    if df is None:
        st.info("Necessite le dataset `shadow_prices`.")
        return

    activity = activity_by_cnec(df)
    metrics = concentration_metrics(activity)
    curve = concentration_curve(activity)

    cols = st.columns(4)
    cols[0].metric("Gini", f"{metrics.get('gini', 0):.2f}")
    cols[1].metric("HHI", f"{metrics.get('hhi', 0):.3f}")
    cols[2].metric("CNEC pour 80% de l'activite", metrics.get("n_cnec_for_80pct", "-"))
    cols[3].metric("Part du top 10", f"{metrics.get('share_top10', 0):.1%}")

    if not curve.empty:
        st.line_chart(curve.set_index("share_of_cnecs")["cumulative_share"])
    else:
        st.caption("Aucun CNEC actif sur la periode : pas de courbe de concentration.")

    top_n = st.slider("Taille du palmares", 5, 50, 20)
    display_cols = [
        c
        for c in ("element_label", "tso", "n_active_mtu", "activity_rate", "value_eur_per_mw")
        if c in activity.columns
    ]
    st.dataframe(activity.head(top_n)[display_cols], hide_index=True, width="stretch")

    if "tso" in activity.columns:
        st.subheader("Par gestionnaire de reseau")
        st.dataframe(by_tso(activity), hide_index=True, width="stretch")


def _tab_a3(cfg: Config) -> None:
    df = load_normalized_jao(cfg, "shadow_prices", dataset_version(cfg, "shadow_prices"))
    if df is None:
        st.info("Necessite le dataset `shadow_prices`.")
        return

    st.subheader("Distribution des prix ombres actifs")
    st.dataframe(shadow_price_distribution(df), hide_index=True, width="stretch")

    per_mtu = congestion_hours_profile(df)
    hourly = hourly_pattern(per_mtu)

    st.subheader("Profil horaire (heure locale)")
    st.bar_chart(hourly.set_index("heure_locale")["n_actives_moy"])

    st.subheader("Chronique")
    st.line_chart(per_mtu.set_index("mtu_utc")["n_actives"])


def _tab_a5(cfg: Config) -> None:
    domain = load_normalized_jao(cfg, "final_domain", dataset_version(cfg, "final_domain"))
    if domain is None:
        st.info("Necessite le dataset `final_domain` (plus couteux, cf. README).")
        return

    st.subheader("Decomposition du RAM")
    stats = ram_decomposition(domain)
    st.dataframe(stats, hide_index=True, width="stretch")
    if stats.attrs.get("postes_absents"):
        st.caption(f"Postes absents pour cette region : {stats.attrs['postes_absents']}")

    amr = amr_share(domain)
    g = amr.attrs.get("global", {})
    cols = st.columns(3)
    cols[0].metric("Part d'AMR moyenne", f"{g.get('amr_share_moyen', 0):.1%}")
    cols[1].metric("Part de lignes avec AMR", f"{g.get('part_lignes_avec_amr', 0):.1%}")
    cols[2].metric("Lignes exploitables", g.get("n_lignes_exploitables", "-"))

    shadow = load_normalized_jao(cfg, "shadow_prices", dataset_version(cfg, "shadow_prices"))
    if shadow is not None:
        linked = link_amr_to_activity(amr, activity_by_cnec(shadow))
        corr = linked.attrs.get("correlations", {})
        if corr:
            st.caption(
                "Correlation descriptive part d'AMR / taux d'activite (Spearman) : "
                f"{corr.get('spearman_amr_share_vs_activite', float('nan')):.2f} "
                f"(n={corr.get('n_cnec', 0)}). Ne prouve rien sur la causalite."
            )


def _tab_a4(cfg: Config) -> None:
    st.info(
        "Pas encore implemente : necessite la jointure JAO x ENTSO-E "
        "(README, section Suite, etape 3), puis un modele des determinants "
        "(regression logistique / gradient boosting) sur les CNEC dominants."
    )
    st.subheader("Ce qui est deja disponible cote ENTSO-E")
    summary = manifest_summary_table(cfg, data_version(cfg))
    entsoe_rows = summary[summary["dataset"].str.startswith("entsoe_")]
    if entsoe_rows.empty:
        st.caption("Aucune donnee ENTSO-E telechargee pour l'instant.")
    else:
        st.dataframe(entsoe_rows, hide_index=True, width="stretch")


def _tab_carte(cfg: Config) -> None:
    st.caption(
        "Noeud = zone, colore par prix day-ahead moyen. Arete = frontiere "
        "physiquement adjacente (liste figee dans `dashboard/geo.py`), au "
        "choix par ecart de prix ou par flux physique net observe."
    )

    zones = [z for z in cfg.entsoe_zones if geo.zone_coords(z)]
    if not zones:
        st.info("Aucune zone ENTSO-E configuree avec des coordonnees connues (`dashboard/geo.py`).")
        return

    prices: dict[str, float] = {}
    for z in zones:
        df = load_entsoe_raw(cfg, "prices", z, entsoe_version(cfg, "prices", z))
        if df is not None and "price_eur_mwh" in df.columns:
            prices[z] = float(pd.to_numeric(df["price_eur_mwh"], errors="coerce").mean())

    if not prices:
        st.info(
            "Aucune donnee `entsoe_prices` pour l'instant. Completez la collecte "
            "cote ENTSO-E depuis le panneau lateral."
        )
        return

    metric = st.radio(
        "Arete", ["Ecart de prix moyen", "Flux physique net moyen"], horizontal=True
    )
    pairs = geo.adjacent_pairs(zones)
    edges: list[dict] = []

    if metric == "Ecart de prix moyen":
        for a, b in pairs:
            if a in prices and b in prices:
                spread = prices[a] - prices[b]
                edges.append(
                    {
                        "from": a,
                        "to": b,
                        "value": spread,
                        "label": f"{a} <-> {b} : ecart {spread:+.1f} EUR/MWh",
                    }
                )
    else:
        for a, b in pairs:
            flow_ab = mean_crossborder_flow(cfg, entsoe_version(cfg, "crossborder", a), a, b)
            flow_ba = mean_crossborder_flow(cfg, entsoe_version(cfg, "crossborder", b), b, a)
            if flow_ab is None and flow_ba is None:
                continue
            net = (flow_ab or 0.0) - (flow_ba or 0.0)
            src, dst = (a, b) if net >= 0 else (b, a)
            edges.append(
                {
                    "from": src,
                    "to": dst,
                    "value": abs(net),
                    "label": f"{src} -> {dst} : {abs(net):.0f} MW (moyenne)",
                }
            )
        if not edges:
            st.caption(
                "Aucun flux `entsoe_crossborder__<zone>` disponible pour les "
                "frontieres affichees -- completez la collecte depuis le panneau "
                "lateral."
            )

    fig = geo.build_figure(prices, edges, node_label="EUR/MWh")
    st.plotly_chart(fig, width="stretch")


# -- Atlas : carte a un instant, avec couches ------------------------------


@st.cache_data(show_spinner=False)
def _atlas_jours(_cfg: Config, version: str) -> list:
    """Journees pour lesquelles la meteo existe.

    ``version`` n'est pas lu dans le corps : il n'est la que pour ENTRER dans
    la cle de cache. Sans lui, l'ajout d'une journee resterait invisible
    jusqu'au redemarrage.
    """
    return atlas.jours_meteo(_cfg)


@st.cache_data(show_spinner="Construction de la carte...", max_entries=64)
def _atlas_figure(_cfg: Config, jour, heure, couche, etats, version: str):
    return atlas.figure_atlas(_cfg, jour, heure, couche, etats)


@st.fragment
def _atlas_carte(cfg: Config, jours: list, version: str) -> None:
    """Carte et ses commandes, isolees dans un fragment.

    Sans ``@st.fragment``, deplacer le curseur d'une heure relance TOUTE la
    page : Streamlit reexecute le corps de tous les onglets, y compris ceux
    qui chargent ``final_domain``. Mesure avant / apres : 15,2 s par
    deplacement contre ~1,3 s pour la carte seule — soit 92 % du temps passe
    ailleurs que dans ce qu'on regarde. Le fragment borne la reexecution a ce
    bloc.
    """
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
        etats = []
        for cle, spec in atlas.ETATS.items():
            defaut = cle == "actif"
            if st.checkbox(spec["libelle"], value=defaut, help=spec["aide"],
                           key=f"atlas_etat_{cle}"):
                etats.append(cle)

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

    fig, notes = _atlas_figure(cfg, jour, heure, couche, tuple(etats), version)
    emplacement.plotly_chart(fig, width="stretch")

    messages = [notes.pop("cnec_n")] if "cnec_n" in notes else []
    messages += [f"{k} : {v}" for k, v in notes.items()]
    if messages:
        st.caption(" · ".join(messages))


def _tab_atlas(cfg: Config) -> None:
    st.caption(
        "Carte a un instant. Le fond continu porte une grandeur au choix ; les "
        "CNEC se superposent, colores selon leur etat. Aucune tuile n'est "
        "appelee : la carte fonctionne hors ligne."
    )

    version = data_version(cfg)
    jours = _atlas_jours(cfg, version)
    if not jours:
        st.info(
            "Aucune journee de meteo en cache. Lancez par exemple : "
            "`python get_data/run_renouvelable.py --start 2025-06-01 "
            "--end 2025-06-01 --etape meteo`"
        )
        return

    _atlas_carte(cfg, jours, version)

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


# -- page -----------------------------------------------------------------


def _safe_tab(render, cfg: Config) -> None:
    """Isole un onglet du reste de la page.

    Streamlit execute le corps de TOUS les onglets a chaque rechargement, pas
    seulement celui affiche a l'ecran -- ``st.tabs`` ne fait que masquer les
    autres en CSS. Sans ce filet, une exception dans un seul onglet (par
    exemple un ``MemoryError`` en chargeant `final_domain` une fois qu'il a
    grossi) fait tomber TOUTE la page : les onglets suivants, Carte compris,
    ne s'affichent alors plus du tout, alors qu'ils n'ont eux-memes aucun
    probleme. Chaque onglet doit pouvoir echouer seul.
    """
    try:
        render(cfg)
    except Exception as exc:  # noqa: BLE001 - affichage isole, ne doit jamais faire tomber la page
        st.error(f"Erreur dans cet onglet : {type(exc).__name__} : {exc}")


def main() -> None:
    st.set_page_config(page_title="Flow-based Core CCR", layout="wide")
    cfg = load_config()

    st.title("Domaine flow-based -- Core CCR")
    st.caption(
        "Quels elements de reseau contraignent effectivement le marche day-ahead, "
        "a quelle frequence, pour quelle valeur ?"
    )

    _refresh_panel(cfg)

    apercu, a1, a3, a5, a4, carte, atlas_tab = st.tabs(
        [
            "Apercu",
            "A1 -- Concentration",
            "A3 -- Prix ombres",
            "A5 -- RAM & AMR",
            "A4 -- Determinants",
            "Graphe de zones",
            "Atlas",
        ]
    )
    with apercu:
        _safe_tab(_tab_apercu, cfg)
    with a1:
        _safe_tab(_tab_a1, cfg)
    with a3:
        _safe_tab(_tab_a3, cfg)
    with a5:
        _safe_tab(_tab_a5, cfg)
    with a4:
        _safe_tab(_tab_a4, cfg)
    with carte:
        _safe_tab(_tab_carte, cfg)
    with atlas_tab:
        _safe_tab(_tab_atlas, cfg)


if __name__ == "__main__":
    main()

"""Orchestration : enchaine les analyses et redige le rapport."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fbpilot.analysis import figures as fg
from fbpilot.analysis.concentration import (
    DEFAULT_EPS,
    activity_by_cnec,
    activity_by_element,
    by_tso,
    concentration_curve,
    concentration_metrics,
    flag_active,
    stability_across_months,
)
from fbpilot.analysis.value import (
    amr_share,
    congestion_hours_profile,
    coverage_check,
    hourly_pattern,
    identity_diagnostic,
    link_amr_to_activity,
    ram_decomposition,
    shadow_price_distribution,
    summarize_period,
)


def _pct(x: float) -> str:
    return f"{x * 100:.1f} %"


def _num(x: float | int) -> str:
    return f"{x:,.0f}".replace(",", " ")


def run_analysis(
    shadow: pd.DataFrame,
    domain: pd.DataFrame | None,
    out_dir: Path,
    eps: float = DEFAULT_EPS,
    top_n: int = 20,
) -> str:
    """Produit le rapport Markdown et les figures associees."""
    fig_dir = out_dir / "figures"
    L: list[str] = []

    L += [
        "# Etape 2 — Premieres analyses du pilote",
        "",
        "Projet C : anatomie du domaine flow-based, Core CCR, marche journalier.",
        "",
        "> **Convention retenue.** Une contrainte est dite *active* lorsque son prix",
        f"> ombre depasse {eps} €/MWh pour un MTU donne. C'est distinct de `presolved`,",
        "> qui decrit la geometrie du domaine et non le resultat de marche. Le",
        "> denominateur est toujours le nombre de MTU, jamais le nombre de lignes.",
        "",
    ]

    # -- cadrage ------------------------------------------------------------
    summary = summarize_period(shadow, eps)
    L += ["## 0. Cadrage", ""]
    L += [
        f"- Periode : {summary['periode']}",
        f"- Lignes analysees : **{_num(summary['n_lignes'])}**",
        f"- CNEC observes : **{_num(summary['n_cnec_observes'])}**, dont "
        f"{_num(summary['n_cnec_jamais_actifs'])} jamais actifs",
        "- MTU comportant au moins une congestion : "
        f"**{_pct(summary['part_mtu_avec_congestion'])}**",
        f"- Activations au total : **{_num(summary['n_activations'])}**, "
        f"soit {summary['activations_par_mtu']:.2f} par MTU en moyenne",
        "",
    ]

    # -- controle qualite ---------------------------------------------------
    coverage = coverage_check(shadow)
    n_suspect = int(coverage["suspect"].sum())
    L += ["### Controle de couverture", ""]
    verdict = (
        "Aucun MTU suspect : la couverture est homogene."
        if n_suspect == 0
        else f"**{n_suspect} MTU** s'ecartent de plus de 50 % de la mediane. "
        "A verifier **avant** toute interpretation : une chute du nombre de lignes "
        "traduit presque toujours un telechargement partiel, pas un evenement de marche."
    )
    L += [verdict, "", f"![couverture](figures/{fg.fig_coverage(coverage, fig_dir)})", ""]

    # -- A1 concentration ---------------------------------------------------
    activity = activity_by_cnec(shadow, eps)
    metrics = concentration_metrics(activity)
    curve = concentration_curve(activity)

    L += ["---", "", "## A1 — Concentration", ""]
    if metrics.get("n_cnec_ever_active", 0) == 0:
        L += ["Aucune contrainte active sur la periode.", ""]
    else:
        L += [
            f"- CNEC actifs au moins une fois : **{_num(metrics['n_cnec_ever_active'])}** "
            f"sur {_num(metrics['n_cnec_observed'])} observes",
            f"- **{metrics['n_cnec_for_50pct']} CNEC** expliquent 50 % des MTU contraints",
            f"- **{metrics['n_cnec_for_80pct']} CNEC** en expliquent 80 %",
            f"- **{metrics['n_cnec_for_95pct']} CNEC** en expliquent 95 %",
            f"- Part des 10 premiers : **{_pct(metrics['share_top10'])}**",
            f"- Gini : **{metrics['gini']:.3f}** · HHI : {metrics['hhi']:.4f}",
            "",
            f"![concentration](figures/{fg.fig_concentration(curve, metrics, fig_dir)})",
            "",
            "**Lecture.** Plus la courbe s'ecarte de la diagonale, plus la contrainte "
            "reseau se concentre sur un petit nombre d'ouvrages. Un Gini eleve signifie "
            "que le probleme de congestion europeen est, en pratique, le probleme de "
            "quelques dizaines de lignes.",
            "",
            f"![top](figures/{fg.fig_top_cnec(activity, fig_dir, top_n)})",
            "",
        ]

        cols = [
            c
            for c in ("element_label", "contingency_name", "tso", "direction",
                      "n_active_mtu", "activity_rate", "value_eur_per_mw")
            if c in activity.columns
        ]
        table = activity[activity["n_active_mtu"] > 0].head(top_n)[cols].copy()
        if "activity_rate" in table:
            table["activity_rate"] = (table["activity_rate"] * 100).round(1)
        if "value_eur_per_mw" in table:
            table["value_eur_per_mw"] = table["value_eur_per_mw"].round(0)
        table = table.rename(
            columns={
                "element_label": "ouvrage",
                "contingency_name": "alea",
                "direction": "sens",
                "n_active_mtu": "MTU actifs",
                "activity_rate": "part (%)",
                "value_eur_per_mw": "valeur (€/MW)",
            }
        )
        L += [f"### Palmares des {top_n} premiers", "", table.to_markdown(index=False), ""]

    # -- CNEC contre ouvrage ------------------------------------------------
    if "element_key" in shadow.columns:
        elem = activity_by_element(shadow, eps)
        elem_metrics = concentration_metrics(elem)
        L += ["### CNEC ou ouvrage ? Le denombrement change la reponse", ""]
        L += [
            "Un ouvrage physique apparait sous plusieurs CNEC, un par alea considere.",
            "Compter les CNEC repond a *combien de contraintes bornent le marche* ;",
            "compter les ouvrages repond a *combien d'elements faudrait-il renforcer*.",
            "La seconde question est celle d'un planificateur, et elle donne des",
            "chiffres sensiblement differents.",
            "",
            "| Maille | Actifs au moins une fois | Pour 50 % | Pour 80 % | Gini |",
            "|---|---:|---:|---:|---:|",
            f"| CNEC (ouvrage x alea) | {metrics.get('n_cnec_ever_active', 0)} | "
            f"{metrics.get('n_cnec_for_50pct', '-')} | {metrics.get('n_cnec_for_80pct', '-')} | "
            f"{metrics.get('gini', 0):.3f} |",
            f"| Ouvrage physique | {elem_metrics.get('n_cnec_ever_active', 0)} | "
            f"{elem_metrics.get('n_cnec_for_50pct', '-')} | "
            f"{elem_metrics.get('n_cnec_for_80pct', '-')} | "
            f"{elem_metrics.get('gini', 0):.3f} |",
            "",
        ]
        top_elem = elem[elem["n_active_mtu"] > 0].head(10).copy()
        if not top_elem.empty:
            top_elem["part (%)"] = (top_elem["activity_rate"] * 100).round(1)
            top_elem["valeur (€/MW)"] = top_elem["value_eur_per_mw"].round(0)
            show = [c for c in ("element_label", "tso", "n_cnec", "n_active_mtu",
                                "part (%)", "valeur (€/MW)") if c in top_elem.columns]
            L += ["**Les 10 ouvrages les plus contraignants**", "",
                  top_elem[show].rename(columns={"element_label": "ouvrage",
                                                 "n_cnec": "nb aleas",
                                                 "n_active_mtu": "MTU actifs"})
                  .to_markdown(index=False), ""]

    # -- stabilite ----------------------------------------------------------
    stability = stability_across_months(shadow, top_n=30, eps=eps)
    L += ["### Stabilite du palmares", ""]
    if stability.empty:
        L += [
            "Un seul mois dans le pilote : la stabilite ne peut pas etre evaluee. "
            "Ce controle prendra son sens une fois la periode etendue.",
            "",
        ]
    else:
        L += [
            stability.to_markdown(index=False),
            "",
            "**Lecture.** Un indice de Jaccard eleve indique des goulets structurels ; "
            "un indice faible, des congestions dependant des conditions du moment "
            "(meteo, indisponibilites). L'interpretation de tout le reste en depend.",
            "",
        ]

    # -- par GRT ------------------------------------------------------------
    if "tso" in activity.columns:
        tso = by_tso(activity)
        tso_out = tso.copy()
        tso_out["part_valeur"] = (tso_out["part_valeur"] * 100).round(1)
        tso_out["valeur_eur_par_mw"] = tso_out["valeur_eur_par_mw"].round(0)
        L += ["### Repartition par gestionnaire de reseau", "",
              tso_out.to_markdown(index=False), ""]

    # -- A3 valeur ----------------------------------------------------------
    L += ["---", "", "## A3 — Valeur des contraintes", ""]
    dist = shadow_price_distribution(shadow, eps)
    L += [dist.round(2).to_markdown(index=False), ""]

    flagged = flag_active(shadow, eps)
    active_prices = flagged.loc[flagged["is_active"], "shadow_price"]
    L += [f"![prix](figures/{fg.fig_shadow_prices(active_prices, fig_dir)})", ""]

    per_mtu = congestion_hours_profile(shadow, eps)
    hourly = hourly_pattern(per_mtu)
    L += [f"![temporel](figures/{fg.fig_temporal(per_mtu, hourly, fig_dir)})", ""]
    L += [
        "**Avertissement d'interpretation.** Le prix ombre est une grandeur "
        "*marginale* : il chiffre le benefice d'UN megawatt supplementaire sur "
        "l'element, a la solution retenue. Il ne s'extrapole pas a un renforcement "
        "de grande ampleur, qui deplacerait la solution ailleurs sur le polytope et "
        "ferait apparaitre d'autres contraintes. Cette limite doit figurer dans le "
        "rapport final.",
        "",
    ]

    # -- A5 RAM / AMR -------------------------------------------------------
    L += ["---", "", "## A5 — Marge offerte au marche et poids de l'AMR", ""]
    if domain is None or domain.empty:
        L += [
            "Dataset `final_domain` absent : cette section necessite les colonnes "
            "de decomposition du RAM. Lancez `fbpilot fetch --datasets final_domain`.",
            "",
        ]
    else:
        try:
            stats = ram_decomposition(domain)
            absents = stats.attrs.get("postes_absents", [])
            amr = amr_share(domain)
            g = amr.attrs["global"]
            L += [
                stats.round(1).to_markdown(index=False),
                "",
            ]
            if absents:
                L += [f"Postes absents de ce jeu : `{', '.join(absents)}`.", ""]
            L += [
                f"- Lignes exploitables : **{_num(g['n_lignes_exploitables'])}** "
                f"({_num(g['n_lignes_ecartees_ram_faible'])} ecartees pour RAM trop faible)",
                f"- Lignes comportant un AMR non nul : **{_pct(g['part_lignes_avec_amr'])}**",
                f"- Part moyenne de l'AMR dans le RAM : **{_pct(g['amr_share_moyen'])}** "
                f"(mediane {_pct(g['amr_share_median'])})",
                "",
                f"![ram](figures/{fg.fig_ram(stats, amr, fig_dir)})",
                "",
                "**Enjeu.** L'AMR est la capacite ajoutee pour atteindre le seuil "
                "reglementaire minimal. Elle n'existe pas physiquement : si le marche "
                "l'utilise, la surcharge devra etre resorbee par du redispatching "
                "finance par les tarifs de reseau. Chiffrer sa part, c'est chiffrer un "
                "arbitrage politique explicite entre integration du marche et cout de "
                "la congestion.",
                "",
            ]

            linked = link_amr_to_activity(amr, activity)
            corr = linked.attrs.get("correlations", {})
            if corr:
                L += ["### Lien entre AMR et activite", ""]
                L += [
                    f"- CNEC apparies : {corr['n_cnec']}",
                    f"- Correlation de Spearman, part d'AMR contre taux d'activite : "
                    f"**{corr['spearman_amr_share_vs_activite']:.3f}**",
                    f"- Correlation de Spearman, AMR en MW contre valeur cumulee : "
                    f"**{corr['spearman_amr_mw_vs_valeur']:.3f}**",
                    "",
                    "**Prudence.** Correlation descriptive uniquement. Un element deja "
                    "tres charge recoit a la fois davantage d'AMR et se sature plus "
                    "souvent : le lien peut etre entierement confondu. C'est une piste "
                    "pour l'etape suivante, pas une conclusion.",
                    "",
                ]
        except KeyError as exc:
            L += [f"Analyse impossible : {exc}", ""]

    # -- identite -----------------------------------------------------------
    L += ["---", "", "## Diagnostic d'identite des CNEC", ""]
    ident = identity_diagnostic(domain if domain is not None and not domain.empty else shadow)
    if "error" in ident:
        L += [f"{ident['error']}", ""]
    else:
        L += [
            f"- Cles textuelles distinctes : **{_num(ident['n_cnec_key'])}**",
            f"- Signatures PTDF distinctes : **{_num(ident['n_ptdf_signature'])}**",
            f"- Signatures portant plusieurs cles (sur-comptage) : "
            f"**{ident['signatures_multi_cles']}** ({_pct(ident['taux_sur_comptage'])})",
            f"- Cles portant plusieurs signatures : **{ident['cles_multi_signatures']}**",
            "",
            "**Ce n'est pas un defaut du pipeline, c'est un resultat.** L'ecart entre "
            "les deux identifiants mesure l'ampleur du probleme d'identite dans les "
            "donnees publiees. Une signature PTDF portant plusieurs cles designe un "
            "meme ouvrage ecrit de plusieurs facons : sans fusion, il serait compte "
            "plusieurs fois et son importance sous-estimee.",
            "",
        ]
        if ident.get("exemples_sur_comptage"):
            L += ["### Exemples de libelles a fusionner", ""]
            for ex in ident["exemples_sur_comptage"][:5]:
                L.append(f"- signature `{ex['signature']}` — {ex['n_cles']} libelles :")
                for lab in ex["libelles"]:
                    L.append(f"  - `{lab}`")
            L.append("")

    # -- suite --------------------------------------------------------------
    L += [
        "---",
        "",
        "## Ce qu'il reste a faire",
        "",
        "1. Trancher la fusion des libelles reperes ci-dessus, et documenter la regle.",
        "2. Etendre la periode a janvier 2024 – septembre 2025 pour rendre l'analyse",
        "   de stabilite exploitable.",
        "3. Brancher ENTSO-E : production eolienne et solaire, charge, prix zonaux —",
        "   c'est ce qui permettra de passer de la description aux determinants (A4).",
        "4. Verifier la perte liee au fait que le parseur ne conserve que la premiere",
        "   contingence de chaque enregistrement.",
        "",
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    report = "\n".join(L)
    (out_dir / "02_analyses_pilote.md").write_text(report, encoding="utf-8")
    return report

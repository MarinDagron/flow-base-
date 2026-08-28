"""Figures. Meme palette que le cours, pour la continuite visuelle du rapport."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAVY = "#12314F"
TEAL = "#0E7C7B"
AMBER = "#D98324"
RED = "#B3403B"
GREY = "#8A93A0"
LIGHT = "#E8EDF2"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": NAVY,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _save(fig, out_dir: Path, name: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path.name


def fig_concentration(curve: pd.DataFrame, metrics: dict, out_dir: Path) -> str:
    """Courbe de concentration facon Lorenz, avec les seuils annotes."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    if curve.empty:
        ax.text(0.5, 0.5, "Aucune contrainte active", ha="center", transform=ax.transAxes)
        return _save(fig, out_dir, "a1_concentration")

    x = np.concatenate([[0], curve["share_of_cnecs"].to_numpy()]) * 100
    y = np.concatenate([[0], curve["cumulative_share"].to_numpy()]) * 100

    ax.plot([0, 100], [0, 100], color=GREY, lw=1.0, ls="--", label="repartition uniforme")
    ax.plot(x, y, color=TEAL, lw=2.2, label="observe")
    ax.fill_between(x, x, y, where=(y >= x), color=TEAL, alpha=0.12)

    n_active = metrics.get("n_cnec_ever_active", 0)
    for threshold, color in ((50, AMBER), (80, RED)):
        key = f"n_cnec_for_{threshold}pct"
        if key not in metrics:
            continue
        n = metrics[key]
        xi = n / n_active * 100
        ax.plot([xi, xi], [0, threshold], color=color, lw=1.0, ls=":")
        ax.plot([0, xi], [threshold, threshold], color=color, lw=1.0, ls=":")
        ax.plot(xi, threshold, "o", color=color, ms=5)
        ax.annotate(
            f"{n} CNEC = {threshold} %",
            xy=(xi, threshold),
            xytext=(xi + 5, threshold - 12),
            fontsize=8,
            color=color,
        )

    ax.set_xlabel("Part des CNEC actifs, classes par frequence decroissante (%)")
    ax.set_ylabel("Part cumulee des MTU contraints (%)")
    ax.set_title("A1 — Concentration de la contrainte reseau")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "a1_concentration")


def fig_top_cnec(activity: pd.DataFrame, out_dir: Path, top_n: int = 20) -> str:
    """Palmares : frequence d'activation et valeur, cote a cote."""
    top = activity[activity["n_active_mtu"] > 0].head(top_n).iloc[::-1]
    if top.empty:
        fig, ax = plt.subplots(figsize=(7, 2))
        ax.text(0.5, 0.5, "Aucune contrainte active", ha="center", transform=ax.transAxes)
        return _save(fig, out_dir, "a1_top_cnec")

    labels = [
        (str(r.get("cnec_name", ""))[:34] or str(r["cnec_key"])[:10])
        for _, r in top.iterrows()
    ]
    y = np.arange(len(top))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, max(3.5, 0.32 * len(top))), sharey=True)

    ax = axes[0]
    ax.barh(y, top["activity_rate"] * 100, color=TEAL, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel("Part des MTU ou la contrainte est active (%)")
    ax.set_title("Frequence d'activation")

    ax = axes[1]
    ax.barh(y, top["value_eur_per_mw"], color=AMBER, height=0.7)
    ax.set_xlabel("Valeur cumulee (€ par MW de capacite)")
    ax.set_title("Valeur marginale cumulee")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=LIGHT, lw=0.8)
        ax.set_axisbelow(True)

    fig.suptitle(f"Les {len(top)} CNEC les plus contraignants", fontsize=11, weight="bold")
    fig.text(
        0.5,
        -0.03,
        "La valeur est marginale : elle chiffre le gain d'UN megawatt supplementaire, "
        "et ne s'extrapole pas a un renforcement de grande ampleur.",
        ha="center",
        fontsize=7.4,
        color=GREY,
        style="italic",
    )
    return _save(fig, out_dir, "a1_top_cnec")


def fig_shadow_prices(df_active: pd.Series, out_dir: Path) -> str:
    """Distribution des prix ombres, en echelle logarithmique."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    ax = axes[0]
    if len(df_active):
        ax.hist(df_active, bins=60, color=TEAL, alpha=0.85)
    ax.set_xlabel("Prix ombre (€/MWh)")
    ax.set_ylabel("Nombre d'occurrences")
    ax.set_title("Distribution, echelle lineaire")

    ax = axes[1]
    if len(df_active):
        positive = df_active[df_active > 0]
        ax.hist(positive, bins=np.logspace(-2, np.log10(max(positive.max(), 1)), 50),
                color=AMBER, alpha=0.85)
        ax.set_xscale("log")
    ax.set_xlabel("Prix ombre (€/MWh, echelle log)")
    ax.set_title("Distribution, echelle logarithmique")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A3 — Valeur des contraintes actives", fontsize=11, weight="bold")
    return _save(fig, out_dir, "a3_prix_ombres")


def fig_temporal(per_mtu: pd.DataFrame, hourly: pd.DataFrame, out_dir: Path) -> str:
    """Chronique des congestions et profil horaire moyen."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))

    ax = axes[0]
    ts = pd.to_datetime(per_mtu["mtu_utc"])
    ax.fill_between(ts, 0, per_mtu["n_actives"], color=TEAL, alpha=0.35, step="mid")
    ax.plot(ts, per_mtu["n_actives"], color=TEAL, lw=0.7)
    ax.set_ylabel("Contraintes actives simultanement")
    ax.set_title("Chronique des congestions")
    ax.tick_params(axis="x", labelsize=7, rotation=30)

    ax = axes[1]
    ax.bar(hourly["heure_locale"], hourly["n_actives_moy"], color=AMBER, width=0.75)
    ax.set_xlabel("Heure locale")
    ax.set_ylabel("Contraintes actives (moyenne)")
    ax.set_title("Profil horaire moyen")
    ax.set_xticks(range(0, 24, 3))

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "a3_temporel")


def fig_ram(stats: pd.DataFrame, amr: pd.DataFrame, out_dir: Path) -> str:
    """Postes du RAM et distribution de la part d'AMR."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))

    ax = axes[0]
    order = ["fmax", "fref", "frm", "fav", "amr", "ram"]
    s = stats[stats["poste"].isin(order)].set_index("poste").reindex(order).dropna(how="all")
    colors = {"fmax": NAVY, "fref": GREY, "frm": GREY, "fav": GREY, "amr": RED, "ram": TEAL}
    ax.bar(s.index, s["moyenne"], color=[colors.get(i, GREY) for i in s.index])
    ax.set_ylabel("MW (moyenne)")
    ax.set_title("Postes de la marge, en moyenne")
    ax.axhline(0, color=NAVY, lw=0.8)

    ax = axes[1]
    if not amr.empty:
        ax.hist(amr["amr_share_moy"] * 100, bins=40, color=RED, alpha=0.8)
        med = amr["amr_share_moy"].median() * 100
        ax.axvline(med, color=NAVY, lw=1.4, ls="--")
        ax.annotate(f"mediane {med:.1f} %", xy=(med, ax.get_ylim()[1] * 0.85),
                    xytext=(med + 2, ax.get_ylim()[1] * 0.85), fontsize=8, color=NAVY)
    ax.set_xlabel("Part de l'AMR dans le RAM (%)")
    ax.set_ylabel("Nombre de CNEC")
    ax.set_title("Poids de la capacite reglementaire")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A5 — Decomposition de la marge offerte au marche", fontsize=11, weight="bold")
    return _save(fig, out_dir, "a5_ram_amr")


def fig_coverage(coverage: pd.DataFrame, out_dir: Path) -> str:
    """Controle qualite : stabilite du nombre de lignes par MTU."""
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    ts = pd.to_datetime(coverage["mtu_utc"])
    ax.plot(ts, coverage["n_lignes"], color=NAVY, lw=0.8)
    suspects = coverage[coverage["suspect"]]
    if not suspects.empty:
        ax.scatter(
            pd.to_datetime(suspects["mtu_utc"]),
            suspects["n_lignes"],
            color=RED,
            s=14,
            zorder=3,
            label=f"{len(suspects)} MTU suspects",
        )
        ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("Lignes par MTU")
    ax.set_title("Controle de couverture — une chute signale un telechargement partiel")
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "qa_couverture")

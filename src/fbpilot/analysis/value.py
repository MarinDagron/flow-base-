"""A3 (valeur), A5 (RAM et AMR) et le diagnostic d'identite des CNEC."""

from __future__ import annotations

import pandas as pd

from fbpilot.analysis.concentration import DEFAULT_EPS, flag_active, period_of

# ---------------------------------------------------------------------------
# A3 — Valeur des contraintes
# ---------------------------------------------------------------------------


def shadow_price_distribution(df: pd.DataFrame, eps: float = DEFAULT_EPS) -> pd.DataFrame:
    """Distribution des prix ombres, conditionnellement a l'activite.

    On ne decrit que les valeurs strictement positives : melanger les zeros
    ecraserait la distribution et rendrait la mediane inutile.
    """
    d = flag_active(df, eps)
    active = d.loc[d["is_active"], "shadow_price"]
    if active.empty:
        return pd.DataFrame([{"n": 0}])

    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    row = {"n_observations_actives": int(len(active)), "moyenne": float(active.mean())}
    for q in quantiles:
        row[f"q{int(q * 100)}"] = float(active.quantile(q))
    row["max"] = float(active.max())
    return pd.DataFrame([row])


def congestion_hours_profile(df: pd.DataFrame, eps: float = DEFAULT_EPS) -> pd.DataFrame:
    """Profil horaire des congestions : combien de contraintes actives par MTU.

    Un marche ou une seule contrainte est active a la fois n'a pas la meme
    nature qu'un marche ou dix le sont simultanement : dans le second cas, le
    domaine est contraint sur plusieurs faces et les prix zonaux sont bien plus
    difficiles a anticiper.
    """
    d = flag_active(df, eps)
    per_mtu = (
        d.groupby("mtu_utc")
        .agg(
            n_actives=("is_active", "sum"),
            valeur_totale=("shadow_price", lambda s: float(s[s > eps].sum())),
        )
        .reset_index()
    )
    per_mtu["heure_locale"] = (
        pd.to_datetime(per_mtu["mtu_utc"]).dt.tz_convert("Europe/Amsterdam").dt.hour
    )
    return per_mtu


def hourly_pattern(per_mtu: pd.DataFrame) -> pd.DataFrame:
    """Moyenne du nombre de contraintes actives par heure de la journee."""
    return (
        per_mtu.groupby("heure_locale")
        .agg(
            n_actives_moy=("n_actives", "mean"),
            part_mtu_congestionnes=("n_actives", lambda s: float((s > 0).mean())),
            valeur_moy=("valeur_totale", "mean"),
        )
        .reset_index()
    )


# ---------------------------------------------------------------------------
# A5 — Decomposition du RAM et poids de l'AMR
# ---------------------------------------------------------------------------

RAM_COMPONENTS = ["fmax", "fref", "frm", "fav", "amr", "ram"]


def ram_decomposition(domain: pd.DataFrame) -> pd.DataFrame:
    """Poids moyen de chaque poste dans la marge offerte au marche.

    Attend le dataset ``final_domain``. Les postes absents sont ignores : la
    nomenclature varie d'une region a l'autre (Core expose fref et fav, le
    calcul nordique fait apparaitre f0, fra et faac).
    """
    present = [c for c in RAM_COMPONENTS if c in domain.columns]
    missing = set(RAM_COMPONENTS) - set(present)
    if "ram" not in present:
        raise KeyError("Colonne 'ram' absente : impossible de decomposer la marge")

    d = domain.copy()
    for c in present:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    stats = d[present].describe().T[["mean", "50%", "min", "max"]]
    stats.columns = ["moyenne", "mediane", "min", "max"]
    stats["taux_vide"] = d[present].isna().mean()
    stats = stats.reset_index().rename(columns={"index": "poste"})
    stats.attrs["postes_absents"] = sorted(missing)
    return stats


def amr_share(domain: pd.DataFrame, min_ram: float = 1.0) -> pd.DataFrame:
    """Part de la marge offerte au marche qui provient de l'AMR.

    L'AMR est la capacite ajoutee pour atteindre le seuil reglementaire minimal.
    Elle n'existe pas physiquement : si le marche l'utilise, la surcharge devra
    etre resorbee par du redispatching finance par les tarifs de reseau.
    Mesurer sa part, c'est chiffrer un arbitrage politique explicite.

    Les RAM quasi nuls sont ecartes du ratio : ils produisent des parts
    aberrantes sans signification economique.
    """
    for col in ("amr", "ram"):
        if col not in domain.columns:
            raise KeyError(f"Colonne '{col}' absente")

    d = domain.copy()
    d["amr"] = pd.to_numeric(d["amr"], errors="coerce").fillna(0.0)
    d["ram"] = pd.to_numeric(d["ram"], errors="coerce")

    usable = d[d["ram"] > min_ram].copy()
    usable["amr_share"] = (usable["amr"] / usable["ram"]).clip(0, 1)

    by_cnec = (
        usable.groupby("cnec_key")
        .agg(
            n_obs=("amr_share", "size"),
            amr_share_moy=("amr_share", "mean"),
            amr_moy_mw=("amr", "mean"),
            ram_moy_mw=("ram", "mean"),
        )
        .reset_index()
    )
    by_cnec.attrs["global"] = {
        "n_lignes_exploitables": int(len(usable)),
        "n_lignes_ecartees_ram_faible": int(len(d) - len(usable)),
        "part_lignes_avec_amr": float((usable["amr"] > 0).mean()),
        "amr_share_moyen": float(usable["amr_share"].mean()),
        "amr_share_median": float(usable["amr_share"].median()),
    }
    return by_cnec.sort_values("amr_share_moy", ascending=False).reset_index(drop=True)


def link_amr_to_activity(
    amr_by_cnec: pd.DataFrame, activity: pd.DataFrame
) -> pd.DataFrame:
    """Les CNEC a fort AMR sont-ils plus souvent actifs ?

    Correlation descriptive uniquement. Un lien positif ne prouve rien sur la
    causalite : un element deja tres charge recoit a la fois plus d'AMR et se
    sature plus souvent. C'est une piste, pas une conclusion.
    """
    merged = amr_by_cnec.merge(
        activity[["cnec_key", "n_active_mtu", "activity_rate", "value_eur_per_mw"]],
        on="cnec_key",
        how="inner",
    )
    if len(merged) < 3:
        merged.attrs["correlations"] = {}
        return merged

    merged.attrs["correlations"] = {
        "pearson_amr_share_vs_activite": float(
            merged["amr_share_moy"].corr(merged["activity_rate"])
        ),
        "spearman_amr_share_vs_activite": float(
            merged["amr_share_moy"].corr(merged["activity_rate"], method="spearman")
        ),
        "spearman_amr_mw_vs_valeur": float(
            merged["amr_moy_mw"].corr(merged["value_eur_per_mw"], method="spearman")
        ),
        "n_cnec": int(len(merged)),
    }
    return merged


# ---------------------------------------------------------------------------
# Diagnostic d'identite — un resultat, pas une corvee
# ---------------------------------------------------------------------------


def identity_diagnostic(df: pd.DataFrame) -> dict:
    """Compare la cle textuelle et la signature PTDF.

    Les deux identifiants devraient coincider si les libelles etaient propres.
    Leurs divergences mesurent l'ampleur du probleme d'identite dans les donnees
    publiees :

      - une signature PTDF portant plusieurs cles = un meme ouvrage physique
        ecrit de plusieurs facons (sur-comptage) ;
      - une cle portant plusieurs signatures = un meme libelle recouvrant des
        ouvrages differents, ou des PTDF qui bougent dans le temps (sous-comptage,
        ou simple sensibilite du reseau — a distinguer).
    """
    out: dict = {}
    if "ptdf_signature" not in df.columns:
        out["error"] = "signature PTDF absente (pas de colonnes ptdf_ dans ce dataset)"
        return out

    out["n_cnec_key"] = int(df["cnec_key"].nunique())
    out["n_ptdf_signature"] = int(df["ptdf_signature"].nunique())

    sig_to_keys = df.groupby("ptdf_signature")["cnec_key"].nunique()
    key_to_sigs = df.groupby("cnec_key")["ptdf_signature"].nunique()

    out["signatures_multi_cles"] = int((sig_to_keys > 1).sum())
    out["cles_multi_signatures"] = int((key_to_sigs > 1).sum())
    out["taux_sur_comptage"] = (
        float((sig_to_keys > 1).mean()) if len(sig_to_keys) else 0.0
    )

    suspects = sig_to_keys[sig_to_keys > 1].sort_values(ascending=False).head(10)
    examples = []
    for sig, n_keys in suspects.items():
        variantes = (
            df.loc[df["ptdf_signature"] == sig, "cnec_key_parts"].dropna().unique()[:4]
        )
        examples.append(
            {"signature": str(sig)[:12], "n_cles": int(n_keys),
             "libelles": [str(v)[:60] for v in variantes]}
        )
    out["exemples_sur_comptage"] = examples
    return out


def coverage_check(df: pd.DataFrame) -> pd.DataFrame:
    """Combien de lignes et de CNEC distincts par MTU, et est-ce stable ?

    Une chute brutale du nombre de lignes un jour donne signale presque toujours
    un telechargement partiel, pas un evenement de marche. A verifier avant de
    conclure quoi que ce soit.
    """
    per_mtu = (
        df.groupby("mtu_utc")
        .agg(n_lignes=("cnec_key", "size"), n_cnec=("cnec_key", "nunique"))
        .reset_index()
    )
    med = per_mtu["n_lignes"].median()
    per_mtu["ecart_relatif_median"] = (per_mtu["n_lignes"] - med) / max(med, 1)
    per_mtu["suspect"] = per_mtu["ecart_relatif_median"].abs() > 0.5
    return per_mtu


def summarize_period(df: pd.DataFrame, eps: float = DEFAULT_EPS) -> dict:
    """Chiffres de cadrage a placer en tete de rapport."""
    d = flag_active(df, eps)
    period = period_of(d)
    mtu_with_congestion = d.groupby("mtu_utc")["is_active"].any()
    return {
        "periode": period.describe(),
        "n_mtu": period.n_mtu,
        "n_journees": period.n_days,
        "n_lignes": int(len(d)),
        "n_cnec_observes": int(d["cnec_key"].nunique()),
        "n_cnec_jamais_actifs": int(
            d.groupby("cnec_key")["is_active"].any().eq(False).sum()
        ),
        "part_mtu_avec_congestion": float(mtu_with_congestion.mean()),
        "n_activations": int(d["is_active"].sum()),
        "activations_par_mtu": float(d["is_active"].sum() / max(period.n_mtu, 1)),
    }

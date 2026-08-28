"""A1 — Concentration : quels CNEC contraignent effectivement le marche.

Definitions retenues, a citer telles quelles dans le rapport
--------------------------------------------------------------
On appelle **contrainte active** un CNEC dont le prix ombre est strictement
positif pour un MTU donne. Ce n'est PAS la meme chose que ``presolved`` :

  - ``presolved``   : la contrainte borne le domaine (propriete geometrique du
                      polytope, connue avant le couplage) ;
  - **active**      : la contrainte est saturee a la solution retenue (propriete
                      du resultat de marche, connue apres le couplage).

Un CNEC peut etre pre-solu tous les jours sans jamais etre actif. Confondre les
deux fausse toute l'analyse de concentration : on compterait la geometrie du
domaine au lieu de compter les congestions reelles.

Le denominateur est toujours le **nombre de MTU de la periode**, jamais le
nombre de lignes : sinon un CNEC present dans plus de fichiers paraitrait plus
souvent actif qu'un autre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Seuil de prix ombre au-dela duquel on considere la contrainte active.
# Strictement positif pour ecarter les zeros numeriques du solveur.
DEFAULT_EPS = 0.01  # €/MWh


@dataclass(frozen=True)
class Period:
    """Perimetre temporel effectivement couvert par les donnees."""

    n_mtu: int
    n_days: int
    first: pd.Timestamp
    last: pd.Timestamp

    def describe(self) -> str:
        return (
            f"{self.n_mtu} MTU sur {self.n_days} journees, "
            f"du {self.first:%Y-%m-%d %H:%M} au {self.last:%Y-%m-%d %H:%M} UTC"
        )


def period_of(df: pd.DataFrame) -> Period:
    return Period(
        n_mtu=int(df["mtu_utc"].nunique()),
        n_days=int(df["business_day"].nunique()),
        first=df["mtu_utc"].min(),
        last=df["mtu_utc"].max(),
    )


def flag_active(df: pd.DataFrame, eps: float = DEFAULT_EPS) -> pd.DataFrame:
    """Ajoute la colonne booleenne ``is_active``.

    Les prix ombres manquants sont traites comme des contraintes inactives :
    l'endpoint ne renseigne un prix que pour les contraintes qui en ont un.
    """
    if "shadow_price" not in df.columns:
        raise KeyError(
            "Colonne 'shadow_price' absente. L'analyse de concentration a besoin "
            "du dataset shadow_prices, pas du domaine seul."
        )
    out = df.copy()
    sp = pd.to_numeric(out["shadow_price"], errors="coerce")
    out["shadow_price"] = sp
    out["is_active"] = sp.notna() & (sp > eps)
    return out


def activity_by_cnec(
    df: pd.DataFrame,
    eps: float = DEFAULT_EPS,
    label_cols: tuple[str, ...] = ("cnec_name", "contingency_name", "tso", "direction"),
) -> pd.DataFrame:
    """Une ligne par CNEC : frequence d'activation et valeur cumulee.

    ``value_eur_per_mw`` est la somme des prix ombres sur la periode. Son
    interpretation est precise : c'est le benefice qu'aurait rapporte
    **un megawatt supplementaire** sur cet element, cumule sur la periode.
    C'est une grandeur *marginale*, valable localement — elle ne s'extrapole pas
    a un renforcement de 500 MW, qui deplacerait la solution ailleurs sur le
    polytope. A dire explicitement dans le rapport.
    """
    d = flag_active(df, eps)
    period = period_of(d)

    labels = [c for c in label_cols if c in d.columns]
    agg = {
        "n_active_mtu": ("is_active", "sum"),
        "n_observed_mtu": ("mtu_utc", "nunique"),
        "value_eur_per_mw": ("shadow_price", lambda s: float(s[s > eps].sum())),
        "shadow_price_max": ("shadow_price", "max"),
        "shadow_price_mean_when_active": (
            "shadow_price",
            lambda s: float(s[s > eps].mean()) if (s > eps).any() else np.nan,
        ),
    }
    out = d.groupby("cnec_key", dropna=False).agg(**agg).reset_index()

    # Libelle d'affichage : la forme NORMALISEE, jamais une graphie brute.
    # Sinon deux lignes regroupees sous la meme cle s'affichent sous des noms
    # differents selon la graphie tiree au sort, ce qui donne l'impression
    # trompeuse que la fusion n'a pas eu lieu.
    if "element_label" in d.columns:
        out = out.merge(
            d.groupby("cnec_key")["element_label"].first().reset_index(),
            on="cnec_key",
            how="left",
        )

    if labels:
        lookup = (
            d.groupby("cnec_key")[labels]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "")
            .reset_index()
        )
        out = out.merge(lookup, on="cnec_key", how="left")

    out["n_active_mtu"] = out["n_active_mtu"].astype(int)
    out["activity_rate"] = out["n_active_mtu"] / period.n_mtu
    out["value_share"] = out["value_eur_per_mw"] / max(out["value_eur_per_mw"].sum(), 1e-9)

    return out.sort_values("n_active_mtu", ascending=False).reset_index(drop=True)


def activity_by_element(df: pd.DataFrame, eps: float = DEFAULT_EPS) -> pd.DataFrame:
    """Meme analyse, agregee au niveau de l'ouvrage physique.

    Un ouvrage est compte actif pour un MTU des qu'AU MOINS UN de ses CNEC l'est.
    C'est le bon denombrement pour une question de planification : on ne renforce
    pas un alea, on renforce une ligne.
    """
    d = flag_active(df, eps)
    if "element_key" not in d.columns:
        raise KeyError("Appliquez build_element_key avant cette analyse")
    period = period_of(d)

    active_mtu = (
        d[d["is_active"]].groupby("element_key")["mtu_utc"].nunique().rename("n_active_mtu")
    )
    value = (
        d[d["is_active"]].groupby("element_key")["shadow_price"].sum().rename("value_eur_per_mw")
    )
    n_cnec = d.groupby("element_key")["cnec_key"].nunique().rename("n_cnec")
    label = d.groupby("element_key")["element_label"].first()
    tso = (
        d.groupby("element_key")["tso"].first()
        if "tso" in d.columns
        else pd.Series(dtype="object")
    )

    out = (
        pd.concat([label, tso.rename("tso"), n_cnec, active_mtu, value], axis=1)
        .reset_index()
        .fillna({"n_active_mtu": 0, "value_eur_per_mw": 0.0})
    )
    out["n_active_mtu"] = out["n_active_mtu"].astype(int)
    out["activity_rate"] = out["n_active_mtu"] / period.n_mtu
    return out.sort_values("n_active_mtu", ascending=False).reset_index(drop=True)


def concentration_curve(
    activity: pd.DataFrame, by: str = "n_active_mtu", key: str | None = None
) -> pd.DataFrame:
    """Courbe de concentration cumulee sur les entites effectivement actives.

    Les entites jamais actives sont exclues : les inclure gonflerait
    artificiellement la concentration (il suffirait d'observer davantage
    d'elements inertes pour que la courbe paraisse plus concentree).

    ``key`` designe la colonne d'identification. Par defaut elle est deduite :
    la meme courbe sert a la maille CNEC (``cnec_key``) et a la maille element
    de reseau (``element_key``), et coder l'une en dur faisait echouer l'autre.
    """
    if key is None:
        for candidat in ("cnec_key", "element_key"):
            if candidat in activity.columns:
                key = candidat
                break
        else:
            raise KeyError(
                "Aucune colonne d'identification trouvee (ni 'cnec_key' ni "
                f"'element_key'). Colonnes presentes : {list(activity.columns)}"
            )
    elif key not in activity.columns:
        raise KeyError(f"Colonne '{key}' absente : {list(activity.columns)}")

    active = activity[activity[by] > 0].sort_values(by, ascending=False).reset_index(drop=True)
    if active.empty:
        return pd.DataFrame(columns=["rank", "share_of_cnecs", "cumulative_share", key])

    total = active[by].sum()
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(active) + 1),
            "share_of_cnecs": np.arange(1, len(active) + 1) / len(active),
            "cumulative_share": active[by].cumsum() / total,
            key: active[key].to_numpy(),
        }
    )


def concentration_metrics(activity: pd.DataFrame, by: str = "n_active_mtu") -> dict:
    """Indicateurs synthetiques de concentration."""
    active = activity[activity[by] > 0]
    n_active = len(active)
    if n_active == 0:
        return {"n_cnec_observed": int(len(activity)), "n_cnec_ever_active": 0}

    values = active[by].sort_values(ascending=False).to_numpy(dtype=float)
    shares = values / values.sum()
    cum = shares.cumsum()

    def n_for(threshold: float) -> int:
        return int(np.searchsorted(cum, threshold) + 1)

    return {
        "n_cnec_observed": int(len(activity)),
        "n_cnec_ever_active": n_active,
        "n_cnec_for_50pct": n_for(0.50),
        "n_cnec_for_80pct": n_for(0.80),
        "n_cnec_for_95pct": n_for(0.95),
        "share_top10": float(shares[:10].sum()),
        "hhi": float((shares**2).sum()),
        "gini": _gini(values),
    }


def _gini(values: np.ndarray) -> float:
    """Coefficient de Gini sur la distribution d'activite."""
    v = np.sort(values)
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(v) / (n * v.sum()))


def stability_across_months(
    df: pd.DataFrame, top_n: int = 30, eps: float = DEFAULT_EPS
) -> pd.DataFrame:
    """La liste des CNEC dominants est-elle stable d'un mois a l'autre ?

    Compare le top N de chaque mois au precedent par indice de Jaccard.
    Un Jaccard eleve signifie que les goulets sont structurels ; un Jaccard
    faible, qu'ils dependent des conditions du moment (meteo, indisponibilites)
    — et cela oriente toute l'interpretation.
    """
    d = flag_active(df, eps)
    d = d.copy()
    # to_period() perd le fuseau : on regroupe donc sur business_day, deja
    # exprime en heure marche, ce qui est de toute facon la bonne maille.
    d["month"] = d["business_day"].astype(str).str.slice(0, 7)

    tops: dict[str, set[str]] = {}
    for month, chunk in d.groupby("month"):
        ranked = (
            chunk[chunk["is_active"]]
            .groupby("cnec_key")
            .size()
            .sort_values(ascending=False)
            .head(top_n)
        )
        tops[month] = set(ranked.index)

    months = sorted(tops)
    rows = []
    for prev, cur in zip(months, months[1:], strict=False):
        a, b = tops[prev], tops[cur]
        union = len(a | b)
        rows.append(
            {
                "mois_precedent": prev,
                "mois": cur,
                "taille_top_n": len(b),
                "communs": len(a & b),
                "jaccard": round(len(a & b) / union, 3) if union else np.nan,
            }
        )
    return pd.DataFrame(rows)


def by_tso(activity: pd.DataFrame) -> pd.DataFrame:
    """Repartition de l'activite et de la valeur par gestionnaire de reseau."""
    if "tso" not in activity.columns:
        raise KeyError("Colonne 'tso' absente")
    out = (
        activity.groupby("tso")
        .agg(
            n_cnec=("cnec_key", "nunique"),
            n_cnec_actifs=("n_active_mtu", lambda s: int((s > 0).sum())),
            mtu_actifs=("n_active_mtu", "sum"),
            valeur_eur_par_mw=("value_eur_per_mw", "sum"),
        )
        .sort_values("mtu_actifs", ascending=False)
        .reset_index()
    )
    out["part_valeur"] = out["valeur_eur_par_mw"] / max(out["valeur_eur_par_mw"].sum(), 1e-9)
    return out

"""Profilage : construire le dictionnaire de donnees a partir des donnees.

L'objectif du pilote n'est pas d'analyser mais de **savoir ce qu'on a**. Ce
module produit, pour chaque dataset telecharge :

  - une fiche colonne par colonne (type, taux de vide, cardinalite, extremes),
  - un controle de completude temporelle qui distingue une vraie lacune d'un
    changement d'heure,
  - un diagnostic de la cle CNEC.

La sortie est un Markdown a relire et a annoter. C'est le livrable de la
semaine 1 : le dictionnaire de donnees ecrit par vous, pas recopie d'ailleurs.
"""

from __future__ import annotations

import pandas as pd

from fbpilot.normalize.schema import (
    build_cnec_key,
    build_ptdf_signature,
    canonicalize_columns,
    expected_mtu_count,
    report_unmapped_columns,
    validate_cnec_key,
)


def profile_columns(df: pd.DataFrame, max_examples: int = 3) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        n_null = int(s.isna().sum())
        entry = {
            "colonne": col,
            "dtype": str(s.dtype),
            "taux_vide": round(n_null / n, 4) if n else 0.0,
            "cardinalite": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            desc = s.describe()
            entry["min"] = _fmt(desc.get("min"))
            entry["mediane"] = _fmt(desc.get("50%"))
            entry["max"] = _fmt(desc.get("max"))
            entry["exemples"] = ""
        else:
            vals = s.dropna().astype(str).unique()[:max_examples]
            entry["min"] = entry["mediane"] = entry["max"] = ""
            entry["exemples"] = " | ".join(v[:40] for v in vals)
        rows.append(entry)
    return pd.DataFrame(rows)


def _fmt(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{value:,.4g}".replace(",", " ")


def check_time_completeness(df: pd.DataFrame, market_tz: str = "Europe/Amsterdam") -> pd.DataFrame:
    """Compare le nombre de MTU distincts par journee au nombre attendu.

    Un ecart n'est pas forcement une anomalie : les jours de changement d'heure
    comptent legitimement 23 ou 25 heures. La colonne ``verdict`` fait la part
    des choses.
    """
    if "business_day" not in df.columns or "mtu_utc" not in df.columns:
        raise KeyError("Appliquez add_time_columns avant ce controle")

    grouped = df.groupby("business_day")["mtu_utc"].nunique().rename("mtu_observes").reset_index()
    grouped["mtu_attendus"] = grouped["business_day"].map(
        lambda d: expected_mtu_count(str(d), market_tz)
    )
    grouped["ecart"] = grouped["mtu_observes"] - grouped["mtu_attendus"]

    def verdict(row) -> str:
        if row["ecart"] == 0:
            return "ok"
        if row["mtu_attendus"] != 24:
            return "changement d'heure — verifier"
        if row["mtu_observes"] in (92, 96, 100):
            return "granularite 15 min ?"
        return "LACUNE"

    grouped["verdict"] = grouped.apply(verdict, axis=1)
    return grouped


def profile_dataset(df: pd.DataFrame, name: str, market_tz: str = "Europe/Amsterdam") -> dict:
    """Profilage complet d'un dataset brut."""
    from fbpilot.normalize.schema import add_time_columns

    out: dict = {"name": name, "n_rows": int(len(df)), "n_cols": int(df.shape[1])}
    out["raw_columns"] = list(df.columns)

    norm = canonicalize_columns(df)
    out["unmapped_columns"] = report_unmapped_columns(norm)

    try:
        norm = add_time_columns(norm, market_tz=market_tz)
        out["time_check"] = check_time_completeness(norm, market_tz)
        out["mtu_min"] = str(norm["mtu_utc"].min())
        out["mtu_max"] = str(norm["mtu_utc"].max())
    except (KeyError, ValueError) as exc:
        out["time_error"] = str(exc)

    out["columns"] = profile_columns(norm)

    if "cnec_name" in norm.columns and "mtu_utc" in norm.columns:
        try:
            keyed = build_cnec_key(norm)
            try:
                keyed = build_ptdf_signature(keyed)
            except KeyError:
                pass
            out["cnec_key_check"] = validate_cnec_key(keyed)
            out["rows_per_mtu"] = keyed.groupby("mtu_utc").size().describe().round(1).to_dict()
        except KeyError as exc:
            out["cnec_key_error"] = str(exc)

    return out


def to_markdown(profiles: list[dict]) -> str:
    """Assemble les profils en un rapport lisible."""
    lines = [
        "# Dictionnaire de donnees — pilote",
        "",
        "> Genere automatiquement. **A relire et a annoter a la main** : la colonne",
        "> `signification` est vide par construction, c'est a vous de la remplir.",
        "> Ce document est le livrable de la semaine 1.",
        "",
    ]

    for p in profiles:
        lines += [f"## {p['name']}", ""]
        lines.append(f"- Lignes : **{p['n_rows']:,}**".replace(",", " "))
        lines.append(f"- Colonnes : **{p['n_cols']}**")
        if "mtu_min" in p:
            lines.append(f"- Periode : `{p['mtu_min']}` -> `{p['mtu_max']}`")
        if p.get("rows_per_mtu"):
            r = p["rows_per_mtu"]
            lines.append(
                f"- Lignes par MTU : mediane **{r.get('50%')}**, "
                f"min {r.get('min')}, max {r.get('max')}"
            )
        lines.append("")

        if p.get("unmapped_columns"):
            lines += [
                "### Colonnes non rattachees",
                "",
                "A ajouter dans `COLUMN_ALIASES` une fois leur sens etabli :",
                "",
                "```",
                ", ".join(p["unmapped_columns"]),
                "```",
                "",
            ]

        if "cnec_key_check" in p:
            c = p["cnec_key_check"]
            lines += ["### Cle canonique CNEC", ""]
            lines.append(f"- Cles distinctes : **{c['n_unique_keys']:,}**".replace(",", " "))
            dup = c["n_duplicate_rows_within_mtu"]
            verdict = (
                "OK — la cle est discriminante"
                if dup == 0
                else "**PROBLEME** — la cle est trop grossiere, il manque un champ"
            )
            lines.append(f"- Doublons dans un meme MTU : **{dup}** ({verdict})")
            if "keys_with_multiple_ptdf_signatures" in c:
                lines.append(
                    f"- Cles couvrant plusieurs signatures PTDF : "
                    f"{c['keys_with_multiple_ptdf_signatures']}"
                )
                lines.append(
                    f"- Signatures PTDF couvrant plusieurs cles : "
                    f"{c['ptdf_signatures_with_multiple_keys']} "
                    f"(candidats a une fusion de libelles)"
                )
            lines.append("")

        if "time_check" in p:
            tc = p["time_check"]
            anomalies = tc[tc["verdict"] != "ok"]
            lines += ["### Completude temporelle", ""]
            if anomalies.empty:
                lines.append("Aucune anomalie : toutes les journees sont completes.")
            else:
                lines.append(tc.to_markdown(index=False))
            lines.append("")

        lines += ["### Colonnes", ""]
        cols = p["columns"].copy()
        cols["signification"] = ""
        lines.append(cols.to_markdown(index=False))
        lines += ["", "---", ""]

    return "\n".join(lines)

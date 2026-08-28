"""Normalisation en Polars — meme contrat que ``schema.py``, en nettement plus rapide.

Pourquoi ce portage. Le profilage a montre que ``normalize_domain`` consommait
~99 % du temps de traitement, avec deux points chauds identiques :
``.agg("|".join, axis=1)``, une boucle Python ligne a ligne, mesuree a 74,6 s
et 880 Mo de pic pour une seule journee de ``final_domain`` (301 093 lignes x
24 colonnes PTDF). Polars fait la meme chose avec ``pl.concat_str``, une
operation vectorisee.

Trois choix de conception mericent d'etre explicites.

1. **Les cles restent identiques a celles de la version pandas.** On conserve
   blake2s plutot que le hachage natif de Polars, sinon toutes les
   ``cnec_key`` deja calculees changeraient de valeur. Le hachage se fait sur
   les libelles UNIQUES puis est rediffuse par jointure : sur une journee de
   ``final_domain``, cela represente ~12 000 valeurs a hacher au lieu de
   301 093.

2. **Normalisation Unicode native.** ``str.normalize("NFKD")`` suivi du
   retrait des diacritiques par expression reguliere reproduit exactement
   ``_normalize_label`` — verifie cas par cas contre la version pandas, y
   compris accents, valeurs nulles et chaines vides.

3. **Frontiere explicite avec pandas.** Les fonctions acceptent un DataFrame
   Polars ou pandas et renvoient du Polars. La couche d'analyse
   (``fbpilot.analysis``) consomme encore du pandas : c'est a l'appelant de
   faire ``.to_pandas()`` a cette frontiere, une conversion peu couteuse au
   regard du traitement evite.
"""

from __future__ import annotations

import hashlib

import polars as pl

from fbpilot.normalize.schema import COLUMN_ALIASES, _snake, expected_mtu_count

__all__ = [
    "to_polars",
    "canonicalize_columns",
    "add_time_columns",
    "build_cnec_key",
    "build_element_key",
    "build_ptdf_signature",
    "normalize_domain",
    "validate_cnec_key",
    "expected_mtu_count",
]


def to_polars(df) -> pl.DataFrame:
    """Accepte pandas ou Polars, renvoie du Polars."""
    if isinstance(df, pl.DataFrame):
        return df
    return pl.from_pandas(df)


# ---------------------------------------------------------------------------
# 1. Nommage
# ---------------------------------------------------------------------------


def canonicalize_columns(df) -> pl.DataFrame:
    """Applique les alias connus, puis convertit le reste en snake_case.

    Meme table d'alias que la version pandas — elle reste la source unique de
    verite, ce module ne fait que l'appliquer.
    """
    out = to_polars(df)
    renamed: dict[str, str] = {}
    for col in out.columns:
        if col.startswith("_"):
            renamed[col] = col  # colonnes de tracabilite : intouchables
        elif col in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[col]
        elif "ptdf" in col.lower():
            import re

            zone = re.sub(r"^(hub_|ptdf_?)", "", col, flags=re.IGNORECASE)
            renamed[col] = f"ptdf_{zone.upper()}"
        else:
            renamed[col] = _snake(col)

    # Deux colonnes d'origine peuvent aboutir au meme nom (cas reel : "mtu"
    # cote API et "dateTimeUtc" cote miroir). Polars refuse les doublons, on
    # les fusionne donc explicitement : la premiere valeur non nulle gagne.
    seen: dict[str, list[str]] = {}
    for src, dst in renamed.items():
        seen.setdefault(dst, []).append(src)

    exprs = []
    for dst, sources in seen.items():
        if len(sources) == 1:
            exprs.append(pl.col(sources[0]).alias(dst))
        else:
            exprs.append(pl.coalesce([pl.col(s) for s in sources]).alias(dst))
    return out.select(exprs)


# ---------------------------------------------------------------------------
# 2. Temps
# ---------------------------------------------------------------------------

_TIME_CANDIDATES = ("mtu", "mtu_utc", "date_time_utc", "datetime")


def add_time_columns(df, market_tz: str = "Europe/Amsterdam") -> pl.DataFrame:
    """Derive ``mtu_utc`` (cle de jointure canonique) et ``business_day``."""
    out = to_polars(df)
    source = next((c for c in _TIME_CANDIDATES if c in out.columns), None)
    if source is None:
        raise KeyError(f"Aucune colonne temporelle reconnue. Colonnes : {out.columns}")

    col = pl.col(source)
    if out.schema[source] == pl.String:
        col = col.str.to_datetime(time_zone="UTC", strict=False)
    elif isinstance(out.schema[source], pl.Datetime):
        col = col.dt.replace_time_zone("UTC") if out.schema[source].time_zone is None \
            else col.dt.convert_time_zone("UTC")

    # Polars echoue des l'inference de format quand AUCUNE valeur n'est
    # analysable, la ou pandas rendait des nuls. On uniformise sur le contrat
    # de la version pandas : une ValueError explicite, jamais une
    # ComputeError brute qui ne dit pas quelle colonne est en cause.
    try:
        out = out.with_columns(col.alias("mtu_utc"))
    except pl.exceptions.ComputeError as exc:
        raise ValueError(f"Horodatages non analysables dans '{source}'") from exc

    if out["mtu_utc"].null_count():
        n = out["mtu_utc"].null_count()
        raise ValueError(f"{n} horodatages non analysables dans '{source}'")

    return out.with_columns(
        pl.col("mtu_utc").dt.convert_time_zone(market_tz).dt.date()
        .cast(pl.String).alias("business_day")
    )


# ---------------------------------------------------------------------------
# 3. Identite des CNEC
# ---------------------------------------------------------------------------


def _normalized(col: str) -> pl.Expr:
    """Equivalent vectorise de ``schema._normalize_label``.

    Accents retires, casse unifiee, ponctuation reduite a des underscores.
    Verifie identique a la version pandas sur les cas limites (accents,
    valeurs nulles, chaines vides, ponctuation multiple).
    """
    return (
        pl.col(col)
        .cast(pl.String)
        .str.normalize("NFKD")
        .str.replace_all(r"[̀-ͯ]", "")  # diacritiques isoles par NFKD
        .str.to_uppercase()
        .str.replace_all(r"[^A-Z0-9]+", "_")
        .str.replace_all(r"_+", "_")
        .str.strip_chars("_")
        .fill_null("")
    )


def _blake2s(text: str) -> str:
    return hashlib.blake2s(text.encode("utf-8"), digest_size=8).hexdigest()


def _hash_series(s: pl.Series) -> pl.Series:
    """Hache une colonne de texte en ne calculant qu'une fois par valeur unique.

    C'est ce qui permet de garder blake2s — donc des cles identiques a la
    version pandas — sans en payer le cout ligne a ligne : sur une journee de
    ``final_domain``, ~12 000 valeurs uniques pour 301 093 lignes.
    """
    uniques = s.unique().drop_nulls().to_list()
    table = {v: _blake2s(v) for v in uniques}
    return s.replace_strict(table, default="", return_dtype=pl.String)


def build_cnec_key(
    df,
    fields: tuple[str, ...] = ("cnec_name", "contingency_name", "direction"),
) -> pl.DataFrame:
    """Cle canonique par CNEC : (element surveille, alea, direction)."""
    out = to_polars(df)
    available = [f for f in fields if f in out.columns]
    if not available:
        raise KeyError(f"Aucun des champs {fields} n'est present. Colonnes : {out.columns}")

    out = out.with_columns(
        pl.concat_str([_normalized(f) for f in available], separator="|").alias("cnec_key_parts")
    )
    return out.with_columns(_hash_series(out["cnec_key_parts"]).alias("cnec_key"))


def build_element_key(df, field: str = "cnec_name") -> pl.DataFrame:
    """Cle au niveau de l'OUVRAGE physique, sans l'alea ni la direction."""
    out = to_polars(df)
    if field not in out.columns:
        raise KeyError(f"Colonne '{field}' absente")
    out = out.with_columns(_normalized(field).alias("element_label"))
    return out.with_columns(_hash_series(out["element_label"]).alias("element_key"))


def build_ptdf_signature(df, decimals: int = 3) -> pl.DataFrame:
    """Identifiant *physique* : la signature du vecteur de PTDF arrondi.

    C'est ici que se jouait le point chaud principal du traitement pandas.
    ``pl.concat_str`` remplace la boucle ligne a ligne de
    ``.agg("|".join, axis=1)``.
    """
    out = to_polars(df)
    ptdf_cols = sorted(c for c in out.columns if c.startswith("ptdf_"))
    if not ptdf_cols:
        raise KeyError("Aucune colonne PTDF trouvee")

    rounded = [
        pl.col(c).cast(pl.Float64).round(decimals).fill_null(0.0).cast(pl.String)
        for c in ptdf_cols
    ]
    out = out.with_columns(pl.concat_str(rounded, separator="|").alias("_ptdf_text"))
    return out.with_columns(
        _hash_series(out["_ptdf_text"]).alias("ptdf_signature")
    ).drop("_ptdf_text")


def validate_cnec_key(df) -> dict[str, object]:
    """Controles de coherence : une cle ne doit pas se repeter dans un MTU."""
    out = to_polars(df)
    res: dict[str, object] = {
        "n_rows": out.height,
        "n_unique_keys": out["cnec_key"].n_unique(),
    }

    dupes = out.select(pl.struct(["mtu_utc", "cnec_key"]).is_duplicated().alias("d"))["d"]
    res["n_duplicate_rows_within_mtu"] = int(dupes.sum())
    res["duplicate_rate"] = float(dupes.mean()) if out.height else 0.0
    if dupes.any():
        res["duplicate_examples"] = (
            out.filter(dupes).select(["mtu_utc", "cnec_key_parts"]).head(10).to_dicts()
        )

    if "ptdf_signature" in out.columns:
        by_key = out.group_by("cnec_key").agg(pl.col("ptdf_signature").n_unique().alias("n"))
        res["keys_with_multiple_ptdf_signatures"] = int((by_key["n"] > 1).sum())
        by_sig = out.group_by("ptdf_signature").agg(pl.col("cnec_key").n_unique().alias("n"))
        res["ptdf_signatures_with_multiple_keys"] = int((by_sig["n"] > 1).sum())

    return res


# ---------------------------------------------------------------------------
# Pipeline complet
# ---------------------------------------------------------------------------


def normalize_domain(df, market_tz: str = "Europe/Amsterdam") -> pl.DataFrame:
    """Enchaine les trois etapes. Accepte pandas ou Polars, renvoie du Polars."""
    out = canonicalize_columns(df)
    out = add_time_columns(out, market_tz=market_tz)
    out = build_cnec_key(out)
    out = build_element_key(out)
    try:
        out = build_ptdf_signature(out)
    except KeyError:
        pass  # Certains endpoints n'ont pas de PTDF ; ce n'est pas une erreur.
    return out

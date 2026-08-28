"""Harmonisation des schemas.

La couche brute (``data/raw``) est un depot fidele : on n'y touche pas. Toute la
logique de nettoyage vit ici, et elle est rejouable a volonte sans retelecharger.

Trois problemes traites :

1. **Deux sources, deux nommages.** L'API passe par le parser de jao-py, qui
   convertit en snake_case ; le miroir renvoie le CSV d'export tel quel. Les
   memes grandeurs portent donc des noms differents selon la source.

2. **Le temps.** jao-py renvoie une colonne ``mtu`` localisee en
   Europe/Amsterdam. On en derive ``mtu_utc`` (cle de jointure canonique) et
   ``business_day`` (journee de livraison au sens marche).

3. **L'identite des CNEC.** Il n'existe pas d'identifiant stable. On construit
   ici une cle canonique documentee, et on conserve toujours les colonnes
   brutes a cote pour pouvoir revenir en arriere.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd

# --------------------------------------------------------------------------
# 1. Nommage
# --------------------------------------------------------------------------

# Alias observes cote miroir -> nom canonique du projet.
# A COMPLETER apres le premier telechargement : la fonction
# ``report_unmapped_columns`` vous dira exactement ce qui manque.
COLUMN_ALIASES: dict[str, str] = {
    # temps
    "dateTimeUtc": "mtu",
    "DateTimeUtc": "mtu",
    "date_time_utc": "mtu",
    # identification
    "cnecName": "cnec_name",
    "CnecName": "cnec_name",
    # "cne" (Critical Network Element), pas "cnec" : nomenclature propre a
    # l'endpoint finalComputation (query_final_domain), differente de celle de
    # shadowPrices. Decouvert en executant normalize_domain sur de vraies
    # donnees final_domain API pour la premiere fois (get_data/run.py) --
    # KeyError sur cnec_name jusque-la jamais rencontre car aucun appel
    # precedent n'avait survecu au chargement de ce dataset en memoire.
    "cne_name": "cnec_name",
    "cont_name": "contingency_name",
    "branchName": "branch_name",
    "contingencyName": "contingency_name",
    "contingency_name": "contingency_name",
    "tso": "tso",
    "Tso": "tso",
    "direction": "direction",
    "biddingZoneFrom": "bidding_zone_from",
    "biddingZoneTo": "bidding_zone_to",
    # grandeurs physiques
    "fmax": "fmax",
    "Fmax": "fmax",
    "fref": "fref",
    "Fref": "fref",
    "frm": "frm",
    "Frm": "frm",
    "fav": "fav",
    "Fav": "fav",
    "amr": "amr",
    "Amr": "amr",
    "ram": "ram",
    "Ram": "ram",
    "fall": "fall",
    "fuaf": "fuaf",
    "minRAMfactor": "min_ram_factor",
    "shadowPrice": "shadow_price",
    "ShadowPrice": "shadow_price",
    "presolved": "presolved",
    "Presolved": "presolved",
}

# Colonnes attendues apres normalisation. Leur absence n'est pas fatale
# (le schema JAO evolue), mais elle est signalee.
CORE_COLUMNS = [
    "mtu_utc",
    "business_day",
    "cnec_key",
    "cnec_name",
    "contingency_name",
    "tso",
    "direction",
    "presolved",
    "fmax",
    "fref",
    "frm",
    "fav",
    "amr",
    "ram",
    "shadow_price",
]


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les alias connus, puis convertit le reste en snake_case."""
    renamed = {}
    for col in df.columns:
        if col.startswith("_"):
            # Colonnes de tracabilite ajoutees par l'ingestion : intouchables.
            renamed[col] = col
        elif col in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[col]
        elif "ptdf" in col.lower():
            # Les colonnes PTDF gardent leur casse d'origine cote jao-py.
            # On homogeneise en minuscules avec un prefixe explicite.
            zone = re.sub(r"^(hub_|ptdf_?)", "", col, flags=re.IGNORECASE)
            renamed[col] = f"ptdf_{zone.upper()}"
        else:
            renamed[col] = _snake(col)
    return coalesce_duplicate_columns(df.rename(columns=renamed))


def coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Fusionne les colonnes devenues homonymes apres renommage.

    Cas concret rencontre des le premier test d'integration : la couche brute
    melange des journees venues de l'API (colonne ``mtu``) et du miroir (colonne
    ``dateTimeUtc``). Une fois les alias appliques, les deux deviennent ``mtu``
    et le DataFrame porte deux colonnes du meme nom, chacune a moitie vide.
    ``df["mtu"]`` renvoie alors un DataFrame et non une Serie, et tout casse
    plus loin avec un message obscur.

    On fusionne donc par ``combine_first``, dans l'ordre des colonnes : la
    premiere valeur non nulle rencontree gagne. Les colonnes concernees sont
    complementaires par construction (une par source), donc il n'y a pas de
    conflit reel a arbitrer.
    """
    if not df.columns.duplicated().any():
        return df

    out: dict[str, pd.Series] = {}
    for name in df.columns.unique():
        block = df.loc[:, df.columns == name]
        if block.shape[1] == 1:
            out[name] = block.iloc[:, 0]
            continue
        # On passe par le type objet : les colonnes homonymes peuvent avoir des
        # types differents selon la source (par exemple un horodatage localise
        # cote API, une chaine cote miroir). combine_first convertirait
        # silencieusement, ce qui masquerait le probleme au lieu de le resoudre.
        merged = block.iloc[:, 0].astype("object")
        for i in range(1, block.shape[1]):
            merged = merged.where(merged.notna(), block.iloc[:, i].astype("object"))
        out[name] = merged.infer_objects()
    return pd.DataFrame(out, index=df.index)


def _snake(name: str) -> str:
    name = re.sub(r"(?<!^)(?=[A-Z])", "_", name)
    return re.sub(r"__+", "_", name).lower().strip("_")


def report_unmapped_columns(df: pd.DataFrame) -> list[str]:
    """Colonnes qu'on n'a pas su rattacher a un concept connu.

    A executer sur les donnees du pilote : le resultat est la liste exacte des
    entrees a ajouter dans ``COLUMN_ALIASES``. C'est ainsi que se construit le
    dictionnaire de donnees, empiriquement et non de memoire.
    """
    known = set(COLUMN_ALIASES.values()) | set(CORE_COLUMNS)
    return sorted(
        c
        for c in df.columns
        if c not in known and not c.startswith("ptdf_") and not c.startswith("_")
    )


# --------------------------------------------------------------------------
# 2. Temps
# --------------------------------------------------------------------------


def add_time_columns(df: pd.DataFrame, market_tz: str = "Europe/Amsterdam") -> pd.DataFrame:
    """Derive ``mtu_utc`` et ``business_day`` a partir de la colonne temporelle.

    Convention du projet : ``mtu_utc`` est la seule cle de jointure temporelle.
    ``business_day`` sert uniquement au regroupement par journee de marche.
    """
    df = df.copy()

    source_col = None
    for candidate in ("mtu", "mtu_utc", "date_time_utc", "datetime"):
        if candidate in df.columns:
            source_col = candidate
            break
    if source_col is None and isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        source_col = df.columns[0]
    if source_col is None:
        raise KeyError(
            f"Aucune colonne temporelle reconnue. Colonnes presentes : {list(df.columns)}"
        )

    ts = pd.to_datetime(df[source_col], utc=True, errors="coerce")
    if ts.isna().any():
        n = int(ts.isna().sum())
        raise ValueError(f"{n} horodatages non analysables dans '{source_col}'")

    df["mtu_utc"] = ts
    local = ts.dt.tz_convert(market_tz)
    df["business_day"] = local.dt.date.astype("string")
    return df


def expected_mtu_count(business_day: str, market_tz: str = "Europe/Amsterdam") -> int:
    """Nombre d'heures attendu pour une journee (23, 24 ou 25).

    Sert de controle qualite : une journee de mars a 23 h et une journee
    d'octobre a 25 h ne sont pas des anomalies, ce sont des changements d'heure.
    """
    start = pd.Timestamp(f"{business_day} 00:00", tz=market_tz)
    nxt = (pd.Timestamp(business_day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end = pd.Timestamp(f"{nxt} 00:00", tz=market_tz)
    return int((end - start) / pd.Timedelta(hours=1))


# --------------------------------------------------------------------------
# 3. Identite des CNEC
# --------------------------------------------------------------------------


def _normalize_label(value: object) -> str:
    """Normalisation defensive d'un libelle textuel.

    Accents retires, casse unifiee, ponctuation et espaces multiples reduits.
    Volontairement conservateur : on ne cherche pas a deviner des equivalences
    semantiques, seulement a absorber les variations de mise en forme.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]+", "_", text)
    return re.sub(r"__+", "_", text).strip("_")


def build_cnec_key(
    df: pd.DataFrame,
    fields: tuple[str, ...] = ("cnec_name", "contingency_name", "direction"),
) -> pd.DataFrame:
    """Cle canonique par CNEC, fondee sur les libelles.

    Hypothese assumee : le triplet (element surveille, alea, direction) identifie
    un CNEC. Elle est raisonnable mais **doit etre validee** — voir
    ``validate_cnec_key``. La colonne ``cnec_key_parts`` conserve la forme
    lisible pour pouvoir auditer les regroupements.
    """
    available = [f for f in fields if f in df.columns]
    if not available:
        raise KeyError(f"Aucun des champs {fields} n'est present. Colonnes : {list(df.columns)}")

    parts = df[available].map(_normalize_label)
    joined = parts.agg("|".join, axis=1)

    df = df.copy()
    df["cnec_key_parts"] = joined
    df["cnec_key"] = joined.map(
        lambda s: hashlib.blake2s(s.encode("utf-8"), digest_size=8).hexdigest()
    )
    return df


def build_element_key(df: pd.DataFrame, field: str = "cnec_name") -> pd.DataFrame:
    """Cle au niveau de l'OUVRAGE, sans l'alea ni la direction.

    Distinction structurante, a trancher explicitement dans le rapport :

      - un **CNEC** est un couple (ouvrage, alea) oriente : c'est l'unite de
        contrainte du domaine, et c'est ce que compte ``cnec_key`` ;
      - un **ouvrage** est la ligne ou le transformateur physique, qui apparait
        sous plusieurs CNEC — un par alea considere.

    Compter les CNEC repond a « combien de contraintes bornent le marche » ;
    compter les ouvrages repond a « combien d'elements physiques faudrait-il
    renforcer ». Les deux reponses different d'un facteur egal au nombre moyen
    d'aleas par ouvrage, et la seconde est celle qui interesse un planificateur.
    """
    if field not in df.columns:
        raise KeyError(f"Colonne '{field}' absente")
    out = df.copy()
    normalized = out[field].map(_normalize_label)
    out["element_label"] = normalized
    out["element_key"] = normalized.map(
        lambda s: hashlib.blake2s(s.encode("utf-8"), digest_size=8).hexdigest()
    )
    return out


def build_ptdf_signature(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Identifiant *physique* alternatif : la signature PTDF.

    Deux lignes partageant le meme vecteur de sensibilites, arrondi, decrivent
    tres probablement le meme element de reseau — independamment de la maniere
    dont il est libelle. A comparer a ``cnec_key`` : les divergences entre les
    deux sont exactement le probleme d'identite documente dans le rapport.
    """
    ptdf_cols = sorted(c for c in df.columns if c.startswith("ptdf_"))
    if not ptdf_cols:
        raise KeyError("Aucune colonne PTDF trouvee")

    rounded = df[ptdf_cols].astype("float64").round(decimals).fillna(0.0)
    as_text = rounded.astype(str).agg("|".join, axis=1)

    df = df.copy()
    df["ptdf_signature"] = as_text.map(
        lambda s: hashlib.blake2s(s.encode("utf-8"), digest_size=8).hexdigest()
    )
    return df


def validate_cnec_key(df: pd.DataFrame) -> dict[str, object]:
    """Controles de coherence de la cle canonique.

    Le test decisif : une cle ne doit pas apparaitre deux fois dans le meme MTU.
    Si c'est le cas, la cle est trop grossiere — il manque un champ discriminant.
    """
    out: dict[str, object] = {}
    out["n_rows"] = int(len(df))
    out["n_unique_keys"] = int(df["cnec_key"].nunique())

    dupes = df.duplicated(subset=["mtu_utc", "cnec_key"], keep=False)
    out["n_duplicate_rows_within_mtu"] = int(dupes.sum())
    out["duplicate_rate"] = float(dupes.mean()) if len(df) else 0.0
    if dupes.any():
        sample = (
            df.loc[dupes, ["mtu_utc", "cnec_key_parts"]].head(10).astype(str).to_dict("records")
        )
        out["duplicate_examples"] = sample

    if "ptdf_signature" in df.columns:
        by_key = df.groupby("cnec_key")["ptdf_signature"].nunique()
        out["keys_with_multiple_ptdf_signatures"] = int((by_key > 1).sum())
        by_sig = df.groupby("ptdf_signature")["cnec_key"].nunique()
        out["ptdf_signatures_with_multiple_keys"] = int((by_sig > 1).sum())

    return out


# --------------------------------------------------------------------------
# Pipeline complet
# --------------------------------------------------------------------------


def normalize_domain(df: pd.DataFrame, market_tz: str = "Europe/Amsterdam") -> pd.DataFrame:
    """Enchaine les trois etapes sur un extrait de domaine."""
    df = canonicalize_columns(df)
    df = add_time_columns(df, market_tz=market_tz)
    df = build_cnec_key(df)
    df = build_element_key(df)
    try:
        df = build_ptdf_signature(df)
    except KeyError:
        pass  # Certains endpoints n'ont pas de PTDF ; ce n'est pas une erreur.
    return df

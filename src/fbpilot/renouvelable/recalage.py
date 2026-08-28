"""Recalage du modele sur la production reelle ENTSO-E.

C'est l'etape qui rend la carte defendable. Le modele de ``facteur`` porte des
biais systematiques et connus — une seule courbe de puissance eolienne, une
seule inclinaison photovoltaique, aucune indisponibilite — et le parc de
``parc`` est incomplet de facon inegale selon les pays. Aucun de ces defauts
ne se corrige par un meilleur modele ; tous se corrigent en confrontant le
total a une mesure.

**ENTSO-E publie la production eolienne et solaire realisee, horaire, par zone
de marche.** On calcule donc, pour chaque zone et chaque filiere, le rapport
entre la production observee et la production modelisee, et on l'applique.

Ce que le recalage corrige, et ce qu'il ne corrige pas — la distinction est
essentielle et doit figurer sur toute figure :

- Il corrige **l'amplitude par zone**. Un parc sous-declare, un modele trop
  optimiste, une puissance nominale periee : tout cela disparait dans le
  rapport.
- Il ne corrige **pas la repartition a l'interieur d'une zone**. Si le
  registre allemand est exhaustif et le registre polonais lacunaire, la carte
  restera plus dense en Allemagne. Le facteur d'echelle par zone ne redistribue
  rien.

Un facteur tres eloigne de 1 est un signal a lire, pas un chiffre a appliquer
en silence — et il ne designe pas toujours le meme coupable. Mesure au
1er juin 2025 a midi :

- **Belgique solaire, facteur 67.** 63 MW modelises pour 4 223 observes : le
  parc solaire belge est quasi absent d'OpenStreetMap.
- **Pays-Bas solaire, facteur 0,01.** 2 880 MW modelises pour 29 observes.
  Ici c'est l'inverse : le photovoltaique neerlandais est massivement derriere
  compteur, donc invisible aux mesures ENTSO-E. C'est l'OBSERVATION qui est
  inutilisable, pas le modele.

Conclure mecaniquement « parc lacunaire » serait donc faux une fois sur deux.
Le plafonnement a ``FACTEUR_SUSPECT`` existe pour cela : il borne les degats
dans les deux sens, et ``facteur_applique`` garde la trace de ce qui a
reellement ete fait.
"""

from __future__ import annotations

import logging

import pandas as pd
import polars as pl

log = logging.getLogger(__name__)

__all__ = ["COLONNES_ENTSOE", "charger_observe", "facteurs", "appliquer"]

# Colonnes de la couche brute ENTSO-E, apres aplatissement par
# ``_flatten_columns``. L'eolien terrestre et marin sont ADDITIONNES : le parc
# ne les distingue pas de facon fiable, et les separer creerait deux facteurs
# dont l'un porterait sur un parc offshore tres partiel.
COLONNES_ENTSOE = {
    "eolien": ["wind_onshore_actual_aggregated", "wind_offshore_actual_aggregated"],
    "solaire": ["solar_actual_aggregated"],
}

# Au-dela, on refuse d'appliquer et on le dit. Un tel ecart ne se corrige pas,
# il se diagnostique.
FACTEUR_SUSPECT = 3.0


def charger_observe(cfg, jour, zones: dict[str, str]) -> pl.DataFrame:
    """Production eolienne et solaire realisee, par zone et par instant.

    ``zones`` associe un code pays a une zone de marche ENTSO-E. Rend
    ``pays``, ``mtu_utc``, ``filiere``, ``mw``.

    Deux pieges traites ici. Les zones ne partagent pas la meme granularite :
    certaines publient au pas horaire, d'autres au quart d'heure — on ramene
    tout a l'heure par moyenne, faute de quoi la jointure avec une meteo
    horaire perdrait les trois quarts des points. Et ``mtu_local`` est en heure
    de marche : on convertit en UTC, seule cle de jointure du projet.
    """
    from fbpilot.ingest.run import raw_path

    lignes = []
    for code, zone in zones.items():
        chemin = raw_path(cfg, f"entsoe_generation__{zone.lower()}",
                          pd.Timestamp(jour, tz=cfg.market_tz))
        if not chemin.exists():
            log.warning("%s : production realisee absente (%s)", code, chemin.name)
            continue
        df = pl.read_parquet(chemin)
        for filiere, colonnes in COLONNES_ENTSOE.items():
            presentes = [c for c in colonnes if c in df.columns]
            if not presentes:
                continue
            somme = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in presentes])
            lignes.append(
                df.select(
                    pl.col("mtu_local").dt.convert_time_zone("UTC")
                    .dt.truncate("1h").alias("mtu_utc"),
                    somme.alias("mw"),
                )
                .group_by("mtu_utc")
                .agg(pl.col("mw").mean())
                .with_columns(
                    pl.lit(code).alias("pays"), pl.lit(filiere).alias("filiere")
                )
            )
    if not lignes:
        return pl.DataFrame(
            schema={"pays": pl.String, "mtu_utc": pl.Datetime(time_zone="UTC"),
                    "filiere": pl.String, "mw": pl.Float64}
        )
    return pl.concat(lignes, how="diagonal_relaxed").select(
        "pays", "mtu_utc", "filiere", "mw"
    )


def facteurs(
    modelise: pl.DataFrame, observe: pl.DataFrame, instant
) -> pl.DataFrame:
    """Facteur d'echelle par zone et par filiere, a un instant.

    ``modelise`` porte ``pays``, ``filiere``, ``mw_produit``.
    ``observe`` porte ``zone``, ``filiere``, ``mw`` — la production ENTSO-E.

    Rend ``pays``, ``filiere``, ``mw_modelise``, ``mw_observe``, ``facteur``,
    ``suspect``. Les zones sans observation gardent un facteur de 1 : ne rien
    savoir n'autorise pas a corriger.
    """
    mod = (
        modelise.group_by("pays", "filiere")
        .agg(pl.col("mw_produit").sum().alias("mw_modelise"))
    )
    obs = (
        observe.filter(pl.col("mtu_utc") == instant)
        .select("pays", "filiere", pl.col("mw").alias("mw_observe"))
    )
    f = (
        mod.join(obs, on=["pays", "filiere"], how="left")
        .with_columns(
            pl.when(
                pl.col("mw_observe").is_not_null() & (pl.col("mw_modelise") > 1e-6)
            )
            .then(pl.col("mw_observe") / pl.col("mw_modelise"))
            .otherwise(1.0)
            .alias("facteur")
        )
        .with_columns(
            (
                (pl.col("facteur") > FACTEUR_SUSPECT)
                | (pl.col("facteur") < 1.0 / FACTEUR_SUSPECT)
            ).alias("suspect")
        )
        .with_columns(pl.lit(instant).alias("mtu_utc"))
    )
    # On signale l'ecart sans en designer la cause : elle va dans les DEUX
    # sens. Un facteur de 67 (Belgique solaire) dit que le parc OSM est vide ;
    # un facteur de 0,01 (Pays-Bas solaire) dit l'inverse — le photovoltaique
    # neerlandais est massivement derriere compteur, donc absent des mesures
    # ENTSO-E, et c'est l'OBSERVATION qui est inutilisable, pas le modele.
    # Conclure mecaniquement « parc lacunaire » serait faux une fois sur deux.
    for r in f.filter("suspect").iter_rows(named=True):
        log.warning(
            "ecart %s %s : facteur %.2f (%.0f MW observes, %.0f modelises) "
            "— a diagnostiquer avant d'appliquer",
            r["pays"], r["filiere"], r["facteur"], r["mw_observe"] or 0,
            r["mw_modelise"],
        )
    return f.sort("facteur", descending=True)


def appliquer(
    mailles: pl.DataFrame, f: pl.DataFrame, plafonner: bool = True
) -> pl.DataFrame:
    """Applique les facteurs d'echelle aux mailles.

    ``plafonner`` borne le facteur applique a ``FACTEUR_SUSPECT`` : au-dela,
    on considere que le defaut vient du parc et non du modele, et gonfler la
    carte d'un facteur 10 donnerait a quelques mailles isolees un poids qu'elles
    n'ont pas. La colonne ``facteur_applique`` garde la trace de ce qui a
    reellement ete fait.
    """
    borne = (
        pl.col("facteur").clip(1.0 / FACTEUR_SUSPECT, FACTEUR_SUSPECT)
        if plafonner
        else pl.col("facteur")
    )
    return (
        mailles.join(
            f.select("pays", "filiere", "facteur").with_columns(
                borne.alias("facteur_applique")
            ),
            on=["pays", "filiere"],
            how="left",
        )
        .with_columns(pl.col("facteur_applique").fill_null(1.0))
        .with_columns(
            (pl.col("mw_produit") * pl.col("facteur_applique")).alias("mw_recale")
        )
    )

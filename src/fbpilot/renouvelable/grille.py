"""Agregation spatiale : du parc a la maille de la carte.

Sommer des puissances ponctuelles donne une carte de points, pas une carte de
chaleur lisible. Il faut agreger sur une maille, et le choix de cette maille
n'est pas neutre : trop fine, on lit la position des parcs plutot que la
geographie de la production ; trop grossiere, on efface les contrastes.

**~10 km** est le compromis retenu. C'est aussi, et ce n'est pas un hasard,
l'ordre de grandeur de la maille meteo (ERA5, ~28 km) divisee par trois :
descendre plus bas afficherait une finesse que la meteo ne porte pas.

La grille est definie en **degres**, pas en kilometres. Une maille de 0,1
degre en longitude mesure 11 km a 45 degres de latitude mais seulement 7 km a
52 : les mailles du nord sont donc plus etroites. On corrige en elargissant le
pas en longitude par 1/cos(latitude), ce qui rend des mailles de surface a peu
pres constante — sans passer par une projection, qui exigerait pyproj pour un
gain nul a cette echelle.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["PAS_KM", "SIGMA_KM", "agreger", "champ_lisse", "producible"]

PAS_KM = 10.0

# Un degre de latitude vaut 111,32 km, partout.
_KM_PAR_DEGRE = 111.32

# Portee du lissage, en kilometres. 15 km est un compromis : assez pour que les
# mailles voisines se rejoignent visuellement, assez peu pour ne pas etaler la
# production sur des regions qui n'en ont pas.
SIGMA_KM = 15.0


def _pas_lon(lat: np.ndarray, pas_km: float) -> np.ndarray:
    """Pas en longitude donnant des mailles de largeur ~constante en km."""
    return pas_km / (_KM_PAR_DEGRE * np.cos(np.radians(lat)))


def producible(actifs: pl.DataFrame, meteo: pl.DataFrame,
               instant) -> pl.DataFrame:
    """Production modelisee de chaque actif, a un instant donne.

    Joint le parc a la meteo par la cellule, applique le facteur de charge de
    la filiere, et rend ``mw_produit``. Les actifs dont la cellule meteo est
    absente sont ECARTES et leur nombre est porte en attribut, plutot que
    comptes a zero : une meteo manquante n'est pas un vent nul.
    """
    if "cellule_lat" not in actifs.columns:
        raise KeyError("actifs sans cellule : appeler meteo.rattacher() d'abord")
    if "fc_eolien" not in meteo.columns:
        raise KeyError("meteo sans facteur de charge : appeler facteur.appliquer()")

    m = meteo.filter(pl.col("mtu_utc") == instant).select(
        "cellule_lat", "cellule_lon", "fc_eolien", "fc_solaire"
    )
    if m.height == 0:
        raise ValueError(f"aucune meteo a {instant}")

    joint = actifs.join(m, on=["cellule_lat", "cellule_lon"], how="left")
    orphelins = joint.filter(pl.col("fc_eolien").is_null())
    out = joint.filter(pl.col("fc_eolien").is_not_null()).with_columns(
        (
            pl.col("puissance_mw")
            * pl.when(pl.col("filiere") == "eolien")
            .then(pl.col("fc_eolien"))
            .otherwise(pl.col("fc_solaire"))
        ).alias("mw_produit")
    )
    out = out.with_columns(
        pl.when(pl.col("filiere") == "eolien")
        .then(pl.col("fc_eolien"))
        .otherwise(pl.col("fc_solaire"))
        .alias("facteur_charge")
    )
    if orphelins.height:
        out = out.with_columns(pl.lit(orphelins.height).alias("_orphelins"))
    return out


def agreger(produit: pl.DataFrame, pas_km: float = PAS_KM) -> pl.DataFrame:
    """Agrege la production sur une grille reguliere.

    Rend une ligne par maille et par filiere, avec la puissance installee, la
    production modelisee et le facteur de charge moyen **pondere par la
    puissance** — la moyenne simple donnerait autant de poids a une toiture
    qu'a un parc de 400 MW.
    """
    lat = produit["lat"].to_numpy()
    pas_lat = pas_km / _KM_PAR_DEGRE
    plon = _pas_lon(lat, pas_km)

    df = produit.with_columns(
        pl.Series("maille_lat", np.round(np.round(lat / pas_lat) * pas_lat, 4)),
        pl.Series("_pas_lon", plon),
    ).with_columns(
        ((pl.col("lon") / pl.col("_pas_lon")).round() * pl.col("_pas_lon"))
        .round(4)
        .alias("maille_lon")
    )

    return (
        df.group_by("maille_lat", "maille_lon", "filiere")
        .agg(
            pl.len().alias("actifs"),
            pl.col("puissance_mw").sum().alias("mw_installe"),
            pl.col("mw_produit").sum().alias("mw_produit"),
            (
                (pl.col("facteur_charge") * pl.col("puissance_mw")).sum()
                / pl.col("puissance_mw").sum()
            ).alias("facteur_charge"),
            pl.col("pays").mode().first().alias("pays"),
        )
        .sort("mw_produit", descending=True)
    )


def champ_lisse(
    mailles: pl.DataFrame,
    colonne: str,
    emprise: tuple[float, float, float, float],
    pas_deg: float = 0.05,
    sigma_km: float = SIGMA_KM,
    lat: str = "maille_lat",
    lon: str = "maille_lon",
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Champ continu de DENSITE de production, lisse par une gaussienne.

    Rend un tableau 2D en **MW pour 1 000 km2** et son emprise, prets pour
    ``imshow``. La densite, et non la somme par cellule, parce qu'elle ne
    depend pas du pas de discretisation : changer ``pas_deg`` change la
    resolution de l'image, jamais les valeurs lues sur l'echelle.

    Ce que le lissage apporte, et ce qu'il coute — il faut le dire sur la
    figure :

    - Il **apporte** la lisibilite. Des mailles de 10 km affichees telles
      quelles donnent une mosaique de carres isoles : l'oeil y lit la position
      des parcs plutot que la geographie de la production.
    - Il **coute** de l'etendue apparente. Un parc ponctuel devient une tache
      de quelques dizaines de kilometres. La production totale est conservee,
      sa localisation est deliberement floutee. Une maille coloree ne signifie
      donc plus « il y a un parc ici », mais « il y a du parc dans les
      environs ».

    ``mode="constant"`` au bord : sans lui, la gaussienne refleterait la
    production hors de l'emprise et inventerait du producible en mer.
    """
    from scipy.ndimage import gaussian_filter

    s, w, n, e = emprise
    bords_lat = np.arange(s, n + pas_deg, pas_deg)
    bords_lon = np.arange(w, e + pas_deg, pas_deg)

    champ, _, _ = np.histogram2d(
        mailles[lat].to_numpy(),
        mailles[lon].to_numpy(),
        bins=[bords_lat, bords_lon],
        weights=mailles[colonne].to_numpy(),
    )

    # L'ecart-type differe selon l'axe : un degre de longitude vaut moins de
    # kilometres a mesure qu'on monte en latitude. On le calcule a la latitude
    # moyenne, l'erreur residuelle etant negligeable sur une emprise de cette
    # taille.
    lat_moy = (s + n) / 2
    sigma_lat = sigma_km / (_KM_PAR_DEGRE * pas_deg)
    sigma_lon = sigma_km / (_KM_PAR_DEGRE * np.cos(np.radians(lat_moy)) * pas_deg)
    lisse = gaussian_filter(champ, sigma=(sigma_lat, sigma_lon), mode="constant")

    # Passage en densite : surface d'une cellule fine, a la latitude moyenne.
    aire_km2 = (pas_deg * _KM_PAR_DEGRE) * (
        pas_deg * _KM_PAR_DEGRE * np.cos(np.radians(lat_moy))
    )
    densite = lisse / aire_km2 * 1000.0
    return densite, (w, e, s, n)

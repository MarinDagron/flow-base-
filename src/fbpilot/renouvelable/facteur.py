"""Facteur de charge : de la meteo a la production.

**Le facteur de charge par actif n'est publie par personne.** C'est une donnee
commerciale. Toute carte de production renouvelable est donc un *modele*, et
ce module en est le coeur ; la carte doit le dire, sous peine de faire passer
une simulation pour une mesure.

Deux modeles, volontairement simples et documentes plutot qu'une dependance a
``atlite`` — qui est l'outil de reference, mais tire xarray, rasterio et pyproj
pour un calcul qui tient ici en deux fonctions.

**Eolien.** Courbe de puissance generique en loi cubique entre la vitesse de
demarrage et la vitesse nominale, puis **lissee par une gaussienne**. Ce
lissage n'est pas cosmetique : une courbe de turbine unique appliquee a un parc
entier produit des transitions bien trop nettes, parce qu'elle ignore que les
machines d'un parc ne voient pas toutes le meme vent, et qu'une maille meteo de
25 km recouvre plusieurs regimes. C'est l'approche de Staffell & Pfenninger
(2016), reprise par ``atlite`` et Renewables.ninja.

**Solaire.** Modele de type PVWatts sur le rayonnement incident au plan des
modules, corrige de la temperature de cellule. Le rendement d'un module chute
d'environ 0,4 % par degre au-dessus de 25 °C : par ciel clair en ete, la
cellule depasse largement 50 °C, et negliger cette correction surestime la
production de 10 a 15 % au moment ou elle est maximale.

Limites a garder en tete :

- Une seule courbe eolienne pour tout le parc. Les machines recentes ont un
  rapport surface/puissance plus eleve, donc un facteur de charge superieur a
  vent egal ; l'offshore davantage encore.
- Une seule inclinaison photovoltaique (voir ``meteo.INCLINAISON``), et aucun
  suivi de trajectoire.
- Aucune indisponibilite, aucun ecretement, aucune perte de reseau.

Ces biais sont systematiques, donc largement absorbes par le recalage sur la
production reelle ENTSO-E (voir ``recalage``). C'est precisement ce qui rend la
carte credible : le modele donne la *repartition*, la mesure donne le *total*.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = [
    "courbe_eolienne",
    "facteur_eolien",
    "facteur_solaire",
    "appliquer",
    "V_DEMARRAGE",
    "V_NOMINALE",
    "V_ARRET",
]

# Turbine terrestre moderne, valeurs usuelles.
V_DEMARRAGE = 3.0   # m/s
V_NOMINALE = 12.0   # m/s
V_ARRET = 25.0      # m/s

# Ecart-type du lissage, en fraction de la vitesse du vent. 0,2 est la valeur
# retenue par Staffell & Pfenninger pour representer a la fois la dispersion
# au sein d'un parc et l'etalement d'une maille de reanalyse.
SIGMA_LISSAGE = 0.20

# Photovoltaique en silicium cristallin.
GAMMA_TEMPERATURE = -0.004  # par degre au-dessus de 25 C
NOCT = 45.0                 # temperature nominale de fonctionnement, en C
RENDEMENT_SYSTEME = 0.86    # onduleur, cablage, salissure, desadaptation

_GRILLE_V = np.arange(0.0, 40.0, 0.1)


def _courbe_brute(v: np.ndarray) -> np.ndarray:
    """Courbe de puissance ideale, sans lissage."""
    p = np.zeros_like(v, dtype=float)
    montee = (v >= V_DEMARRAGE) & (v < V_NOMINALE)
    p[montee] = (v[montee] ** 3 - V_DEMARRAGE**3) / (
        V_NOMINALE**3 - V_DEMARRAGE**3
    )
    p[(v >= V_NOMINALE) & (v <= V_ARRET)] = 1.0
    return p


def courbe_eolienne(sigma: float = SIGMA_LISSAGE) -> tuple[np.ndarray, np.ndarray]:
    """Courbe de puissance lissee, tabulee sur ``_GRILLE_V``.

    Pour chaque vitesse moyenne v, on integre la courbe brute sur une
    gaussienne centree en v et d'ecart-type ``sigma * v``. Le resultat est une
    courbe en S plus douce, sans le palier abrupt a la vitesse nominale ni la
    coupure verticale a l'arret — ni l'un ni l'autre n'existant a l'echelle
    d'un parc.
    """
    brute = _courbe_brute(_GRILLE_V)
    lissee = np.empty_like(brute)
    for i, v in enumerate(_GRILLE_V):
        if v <= 0 or sigma <= 0:
            lissee[i] = brute[i]
            continue
        poids = np.exp(-0.5 * ((_GRILLE_V - v) / (sigma * v)) ** 2)
        somme = poids.sum()
        lissee[i] = float((poids * brute).sum() / somme) if somme > 0 else brute[i]
    return _GRILLE_V, lissee


_V_TAB, _P_TAB = courbe_eolienne()


def facteur_eolien(vitesse_ms) -> np.ndarray:
    """Facteur de charge eolien, dans [0, 1], pour une vitesse a 100 m."""
    v = np.asarray(vitesse_ms, dtype=float)
    f = np.interp(v, _V_TAB, _P_TAB, left=0.0, right=0.0)
    return np.clip(np.nan_to_num(f, nan=0.0), 0.0, 1.0)


def facteur_solaire(gti_wm2, temperature_c) -> np.ndarray:
    """Facteur de charge photovoltaique, dans [0, 1].

    ``gti_wm2`` est le rayonnement au plan des modules (et non l'horizontal :
    a inclinaison 30 degres, l'ecart depasse 20 % en hiver).
    """
    g = np.nan_to_num(np.asarray(gti_wm2, dtype=float), nan=0.0)
    t_air = np.nan_to_num(np.asarray(temperature_c, dtype=float), nan=15.0)
    t_cellule = t_air + (NOCT - 20.0) / 800.0 * g
    f = (g / 1000.0) * (1.0 + GAMMA_TEMPERATURE * (t_cellule - 25.0))
    return np.clip(f * RENDEMENT_SYSTEME, 0.0, 1.0)


def appliquer(meteo: pl.DataFrame) -> pl.DataFrame:
    """Ajoute ``fc_eolien`` et ``fc_solaire`` a un tableau meteo.

    Le facteur est calcule pour les DEUX filieres a chaque ligne : une cellule
    meteo peut porter de l'eolien et du solaire, et separer les tableaux
    obligerait a interroger deux fois la meme cellule.
    """
    manquantes = {"wind_speed_100m", "global_tilted_irradiance", "temperature_2m"} - set(
        meteo.columns
    )
    if manquantes:
        raise KeyError(f"colonnes meteo absentes : {sorted(manquantes)}")
    return meteo.with_columns(
        pl.Series("fc_eolien", facteur_eolien(meteo["wind_speed_100m"].to_numpy())),
        pl.Series(
            "fc_solaire",
            facteur_solaire(
                meteo["global_tilted_irradiance"].to_numpy(),
                meteo["temperature_2m"].to_numpy(),
            ),
        ),
    )

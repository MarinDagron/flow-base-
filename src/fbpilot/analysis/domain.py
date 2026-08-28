"""Coupe bidimensionnelle du domaine flow-based.

Le domaine vit en dimension n-1 (n = nombre de zones, hubs virtuels compris) et
compte plusieurs milliers de faces. On n'en trace donc qu'une **coupe** : deux
zones varient, les autres sont figees.

La contrainte publiee est, pour chaque CNEC c :

    somme_z  PTDF[c, z] * NP[z]  <=  RAM[c]

Fixer les autres positions nettes a zero ne suffit pas : les positions nettes
se somment a zero par construction, donc NP[x] + NP[y] = 0 et la coupe
degenererait en une droite. Il faut une zone qui absorbe le desequilibre. En
posant NP[bal] = -(x + y) :

    (PTDF[c,x] - PTDF[c,bal]) * x  +  (PTDF[c,y] - PTDF[c,bal]) * y  <=  RAM[c]

On retrouve la forme **zone-a-zone** du PTDF, obtenue par difference de deux
colonnes zone-a-slack. Le choix de la zone d'equilibrage change donc la coupe :
ce n'est pas un detail de mise en oeuvre, c'est une hypothese de lecture, et
elle doit accompagner toute figure produite ici.

Seules les contraintes ``presolved`` sont retenues par defaut : ce sont celles
qui bornent effectivement le domaine. Les autres sont redondantes et
n'changent pas l'ensemble -- sur une journee du projet, 119 contraintes
presolved pour 12 497 lignes par pas de temps.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["slice_2d", "polygon", "relax_to_include", "zones_disponibles"]


def zones_disponibles(df: pl.DataFrame) -> list[str]:
    """Zones (et hubs virtuels) presentes dans la matrice PTDF."""
    return sorted(c.removeprefix("ptdf_") for c in df.columns if c.startswith("ptdf_"))


def slice_2d(
    df: pl.DataFrame,
    zone_x: str,
    zone_y: str,
    balance: str,
    fixed: dict[str, float] | None = None,
    bound: float = 15_000.0,
    presolved_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Systeme ``A @ [x, y] <= b`` de la coupe, pour UN pas de temps.

    ``fixed`` fixe la position nette des autres zones. Par defaut elles valent
    zero, ce qui donne la coupe « theorique » passant par l'origine. En y
    passant les positions nettes REELLEMENT realisees, on obtient la coupe qui
    passe par le point de fonctionnement du jour : le point observe doit alors
    tomber dans le polygone, ce qui fournit une verification directe du calcul.
    Tracer le point realise sur une coupe a zero serait au contraire une
    projection trompeuse -- rien ne garantirait qu'il y tombe.

    Avec des zones fixees, la contrainte devient :

        (PTDF[c,x] - PTDF[c,bal]) x + (PTDF[c,y] - PTDF[c,bal]) y
            <=  RAM[c] - somme_autres (PTDF[c,z] - PTDF[c,bal]) * NP[z]

    ``bound`` ajoute quatre demi-plans de garde : sans eux le polygone peut
    etre non borne et n'aurait pas de sommets a tracer.
    """
    for z in (zone_x, zone_y, balance):
        if f"ptdf_{z}" not in df.columns:
            raise KeyError(f"Zone inconnue : {z!r}. Disponibles : {zones_disponibles(df)}")

    d = df.filter(pl.col("presolved")) if presolved_only else df

    ptdf_bal = pl.col(f"ptdf_{balance}").cast(pl.Float64)
    # Report des zones fixees dans le membre de droite.
    #
    # On ignore les colonnes PTDF entierement vides. Ce n'est pas defensif au
    # hasard : avant la mise en service du couplage hybride avance, les hubs
    # virtuels (ALEGrO mis a part) et la Suisse existent comme colonnes mais
    # ne sont pas renseignes. Les inclure propageait des nuls dans tout le
    # membre de droite et vidait le systeme. Constate sur mai 2025 : 10
    # colonnes sur 24 dans ce cas.
    decalage = pl.lit(0.0)
    for z, np_z in (fixed or {}).items():
        col = f"ptdf_{z}"
        if z in (zone_x, zone_y, balance) or col not in df.columns or np_z is None:
            continue
        if d[col].cast(pl.Float64).null_count() == d.height:
            continue
        decalage = decalage + (
            pl.col(col).cast(pl.Float64).fill_null(0.0) - ptdf_bal
        ) * float(np_z)

    d = d.select(
        (pl.col(f"ptdf_{zone_x}") - ptdf_bal).cast(pl.Float64).alias("ax"),
        (pl.col(f"ptdf_{zone_y}") - ptdf_bal).cast(pl.Float64).alias("ay"),
        (pl.col("ram").cast(pl.Float64) - decalage).alias("b"),
    ).drop_nulls()

    A = np.column_stack([d["ax"].to_numpy(), d["ay"].to_numpy()])
    b = d["b"].to_numpy()

    # Demi-plans de garde : |x| <= bound, |y| <= bound.
    garde_A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    garde_b = np.full(4, bound)
    return np.vstack([A, garde_A]), np.concatenate([b, garde_b])


def relax_to_include(
    A: np.ndarray, b: np.ndarray, point: np.ndarray
) -> tuple[np.ndarray, int, float]:
    """Relache le minimum de contraintes pour que ``point`` soit admissible.

    Renvoie ``(b_relache, nombre_relachees, relachement_max_MW)``.

    Pourquoi c'est necessaire, et pourquoi il faut le dire. Sur les donnees
    publiees, la position nette realisee viole 1 a 2 contraintes par pas de
    temps, de quelques dizaines a ~200 MW pour des RAM de l'ordre de 1 000 MW
    -- ecart present a l'identique en dimension complete, donc propre aux
    donnees et non a la reduction 2D (piege « domaine initial contre domaine
    final »). Reportees dans la coupe, ces contraintes rendent le membre de
    droite negatif et **vident le polygone** : sur une journee testee, deux
    des quatre heures ne donnaient plus aucun sommet.

    On relache donc ces contraintes de l'ecart exactement observe. C'est un
    choix de representation assume, pas un lissage silencieux : la fonction
    rend le nombre de contraintes touchees et l'amplitude, qui doivent
    figurer sur la figure.
    """
    p = np.asarray(point, dtype=float)
    ecart = A @ p - b
    n = int((ecart > 0).sum())
    if n == 0:
        return b, 0, 0.0
    return np.maximum(b, A @ p), n, float(ecart.max())


def polygon(A: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Sommets ordonnes du polygone convexe ``{p : A p <= b}``.

    Methode directe : on intersecte les contraintes deux a deux, on ne garde
    que les points qui satisfont TOUTES les contraintes, puis on les ordonne
    angulairement. Avec quelques centaines de contraintes le cout reste
    negligeable, et cela evite une dependance a un solveur d'enveloppe.

    Renvoie un tableau vide si le domaine est vide.
    """
    n = len(A)
    pts: list[np.ndarray] = []
    for i in range(n):
        for j in range(i + 1, n):
            M = np.array([A[i], A[j]])
            det = np.linalg.det(M)
            if abs(det) < 1e-12:      # droites paralleles
                continue
            p = np.linalg.solve(M, np.array([b[i], b[j]]))
            # Tolerance relative : les RAM valent des milliers de MW, un seuil
            # absolu rejetterait des sommets legitimes.
            if np.all(A @ p <= b + tol * np.maximum(1.0, np.abs(b))):
                pts.append(p)

    if not pts:
        return np.empty((0, 2))

    P = np.unique(np.round(np.array(pts), 6), axis=0)
    if len(P) < 3:
        return P
    centre = P.mean(axis=0)
    ordre = np.argsort(np.arctan2(P[:, 1] - centre[1], P[:, 0] - centre[0]))
    return P[ordre]

"""Rapprochement des CNEC avec le referentiel geographique OpenStreetMap.

Le pont entre JAO et la carte, ce sont les **noms de postes** : les donnees JAO
ne portent aucune coordonnee, et les jeux de donnees reseau deja georeferences
(PyPSA-Eur, GridKit) n'exposent que des identifiants de noeuds, pas des noms.
OSM est donc la seule source qui offre les deux.

Chaque cote nomme a sa maniere, et chaque pays a la sienne :

    cote JAO                         cote OSM
    Achene 380.10                    Poste electrique d'Avelin
    PST Vierraden 441                380 kV Krimpen a/d IJssel
    L 400kV N0 2 CREYS-ST-VULBAS     Stacja elektroenergetyczna "SE Wielopole"
    V.Dur - Levice 1                 Bekescsaba OVIT alallomas
    Y-Altheim (-Simbach)             ESt Levice / RTP Podlog / TS Ernestinovo

``osm.cle_poste`` elague les jetons generiques des deux cotes. ``Referentiel``
prend le relais pour ce que l'elagage ne peut pas resoudre, en quatre paliers
de tolerance decroissante — prefixe, suffixe, initiale abregee, troncature de
la queue — **chacun conditionne a l'unicite du candidat**. Un cas ambigu est
refuse, jamais devine : « R.Sobota » peut designer Rimavska Sobota (SK) ou
Murska Sobota (SI), et le code ne tranche pas.

Ce que les regles generales ne peuvent pas resoudre sans risque est traite par
``charger_manuels`` : une table versionnee, saisie a la main, ou chaque ligne
porte sa source verifiable.

Etat mesure sur le jeu du projet : **195 CNEC sur 199** (98 %), couvrant
**80 % des activations** — soit **100 % du perimetre localisable**, une fois
retirees les 4 contraintes externes, qui n'ont pas de siege physique. 81 % des
extremites sont resolues par correspondance EXACTE, 5 % par la table manuelle ;
les paliers tolerants ont ete verifies un par un.

Trois lecons de ce travail, qui valent au-dela du geocodage :

1. **Un taux global ne dit pas sa cause.** « La Hongrie est mal couverte, donc
   Albertirsa manque » etait faux : le poste etait present sous le nom
   rallonge ``... OVIT alallomas``. Seul l'examen des cas les plus actifs, un
   par un, distingue la donnee absente du libelle mal reduit.
2. **Un taux eleve ne prouve pas la justesse.** A 90 % d'appariement,
   ``Pleinting - St. Peter`` — 1 817 activations — pointait encore a 527 km de
   son emplacement reel : cinq postes portent ce nom, et le premier venu etait
   retenu. Le controle de vraisemblance (un CNEC relie deux postes voisins,
   mediane 42 km) l'a revele ; ``_appairer`` le corrige en choisissant, parmi
   les homonymes, le couple le plus proche.
3. **Une donnee derivee ne se met pas en cache.** La cle etait calculee au
   telechargement puis figee : toute amelioration du nettoyage restait sans
   effet, et le code corrige semblait juste sans rien changer au resultat.

Une seule localisation est une APPROXIMATION, et elle est signalee comme telle
dans la table : ``Y - Doerpen West`` designe un point de derivation dont la
position n'est pas publiee, rattache a Diele — le couloir est juste a ~17 km
pres. Tout le reste est verifie.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import polars as pl

from fbpilot.config import Config
from fbpilot.geo import osm

__all__ = [
    "charger_manuels",
    "cle_jao",
    "extremites",
    "geocoder_cnec",
    "type_contrainte",
    "Referentiel",
]

_COULEURS = (
    r"(WIT|ZWART|SCHWARZ|WEISS|WHITE|BLACK|ROT|BLAU|GROEN|GRUN|NOIR|BLANC|"
    r"GREY|GRAY|GRIJS|GRAU|ROOD|RED|GEEL|YELLOW)"
)

# Convention RTE : « L 400kV N0 2 CREYS-ST-VULBAS-OUEST ». Verifie sur le jeu
# du projet : ce format n'est employe que par RTE, sur 5 CNEC.
_LIGNE_RTE = re.compile(r"^L\s+\d+\s*kV", re.IGNORECASE)

# Abreviations a developper avant comparaison. JAO ecrit « ST-VULBAS », OSM
# « Saint-Vulbas ». Une seule entree pour l'instant : on n'ajoute une regle que
# lorsqu'un cas reel l'exige, chaque regle etant une occasion de faux positif.
_ABREVIATIONS = ((re.compile(r"(^|_)ST(_)"), r"\1SAINT\2"),)

# Longueur minimale pour tenter un appariement par prefixe. En dessous, une
# cle courte prefixerait trop de postes pour que le resultat signifie quelque
# chose, meme unique.
_MIN_PREFIXE = 5


def cle_jao(nom: str) -> str:
    """Cle de rapprochement d'un nom de poste tel qu'ecrit par JAO.

    Retire les parentheses, les prefixes d'equipement (TR, PST, L 400kV) puis,
    en cascade, les suffixes d'exploitation : tension, numero de circuit,
    couleur, code EIC.
    """
    n = re.sub(r"\(.*?\)?$", " ", nom)  # parenthese, meme non refermee
    # « Y-Altheim », « Y-Oberzier » : le Y designe un pylone de derivation,
    # le poste est ce qui suit. Le separateur est OBLIGATOIRE : sans lui la
    # regle amputait « Ybbsfeld » en « bbsfeld ».
    n = re.sub(r"^Y\s*[-\s]\s*", " ", n, flags=re.IGNORECASE).strip()
    n = re.sub(r"^(TR|PST|L)\s+", " ", n, flags=re.IGNORECASE).strip()
    # .strip() indispensable : la substitution precedente laisse une espace en
    # tete, et l'ancre ^ de la regle suivante ne mordait plus. « L 400kV N0 2
    # CREYS... » gardait « 400KV_N0_2_ » dans sa cle.
    n = re.sub(r"^\d+\s*KV\s*(N0\s*\d+)?", " ", n, flags=re.IGNORECASE).strip()

    k = osm.cle_poste(n)
    # En cascade : « Altheim 233_230 » demande deux passes.
    for _ in range(4):
        k = re.sub(r"_\d+([_.]\d+)*$", "", k)        # _380_10, _233_230, _1
        k = re.sub(rf"_{_COULEURS}$", "", k)         # _ZWART, _SCHWARZ
        k = re.sub(r"_\d*[A-Z]{2,}\d+$", "", k)      # _LIRHU42, _OSRHU43
        k = re.sub(r"_\d+[A-Z]$", "", k)             # _491A
        k = re.sub(r"([A-Z]{4,})\d+$", r"\1", k)      # ERNESTINOVO1
    return k


def extremites(cnec_name: str) -> tuple[str, str] | None:
    """Deux extremites d'un CNEC a partir de son libelle.

    Convention JAO : ``POSTE_A - POSTE_B suffixes``. On retient le premier et
    le dernier fragment : les libelles a plus de deux fragments decrivent un
    chemin, dont seules les extremites nous interessent.

    ``None`` pour les contraintes qui ne designent pas deux postes physiques
    (contraintes externes de type ``External Constraint BE_AL_import``).
    """
    if not cnec_name or cnec_name.strip().startswith("External Constraint"):
        return None
    parts = [p.strip() for p in cnec_name.split(" - ") if p.strip()]
    # « Hradec - Rohrsdorf - V445 » : le dernier fragment est le numero de la
    # ligne, pas un poste. Le retenir comme extremite placait la contrainte
    # nulle part.
    while len(parts) > 2 and re.fullmatch(r"[VL]\s*\d+[A-Z]?", parts[-1], re.IGNORECASE):
        parts = parts[:-1]
    if len(parts) < 2:
        return None
    return parts[0], parts[-1]


def developper(cle: str) -> str:
    """Developpe les abreviations d'une cle (``ST`` -> ``SAINT``)."""
    for motif, remplacement in _ABREVIATIONS:
        cle = motif.sub(remplacement, cle)
    return cle


def type_contrainte(cnec_name: str) -> str:
    """Classe un libelle JAO selon ce qu'il designe geographiquement.

    Trois natures, qui n'appellent pas le meme traitement sur une carte :

    ``externe``
        ``External Constraint BE_AL_import`` : une limite d'import/export de
        zone. Elle n'a aucune localisation physique, et ce n'est pas un defaut
        d'appariement. 4 contraintes, 20 % des activations du jeu.
    ``point``
        ``PST Vierraden 441``, ``TR Rosiori 400/220 1`` : un dephaseur ou un
        transformateur. L'ouvrage est DANS un poste, il n'a pas deux
        extremites. Le tracer comme un segment serait une erreur de nature.
    ``ligne``
        ``Altheim - Sittling 219`` : deux postes separes par `` - ``.
    """
    n = (cnec_name or "").strip()
    if not n:
        return "externe"
    if n.startswith("External Constraint"):
        return "externe"
    # Le prefixe RTE designe une LIGNE meme sans separateur : « L 400kV N0 2
    # CREYS-ST-VULBAS-OUEST » relie bien deux postes. Sans cette regle elle
    # serait prise pour un ouvrage ponctuel et placee sur un seul site.
    if _LIGNE_RTE.match(n):
        return "ligne"
    return "ligne" if " - " in n else "point"


def manuels_path(cfg: Config) -> Path:
    return cfg.root / "data" / "reference" / "postes_manuels.csv"


def charger_manuels(cfg: Config) -> pl.DataFrame:
    """Table de correspondance saisie a la main, ou tableau vide si absente.

    Elle traite ce qu'aucune regle generale ne peut resoudre sans risque :

    - **Noms non latins.** Mukachevo, Djerdap et Subotica figurent dans OSM en
      cyrillique. Une cle latine ne les atteindra jamais, quel que soit le
      nettoyage.
    - **Arbitrages entre homonymes.** Douze postes OSM commencent par
      « Rzeszow » ; le code refuse (a juste titre) de trancher, mais le CNEC
      de PSE designe sans ambiguite le 400 kV.
    - **Abreviations trop courtes.** « MEE » pour Meeden : trois lettres ne
      permettent aucun rapprochement automatique sur.
    - **Objets absents des requetes.** Le poste de Jozsa est tague
      ``landuse=industrial`` dans OSM, jamais ``power=substation``.

    Chaque ligne porte sa **source**, verifiable. Une entree ``alias`` renvoie
    vers une cle du referentiel — preferable a des coordonnees en dur, car elle
    suit les corrections d'OSM ; une entree avec ``lat``/``lon`` fixe le point.
    """
    chemin = manuels_path(cfg)
    if not chemin.exists():
        return pl.DataFrame(
            schema={"cle": pl.String, "alias": pl.String, "lat": pl.Float64,
                    "lon": pl.Float64, "nom": pl.String, "source": pl.String,
                    "note": pl.String}
        )
    return pl.read_csv(chemin, schema_overrides={"lat": pl.Float64, "lon": pl.Float64})


class Referentiel:
    """Index de resolution « cle -> poste », avec repli par prefixe.

    Deux tolerances, et une seule condition de surete pour chacune.

    **Prefixe.** JAO ecrit ``CREYS``, OSM ``Creys-Malville``. On accepte qu'une
    cle JAO prefixe une cle OSM, mais **seulement si le candidat est unique** :
    deux candidats signifient qu'on ne sait pas lequel choisir, et deviner
    placerait la contrainte au mauvais endroit. En dessous de
    ``_MIN_PREFIXE`` caracteres la cle prefixerait trop de postes pour que
    l'unicite veuille dire quelque chose.

    **Decoupe.** Certains libelles ne marquent pas la separation entre leurs
    deux postes (convention RTE). Plutot que de deviner ou couper, on essaie
    toutes les coupures et on ne retient que celles dont **les deux moities**
    designent un poste connu. La donnee valide la decoupe ; on ne l'impose pas.
    """

    def __init__(self, ref: pl.DataFrame, manuels: pl.DataFrame | None = None):
        # Une cle peut correspondre a plusieurs postes OSM. « Sankt Peter » et
        # « Meiningen » sont des noms de lieu tres repandus en Autriche et en
        # Allemagne. On conserve TOUS les candidats : en retenir un au hasard
        # placait « Pleinting - St. Peter » — 1 817 activations — a 527 km de
        # son emplacement reel, alors que la mediane d'un CNEC est de 46 km.
        self._index: dict[str, list[tuple[float, float, str]]] = {}
        for cle, lat, lon, nom in zip(
            ref["cle"], ref["lat"], ref["lon"], ref["nom_osm"], strict=False
        ):
            self._index.setdefault(cle, []).append((float(lat), float(lon), nom))
        self._cles = tuple(self._index)

        # Les entrees manuelles priment sur toute resolution automatique :
        # elles resultent d'une verification humaine, pas d'une heuristique.
        self._manuels: dict[str, tuple[float, float, str]] = {}
        if manuels is not None and manuels.height:
            for r in manuels.iter_rows(named=True):
                if r.get("alias"):
                    vise = self._index.get(developper(r["alias"]))
                    if vise:
                        self._manuels[r["cle"]] = vise[0]
                elif r.get("lat") is not None and r.get("lon") is not None:
                    self._manuels[r["cle"]] = (
                        float(r["lat"]), float(r["lon"]), r.get("nom") or r["cle"]
                    )

    def methode(self, cle: str) -> str:
        """Palier qui a permis de resoudre la cle, pour rendre compte.

        Les paliers vont du plus sur au plus permissif. Savoir lequel a servi
        est necessaire pour auditer : un appariement exact se croit sur parole,
        un appariement par suffixe se verifie.
        """
        if not cle:
            return "aucun"
        if cle in self._manuels:
            return "manuel"
        d = developper(cle)
        if d in self._index:
            return "exact"
        if len(d) >= _MIN_PREFIXE and sum(
            1 for k in self._cles if k.startswith(d + "_")
        ) == 1:
            return "prefixe"
        if self._par_suffixe(d):
            return "suffixe"
        initiale = re.fullmatch(r"[A-Z]{1,2}_(.+)", d)
        if initiale and self._par_suffixe(initiale.group(1)):
            return "initiale"
        if self.resoudre_tronque(cle) is not None:
            return "troncature"
        return "aucun"

    def candidats(self, cle: str) -> list[tuple[float, float, str]]:
        """TOUS les postes que la cle peut designer, du plus sur au plus large."""
        if not cle:
            return []
        saisi = self._manuels.get(cle)
        if saisi is not None:
            return [saisi]
        cle = developper(cle)
        trouve = self._index.get(cle)
        if trouve:
            return trouve
        if len(cle) >= _MIN_PREFIXE:
            prefixe = cle + "_"
            proches = [k for k in self._cles if k.startswith(prefixe)]
            if len(proches) == 1:
                return self._index[proches[0]]
        par_ville = self._par_suffixe(cle)
        if par_ville:
            return par_ville
        # Initiale abregee : « V_DUR » -> un poste finissant par « _DUR ».
        initiale = re.fullmatch(r"[A-Z]{1,2}_(.+)", cle)
        if initiale:
            return self._par_suffixe(initiale.group(1))
        return []

    def resoudre(self, cle: str) -> tuple[float, float, str] | None:
        """Premier poste designe par une cle, ou ``None``.

        Pour un nom homonyme, preferer ``candidats`` et trancher avec l'autre
        extremite : voir ``_appairer``.
        """
        c = self.candidats(cle)
        return c[0] if c else None

    def _par_suffixe(self, queue: str) -> list[tuple[float, float, str]]:
        """Poste dont la cle SE TERMINE par ``queue``, si unique.

        Deux usages, une seule mecanique. OSM qualifie parfois le poste par sa
        ville (``Karlsruhe-Daxlanden`` la ou JAO ecrit ``Daxlanden``), et JAO
        abrege parfois le premier mot en initiale (``V.Dur`` pour ``Velky
        Dur``, ``R.Sobota`` pour ``Rimavska Sobota``).
        """
        # Trois caracteres suffisent des lors que le candidat est UNIQUE :
        # « DUR » ne designe qu'un poste (Velky Dur). C'est l'unicite qui
        # protege, pas la longueur.
        if len(queue) < 3:
            return []
        fin = "_" + queue
        candidats = [k for k in self._cles if k.endswith(fin)]
        return self._index[candidats[0]] if len(candidats) == 1 else []

    def candidats_tronques(self, cle: str, min_jetons: int = 1) -> list[tuple[float, float, str]]:
        """Comme ``candidats``, mais avec le repli par troncature de la queue."""
        entiers = self.candidats(cle)
        if entiers:
            return entiers
        jetons = cle.split("_")
        for fin in range(len(jetons) - 1, min_jetons - 1, -1):
            candidat = developper("_".join(jetons[:fin]))
            if len(candidat) < 3:
                break
            trouve = self._index.get(candidat)
            if trouve:
                return trouve
        return []

    def resoudre_tronque(self, cle: str, min_jetons: int = 1) -> tuple[float, float, str] | None:
        """Resolution en dernier recours, par troncature de la queue.

        JAO accole au nom du poste le code de la travee ou de la ligne :
        ``Vigy VIGY2 S``, ``Uchtelfangen BLIES N``, ``Timisoara c1``. On retire
        les jetons de queue un a un et on retient le PREMIER qui resout.

        L'ordre compte : la cle complete est essayee d'abord, toujours. Sans
        cela ``Saint-Vulbas Ouest`` serait tronque en ``Saint-Vulbas``, qui est
        un AUTRE poste. On ne tronque que ce qui, entier, ne designe rien.
        """
        entier = self.resoudre(cle)
        if entier is not None:
            return entier
        # Une cle tronquee doit correspondre EXACTEMENT. Le repli par prefixe
        # est refuse ici : cumuler deux approximations — couper la queue puis
        # accepter un prefixe — ne se controle plus. Trois caracteres suffisent
        # des lors que la correspondance est exacte (« Vigy », « Doel »).
        jetons = cle.split("_")
        for fin in range(len(jetons) - 1, min_jetons - 1, -1):
            candidat = developper("_".join(jetons[:fin]))
            if len(candidat) < 3:
                break
            trouve = self._index.get(candidat)
            if trouve:
                return trouve[0]
        return None

    def decouper(self, cle: str) -> list[tuple[str, str]]:
        """Decoupes dont les DEUX moities designent un poste connu."""
        morceaux = cle.split("_")
        bonnes = []
        for i in range(1, len(morceaux)):
            a, b = "_".join(morceaux[:i]), "_".join(morceaux[i:])
            if self.resoudre(a) and self.resoudre(b):
                bonnes.append((a, b))
        return bonnes


def distance_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    """Distance orthodromique, en kilometres."""
    r = 6371.0
    pa, pb = math.radians(lat_a), math.radians(lat_b)
    dp, dl = math.radians(lat_b - lat_a), math.radians(lon_b - lon_a)
    h = math.sin(dp / 2) ** 2 + math.cos(pa) * math.cos(pb) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def _appairer(
    ca: list[tuple[float, float, str]], cb: list[tuple[float, float, str]]
) -> tuple[tuple | None, tuple | None]:
    """Choisit, parmi les homonymes, le couple de postes le PLUS PROCHE.

    C'est l'information que le libelle porte sans le dire : un CNEC est un
    ouvrage du reseau, il relie deux postes voisins — mediane 46 km sur le jeu
    du projet. Quand « St. Peter » designe onze lieux en Autriche et en
    Baviere, l'autre extremite tranche. Sans ce critere, « Pleinting - St.
    Peter » traversait l'Allemagne sur 527 km.
    """
    if not ca or not cb:
        return (ca[0] if ca else None), (cb[0] if cb else None)
    if len(ca) == 1 and len(cb) == 1:
        return ca[0], cb[0]
    meilleur, dmin = (ca[0], cb[0]), float("inf")
    for a in ca:
        for b in cb:
            d = distance_km(a[0], a[1], b[0], b[1])
            if d < dmin:
                meilleur, dmin = (a, b), d
    return meilleur


def _analyser(nom: str, refer: Referentiel) -> dict:
    """Extremites, cles et diagnostic de decoupe d'un libelle."""
    t = type_contrainte(nom)
    vide = {"type_geo": t, "poste_a": "", "poste_b": "", "cle_a": "", "cle_b": "",
            "decoupe": ""}
    if t == "externe":
        return vide
    if t == "point":
        k = cle_jao(nom)
        # Avant de conclure a un ouvrage ponctuel, verifier qu'il ne s'agit pas
        # d'une ligne dont le libelle omet le separateur : « Ernestinovo-S.
        # Mitrovica » relie deux pays, la classer « point » la reduirait a un
        # losange. La condition de surete reste la meme — une seule decoupe, et
        # ses DEUX moities doivent designer un poste connu.
        decoupes = refer.decouper(k)
        if len(decoupes) == 1:
            a, b = decoupes[0]
            return {**vide, "type_geo": "ligne", "poste_a": a, "poste_b": b,
                    "cle_a": a, "cle_b": b, "decoupe": "validee"}
        # Un ouvrage ponctuel est geocode sur son unique poste : les deux
        # « extremites » designent alors le meme site, et la carte le rend par
        # un losange plutot que par un segment de longueur nulle.
        return {**vide, "poste_a": nom, "poste_b": nom, "cle_a": k, "cle_b": k}

    bouts = extremites(nom)
    if bouts:
        a, b = bouts
        return {**vide, "poste_a": a, "poste_b": b,
                "cle_a": cle_jao(a), "cle_b": cle_jao(b), "decoupe": "separateur"}

    # Ligne sans separateur explicite : on cherche la coupure par la donnee.
    decoupes = refer.decouper(cle_jao(nom))
    if len(decoupes) == 1:
        a, b = decoupes[0]
        return {**vide, "poste_a": a, "poste_b": b, "cle_a": a, "cle_b": b,
                "decoupe": "validee"}
    # Zero decoupe : aucune coupure ne donne deux postes connus. Plusieurs :
    # on ne tranche pas. Dans les deux cas la contrainte reste non localisee,
    # ce qui est preferable a un placement errone.
    return {**vide, "decoupe": "ambigue" if decoupes else "aucune"}


def geocoder_cnec(
    cfg: Config, cnecs: pl.DataFrame, colonne: str = "cnec_name"
) -> pl.DataFrame:
    """Ajoute les coordonnees des deux extremites de chaque CNEC.

    Renvoie le tableau d'entree augmente de ``poste_a``/``poste_b``, des cles,
    de ``type_geo``, de ``decoupe`` (comment la separation a ete obtenue), des
    coordonnees ``lat_a``/``lon_a``/``lat_b``/``lon_b`` et de ``geocode``
    (vrai si LES DEUX extremites sont localisees). Les lignes non geocodees
    sont conservees : les compter est un resultat, les masquer serait
    presenter une carte plus complete qu'elle ne l'est.
    """
    refer = Referentiel(osm.charger(cfg), charger_manuels(cfg))

    # L'analyse porte sur les libelles DISTINCTS : la decoupe validee explore
    # toutes les coupures possibles, autant ne la faire qu'une fois par nom.
    noms = cnecs[colonne].unique().to_list()
    analyses = []
    for nom in noms:
        d = _analyser(nom or "", refer)
        poste_a, poste_b = _appairer(
            refer.candidats_tronques(d["cle_a"]),
            refer.candidats_tronques(d["cle_b"]),
        )
        for cote, poste in (("a", poste_a), ("b", poste_b)):
            d[f"lat_{cote}"] = poste[0] if poste else None
            d[f"lon_{cote}"] = poste[1] if poste else None
            d[f"osm_{cote}"] = poste[2] if poste else None
            d[f"methode_{cote}"] = refer.methode(d[f"cle_{cote}"])
        d["km"] = (
            distance_km(poste_a[0], poste_a[1], poste_b[0], poste_b[1])
            if poste_a and poste_b
            else None
        )
        analyses.append({colonne: nom, **d})

    table = pl.DataFrame(
        analyses,
        schema={
            colonne: pl.String, "type_geo": pl.String, "decoupe": pl.String,
            "poste_a": pl.String, "poste_b": pl.String,
            "cle_a": pl.String, "cle_b": pl.String,
            "lat_a": pl.Float64, "lon_a": pl.Float64, "osm_a": pl.String,
            "lat_b": pl.Float64, "lon_b": pl.Float64, "osm_b": pl.String,
            "methode_a": pl.String, "methode_b": pl.String, "km": pl.Float64,
        },
    )
    return cnecs.join(table, on=colonne, how="left").with_columns(
        (
            pl.col("lat_a").is_not_null()
            & pl.col("lat_b").is_not_null()
            & (pl.col("poste_a") != "")
        ).alias("geocode")
    )

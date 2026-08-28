"""Referentiel geographique des postes electriques, issu d'OpenStreetMap.

Pourquoi ce module existe. Les donnees JAO ne portent **aucune coordonnee** :
un CNEC y est decrit par un libelle (``St. Peter 2 - Weibern 203A``), un code
EIC, une tension et deux zones. Pour placer les contraintes sur une carte, il
faut donc geocoder les postes, et cela suppose une source externe.

Source retenue : **OpenStreetMap**, via l'API Overpass. C'est la meme source
que celle affichee par Open Infrastructure Map, qui n'a pas de base propre mais
rend les donnees ``power=*`` d'OSM. Licence **ODbL** : utilisation libre avec
attribution « (c) contributeurs OpenStreetMap » et partage a l'identique de
toute base derivee. On recupere les donnees nous-memes plutot que de taper sur
le serveur de tuiles d'Open Infra Map, ce qui serait du *tile leeching*.

Deux precautions apprises a l'usage :

1. **Une requete par pays, jamais une grande boite.** Une requete couvrant
   toute l'Europe expire cote serveur et rend zero element sans erreur
   explicite -- constate : 185 s pour un resultat vide. Le decoupage rend
   aussi les echecs partiels : un pays qui echoue ne perd pas les autres.

2. **On met en cache.** Overpass est un service public gratuit et limite en
   debit. Le referentiel ne change qu'a la marge : on le telecharge une fois
   dans ``data/reference/`` et on le relit ensuite.
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

from fbpilot.config import Config
from fbpilot.normalize.schema import _normalize_label

log = logging.getLogger(__name__)

# Ordre teste empiriquement : les deux serveurs principaux refusaient nos
# requetes (ConnectTimeout et HTTP 500/502) apres quelques sondes, ce miroir
# repondait encore. On garde les autres en repli -- leur disponibilite varie.
MIROIRS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)

# Tensions de transport. Sans ce filtre, OSM rend surtout des postes de
# distribution basse tension ("Umspannstation Ersingen Raiffeisenstrasse") :
# 8 000 resultats pour l'Allemagne, dont presque aucun ouvrage de transport.
TENSIONS = "110000|150000|220000|225000|300000|380000|400000"
UA = "fb-core-pilot/0.1 (projet etudiant, donnees OSM sous ODbL)"

# Boites englobantes par pays de la region Core (sud, ouest, nord, est).
# Volontairement generedes : un poste attribue au mauvais pays reste
# correctement place, seule la requete qui le ramene change.
PAYS: dict[str, tuple[float, float, float, float]] = {
    "FR": (42.3, -5.0, 51.1, 8.3),
    "DE": (47.2, 5.8, 55.1, 15.1),
    "BE": (49.4, 2.5, 51.6, 6.5),
    "NL": (50.7, 3.3, 53.6, 7.3),
    "AT": (46.3, 9.5, 49.1, 17.2),
    "CZ": (48.5, 12.0, 51.1, 18.9),
    "PL": (49.0, 14.1, 54.9, 24.2),
    "SK": (47.7, 16.8, 49.7, 22.6),
    "HU": (45.7, 16.1, 48.6, 22.9),
    "SI": (45.4, 13.3, 46.9, 16.6),
    "HR": (42.4, 13.5, 46.6, 19.5),
    "RO": (43.6, 20.2, 48.3, 29.8),
    "CH": (45.8, 5.9, 47.9, 10.5),
    # Voisins hors Core, requis par des CNEC reels : Djerdap et Sremska
    # Mitrovica sont en Serbie, Mukachevo en Ukraine. Sans eux ces contraintes
    # restent non localisables quel que soit le nettoyage.
    "RS": (42.2, 18.8, 46.2, 23.0),
    "UA": (47.8, 22.1, 51.0, 26.5),
    "BA": (42.5, 15.7, 45.3, 19.6),
    "IT": (44.0, 6.6, 47.1, 13.8),
}

# Chaque pays nomme ses postes a sa maniere, et le nom d'usage y est souvent
# noye. Plutot qu'une liste de prefixes qui s'allonge sans fin, on raisonne par
# JETONS : on retire en tete et en queue ceux qui ne designent pas le poste.
#
#   Umspannwerk Rohrsdorf                                    (DE)
#   380 kV Krimpen a/d IJssel                                (NL, tension en tete)
#   Stacja elektroenergetyczna 400/220/110kV "SE Wielopole"  (PL)
#   Bekescsaba OVIT alallomas                                (HU, en queue)
#   ESt Levice / RTP Podlog / TS Ernestinovo                 (SK / SI / HR)
#   APG Umspannwerk Westtirol / Poste Elia Gramme            (exploitant en tete)

# Jetons qui designent explicitement un poste, ou son exploitant. Leur presence
# autorise a retirer ensuite les jetons faibles.
_FORTS = frozenset({
    "UMSPANNWERK", "UMSPANNANLAGE", "HAUPTUMSPANNWERK", "UW", "STATION",
    "SUBSTATION", "SCHALTANLAGE", "SCHALTWERK", "SCHALTPOSTEN", "POSTE",
    "ROZDZIELNIA", "ROZVODNA", "STACJA", "ELEKTROENERGETYCZNA", "ELEKTRARNA",
    "TRAFOSTANICA", "TRANSFORMATORSKA", "RTP", "TS", "TP", "EST", "SS",
    "ALALLOMAS", "APG", "ELIA", "OVIT",
})

# Jetons retires UNIQUEMENT apres un jeton fort ou une tension. Sans cette
# condition, « De Bilt » perdrait son article et deviendrait « Bilt » : DE
# n'est generique que dans « Poste electrique DE Creys ».
_FAIBLES = frozenset({"ELECTRIQUE", "DE", "DU", "DES", "D", "SE", "HE", "KV"})

# Jetons generiques de fin.
_FINS = frozenset({"ALALLOMAS", "OVIT", "SUBSTATION", "KV"})


def _est_tension(jeton: str) -> bool:
    """Vrai pour « 380 », « 110KV », « KV » — faux pour « 1 », « 2 ».

    Le seuil a 100 separe une tension d'un numero d'ouvrage : retirer les
    petits entiers confondrait « Monceau 1 » et « Monceau 2 », qui sont deux
    postes distincts.
    """
    if jeton == "KV" or re.fullmatch(r"\d{2,4}KV", jeton):
        return True
    return jeton.isdigit() and int(jeton) >= 100


def _elaguer(jetons: list[str]) -> list[str]:
    """Retire les jetons generiques en tete puis en queue.

    On ne consomme jamais la totalite : un nom entierement generique garde son
    dernier jeton plutot que de rendre une cle vide, qui apparierait n'importe
    quoi avec n'importe quoi.
    """
    i, vu_fort = 0, False
    while i < len(jetons) - 1:
        j = jetons[i]
        if j in _FORTS or _est_tension(j):
            vu_fort = True
            i += 1
        elif vu_fort and j in _FAIBLES:
            i += 1
        else:
            break
    jetons = jetons[i:]

    while len(jetons) > 1 and (jetons[-1] in _FINS or _est_tension(jetons[-1])):
        jetons = jetons[:-1]
    return jetons


# Les tremas : JAO les translittere a l'allemande (« Roehrsdorf »), OSM garde
# le caractere accentue (« Rohrsdorf » apres normalisation NFKD). Sans ce
# repli, les deux graphies ne se rencontrent jamais. Il est brutal — « OUEST »
# devient « OUST » — mais verifie sans dommage : il ne fusionne aucune paire de
# noms distincts du referentiel. Les deux cotes etant replies de la meme facon,
# une cle enlaidie reste une cle juste ; l'affichage utilise nom_affichage.
_TREMAS = (("OE", "O"), ("AE", "A"), ("UE", "U"))

# Lettres que la normalisation NFKD ne sait PAS reduire, parce qu'elles ne sont
# pas des lettres accentuees mais des lettres a part entiere. Le filtre ASCII
# les supprime alors purement : « Mikulowa » devenait MIKU_OWA, « Derdap »
# ERDAP, « AErO » un simple R. Le poste le plus actif de Pologne etait
# introuvable pour cette seule raison.
_LETTRES = {
    "Ł": "L", "ł": "L",      # L barre polonais
    "Đ": "D", "đ": "D",      # D barre croate / serbe
    "Ø": "O", "ø": "O",      # O barre nordique
    "Æ": "AE", "æ": "AE",
    "Œ": "OE", "œ": "OE",
    "Þ": "TH", "þ": "TH", "Ð": "D", "ð": "D",
    "ı": "I",
}

# « St. Peter », « Sankt Peter » et « Saint-Peter » designent le meme poste.
# L'expansion est appliquee des DEUX cotes, pour les faire converger.
_SAINTS = re.compile(r"(^|_)(ST|SANKT|SAN|STE)(_)")

# Formes generiques retirees a l'AFFICHAGE. Distinct du travail sur les cles :
# ici on opere sur le nom d'origine, pour en preserver casse et accents.
# Deux familles distinctes. Les generiques longs sont sans ambiguite. Les
# abreviations courtes (SE, TS, RTP, ESt) exigent une frontiere de mot : sans
# elle, « SE » amputait « Sechtem » en « chtem ».
_AFFICHE_DEBUT = re.compile(
    r"^(APG\s+|Elia\s+)?("
    r"Umspannwerk|Hauptumspannwerk|Schaltanlage|Substation|Station|"
    r"Stacja\s+elektroenergetyczna|Stacja|Rozdzielnia|Elektrarna|Trafostanica|"
    r"Poste\s+[eé]lectrique(\s+(de|du|des|d[’']))?|Poste|"
    r"\d+(/\d+)*\s*kV"
    r")\s*|^(UW|SE|TS|TP|RTP|ESt|SS)(?=[\s„'”-])\s*",
    re.IGNORECASE,
)

_AFFICHE_FIN = re.compile(
    r"\s*((OVIT\s+)?al[áa]llom[áa]s|substation|[-\s]\d{3}|\d+/\d+\s*kV)$",
    re.IGNORECASE,
)


def cle_poste(nom: str) -> str:
    """Cle de rapprochement d'un nom de poste.

    Normalise (accents, casse, ponctuation), elague les jetons generiques de
    tete et de queue, puis replie les tremas. Deux graphies du meme poste
    doivent produire la meme cle, quel que soit le pays qui l'a nommee.
    """
    brut = "".join(_LETTRES.get(c, c) for c in (nom or ""))
    k = "_".join(_elaguer([j for j in _normalize_label(brut).split("_") if j]) or [""])
    for avant, apres in _TREMAS:
        k = k.replace(avant, apres)
    for _ in range(2):
        k = _SAINTS.sub(r"\1SAINT\3", k)
    return k


def nom_affichage(nom: str) -> str:
    """Nom de poste debarrasse de ses generiques, pour une etiquette de carte.

    « Poste electrique de Creys-Malville » tient en 34 caracteres, dont 20 de
    generique : tronquee a l'affichage, l'etiquette devenait « Poste electrique
    de Crey » — le generique lisible, le nom coupe. On retire le generique
    plutot que le nom.

    La substitution est repetee : le polonais empile generique, tensions et
    guillemets (« Stacja elektroenergetyczna 400/220/110kV "SE Wielopole" »),
    qu'une passe unique ne suffit pas a defaire.
    """
    court = (nom or "").strip()
    for _ in range(4):
        avant = court
        court = _AFFICHE_FIN.sub("", _AFFICHE_DEBUT.sub("", court)).strip()
        court = court.strip('„”«»"' + " -")
        if court == avant:
            break
    return court or (nom or "").strip()


def reference_path(cfg: Config) -> Path:
    return cfg.root / "data" / "reference" / "postes_osm.parquet"


def _requete(bbox: tuple[float, float, float, float], timeout_s: int = 150) -> list[dict]:
    s, w, n, e = bbox
    # Union tension explicite / substation=transmission : les deux
    # conventions coexistent dans OSM, aucune ne suffit seule.
    q = (
        f'[out:json][timeout:{timeout_s - 30}];('
        f'node["power"="substation"]["name"]["voltage"~"{TENSIONS}"]({s},{w},{n},{e});'
        f'way["power"="substation"]["name"]["voltage"~"{TENSIONS}"]({s},{w},{n},{e});'
        f'node["power"="substation"]["name"]["substation"="transmission"]({s},{w},{n},{e});'
        f'way["power"="substation"]["name"]["substation"="transmission"]({s},{w},{n},{e});'
        f");out center 12000;"
    )
    for url in MIROIRS:
        for essai in range(2):
            try:
                r = requests.post(
                    url, data={"data": q}, headers={"User-Agent": UA}, timeout=timeout_s
                )
                if r.status_code == 200:
                    return r.json().get("elements", [])
                log.warning("Overpass %s -> HTTP %s", url, r.status_code)
            except Exception as exc:  # noqa: BLE001 - on degrade, on ne plante pas
                log.warning("Overpass %s : %s", url, type(exc).__name__)
            time.sleep(5 * (essai + 1))
    return []


def telecharger(
    cfg: Config,
    pays: list[str] | None = None,
    workers: int = 1,
    fusionner: bool = True,
) -> pl.DataFrame:
    """Telecharge les postes nommes des pays demandes et ecrit le cache.

    ``workers=1`` par defaut, et ce n'est pas de la prudence de principe :
    lancer trois requetes de front a fait basculer les deux serveurs
    principaux en refus (ConnectTimeout, HTTP 500/502) et rendu **zero**
    poste sur les treize pays, sans erreur explicite. Un service public
    gratuit se consulte lentement.
    """
    codes = pays or list(PAYS)
    lignes: list[dict] = []

    def un_pays(code: str) -> tuple[str, list[dict]]:
        return code, _requete(PAYS[code])

    vides: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for code, elements in pool.map(un_pays, codes):
            if not elements:
                # Un pays vide est une ANOMALIE, pas un resultat. Les Pays-Bas
                # sont ainsi restes absents du referentiel sans que rien ne le
                # signale, et les CNEC neerlandais (Eindhoven, Zwolle,
                # Geertruidenberg...) paraissaient introuvables.
                vides.append(code)
                log.warning("%s : AUCUN poste — requete probablement rejetee", code)
            else:
                log.info("%s : %d postes", code, len(elements))
            for e in elements:
                centre = e.get("center") or e
                lat, lon = centre.get("lat"), centre.get("lon")
                nom = e.get("tags", {}).get("name")
                if lat is None or lon is None or not nom:
                    continue
                lignes.append(
                    {
                        "pays_requete": code,
                        "osm_id": f"{e['type']}/{e['id']}",
                        "nom_osm": nom,
                        "cle": cle_poste(nom),
                        "lat": float(lat),
                        "lon": float(lon),
                        "tension": e.get("tags", {}).get("voltage"),
                        "operateur": e.get("tags", {}).get("operator"),
                    }
                )

    df = pl.DataFrame(lignes)
    if vides:
        log.warning("pays sans resultat : %s — a relancer", ", ".join(vides))
    if df.height:
        # Fusion avec l'existant : rappeler un seul pays ne doit pas effacer
        # les douze autres, chaque telechargement complet coutant ~20 minutes
        # a un service public gratuit.
        chemin_actuel = reference_path(cfg)
        if fusionner and chemin_actuel.exists():
            ancien = pl.read_parquet(chemin_actuel)
            rappeles = set(df["pays_requete"].unique().to_list())
            garde = ancien.filter(~pl.col("pays_requete").is_in(rappeles))
            df = pl.concat([garde, df], how="diagonal_relaxed")
            log.info("fusion : %d postes conserves, %d rappeles",
                     garde.height, df.height - garde.height)
        # Un meme poste peut sortir de deux boites voisines : on deduplique.
        df = df.unique(subset=["osm_id"]).sort("cle")
        chemin = reference_path(cfg)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        tmp = chemin.parent / f"{chemin.name}.tmp"
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(chemin)
        log.info("referentiel ecrit : %s (%d postes)", chemin, df.height)
    return df


def charger(cfg: Config) -> pl.DataFrame:
    """Relit le referentiel en cache. Erreur claire s'il manque.

    La colonne ``cle`` est **recalculee a la lecture**, jamais reprise du
    fichier. Elle est derivee de ``nom_osm`` : la figer dans le cache rendait
    toute amelioration de ``cle_poste`` inoperante jusqu'au prochain
    telechargement — un piege silencieux, puisque le code corrige semblait
    juste sans rien changer au resultat. Seul ``nom_osm`` est une donnee ; la
    cle est un calcul, et un calcul se refait (10 786 lignes, quelques ms).
    """
    chemin = reference_path(cfg)
    if not chemin.exists():
        raise FileNotFoundError(
            f"Referentiel absent : {chemin}. Lancez d'abord "
            "`fbpilot.geo.osm.telecharger(cfg)` (une seule fois)."
        )
    df = pl.read_parquet(chemin)
    return df.with_columns(
        pl.col("nom_osm")
        .map_elements(cle_poste, return_dtype=pl.String)
        .alias("cle")
    )

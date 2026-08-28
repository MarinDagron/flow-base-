"""Parc eolien et solaire : localisation et puissance installee.

Ce module repond a la premiere des trois questions d'une carte de production
renouvelable : **ou sont les actifs, et quelle est leur puissance ?** Le
facteur de charge, lui, n'est publie par personne (voir ``facteur``).

Deux sources, aux qualites opposees :

``osm``
    OpenStreetMap, via Overpass. Couvre les treize pays Core d'un seul geste.
    Mesure sur les Pays-Bas : **98 % des parcs eoliens portent leur puissance**,
    89 % des centrales solaires. Couverture inegale d'un pays a l'autre.

``mastr``
    Le Marktstammdatenregister allemand, exhaustif jusqu'au photovoltaique
    residentiel. On utilise les exports **a date de reference** (« Stichtag »)
    plutot que l'export courant : celui du 1er juillet 2025 decrit le parc tel
    qu'il etait un mois apres notre date cible, et chaque unite porte sa date
    de mise en service, donc le parc du 1er juin 2025 s'en deduit exactement.

Un avertissement qui doit accompagner toute carte issue de ce module : la
densite affichee melange la densite reelle et la qualite du registre.
L'Allemagne paraitra dense parce que le MaStR est exhaustif, pas parce qu'elle
l'est davantage que ses voisins. Le recalage ENTSO-E (voir ``recalage``)
corrige l'amplitude par zone, jamais la repartition a l'interieur d'une zone.
"""

from __future__ import annotations

import logging
import re
import time
import zipfile
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import polars as pl
import requests

from fbpilot.config import Config
from fbpilot.geo import frontieres, osm

log = logging.getLogger(__name__)

__all__ = [
    "SCHEMA",
    "attribuer_pays",
    "puissance_mw",
    "telecharger_osm",
    "charger",
    "url_mastr",
    "telecharger_mastr",
]

# Schema commun aux deux sources. Tout ce qui suit dans la chaine ne connait
# que ces colonnes : ajouter un registre national revient a produire ce
# tableau, rien de plus.
SCHEMA = {
    "source": pl.String,
    "id": pl.String,
    "filiere": pl.String,  # "eolien" | "solaire"
    "nom": pl.String,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "puissance_mw": pl.Float64,
    "mise_en_service": pl.Date,
    "pays": pl.String,          # pays REEL, deduit des coordonnees
    "boite": pl.String,         # boite de requete d'origine, pour tracabilite
}

# OSM ecrit la puissance en texte libre : « 108 MW », « 6.8 MWp », « 500 kW »,
# « 3.421 MW », parfois « yes ». Mesure sur les Pays-Bas : 89 % des centrales
# solaires portent une valeur, mais toutes ne sont pas exploitables.
_PUISSANCE = re.compile(
    r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*(GW|MW|kW|W)p?\s*$", re.IGNORECASE
)
_VERS_MW = {"GW": 1000.0, "MW": 1.0, "KW": 1e-3, "W": 1e-6}


def puissance_mw(valeur: str | None) -> float | None:
    """Convertit un libelle de puissance OSM en MW, ou ``None``.

    Rend ``None`` plutot que zero pour « yes » ou une valeur illisible : une
    puissance inconnue n'est pas une puissance nulle, et les compter comme
    nulles minorerait silencieusement la carte.
    """
    if not valeur:
        return None
    m = _PUISSANCE.match(str(valeur))
    if not m:
        return None
    nombre = float(m.group(1).replace(",", "."))
    return nombre * _VERS_MW[m.group(2).upper()]


def reference_path(cfg: Config) -> Path:
    return cfg.root / "data" / "reference" / "parc_renouvelable.parquet"


def _requete_overpass(bbox: tuple[float, float, float, float], filiere: str,
                      timeout_s: int = 180) -> list[dict]:
    """Centrales d'une filiere dans une boite, via Overpass.

    On interroge les **centrales** (``power=plant``) et non les generateurs
    unitaires : une eolienne isolee n'a de puissance renseignee que dans 57 %
    des cas, contre 98 % pour un parc, et l'agregation a 10 km ne distingue de
    toute facon pas les machines d'un meme parc.
    """
    s, w, n, e = bbox
    q = (
        f"[out:json][timeout:{timeout_s - 30}];("
        f'way["power"="plant"]["plant:source"="{filiere}"]({s},{w},{n},{e});'
        f'relation["power"="plant"]["plant:source"="{filiere}"]({s},{w},{n},{e});'
        f'node["power"="plant"]["plant:source"="{filiere}"]({s},{w},{n},{e});'
        f");out center {LIMITE};"
    )
    for url in osm.MIROIRS:
        for essai in range(2):
            try:
                r = requests.post(
                    url, data={"data": q},
                    headers={"User-Agent": osm.UA}, timeout=timeout_s,
                )
                if r.status_code == 200:
                    return r.json().get("elements", [])
                log.warning("Overpass %s -> HTTP %s", url, r.status_code)
            except Exception as exc:  # noqa: BLE001 - on degrade, on ne plante pas
                log.warning("Overpass %s : %s", url, type(exc).__name__)
            time.sleep(5 * (essai + 1))
    return []


# Limite de resultats par requete. Une reponse qui l'atteint EXACTEMENT est
# suspecte : Overpass tronque sans le dire. On la traite comme un echec.
LIMITE = 20000


def _requete_decoupee(bbox: tuple[float, float, float, float], filiere: str,
                      profondeur: int = 0, max_profondeur: int = 3) -> list[dict]:
    """Interroge Overpass en decoupant la boite quand elle est trop grande.

    Deux echecs se ressemblent et se traitent pareil : le serveur qui expire
    (HTTP 504 sur l'Allemagne entiere, constate) et la reponse tronquee a la
    limite de resultats, qui ne dit pas son nom. Dans les deux cas on coupe la
    boite en quatre et on recommence — jusqu'a ``max_profondeur``, soit 64
    sous-boites au plus, ce qui suffit largement.

    Une boite legitimement vide coute alors quatre requetes inutiles au
    premier niveau. C'est le prix d'une recuperation complete, et il est bien
    inferieur a celui d'un pays silencieusement absent.
    """
    elements = _requete_overpass(bbox, filiere)
    tronquee = len(elements) >= LIMITE
    if elements and not tronquee:
        return elements
    if profondeur >= max_profondeur:
        if tronquee:
            log.warning("boite %s toujours tronquee a la profondeur max", bbox)
        return elements

    raison = "tronquee" if tronquee else "vide ou en echec"
    log.info("  boite %s : %s, decoupe en 4 (niveau %d)",
             tuple(round(x, 1) for x in bbox), raison, profondeur + 1)
    s, w, n, e = bbox
    ms, me = (s + n) / 2, (w + e) / 2
    combine: list[dict] = []
    vus: set[str] = set()
    for sous in ((s, w, ms, me), (s, me, ms, e), (ms, w, n, me), (ms, me, n, e)):
        for el in _requete_decoupee(sous, filiere, profondeur + 1, max_profondeur):
            cle = f"{el['type']}/{el['id']}"
            if cle not in vus:      # une boite voisine peut rendre le meme objet
                vus.add(cle)
                combine.append(el)
        time.sleep(1)
    return combine


def telecharger_osm(
    cfg: Config, pays: list[str] | None = None, fusionner: bool = True
) -> pl.DataFrame:
    """Telecharge les centrales eoliennes et solaires des pays demandes.

    Une requete par pays et par filiere, sequentiellement : une boite couvrant
    toute l'Europe expire cote serveur et rend zero element sans erreur
    explicite. Un pays qui echoue est signale et ne perd pas les autres.
    """
    codes = pays or list(osm.PAYS)
    lignes: list[dict] = []
    vides: list[str] = []

    for code in codes:
        for filiere_osm, filiere in (("wind", "eolien"), ("solar", "solaire")):
            elements = _requete_decoupee(osm.PAYS[code], filiere_osm)
            retenus = 0
            for e in elements:
                centre = e.get("center") or e
                lat, lon = centre.get("lat"), centre.get("lon")
                tags = e.get("tags", {})
                p = puissance_mw(tags.get("plant:output:electricity"))
                if lat is None or lon is None or p is None or p <= 0:
                    continue
                retenus += 1
                lignes.append(
                    {
                        "source": "osm",
                        "id": f"{e['type']}/{e['id']}",
                        "filiere": filiere,
                        "nom": tags.get("name"),
                        "lat": float(lat),
                        "lon": float(lon),
                        "puissance_mw": p,
                        "mise_en_service": _annee_osm(tags),
                        "pays": code,
                    }
                )
            if not elements:
                vides.append(f"{code}/{filiere}")
                log.warning("%s %s : AUCUNE centrale — requete rejetee ?",
                            code, filiere)
            else:
                log.info("%s %s : %d centrales, %d exploitables",
                         code, filiere, len(elements), retenus)
            time.sleep(2)

    if vides:
        log.warning("requetes sans resultat : %s", ", ".join(vides))
    brut = pl.DataFrame(
        lignes, schema={k: v for k, v in SCHEMA.items() if k != "boite"}
    )
    df = attribuer_pays(cfg, brut)
    deborde = df.filter(~pl.col("pays").is_in(codes))
    if deborde.height:
        log.info("%d actifs hors des pays demandes (%.0f MW) — debordement de "
                 "boite, reattribues a %s", deborde.height,
                 deborde["puissance_mw"].sum(),
                 ", ".join(sorted(set(deborde["pays"].drop_nulls().to_list()))[:8]))
    return _ecrire(cfg, df, "osm", fusionner, pays=codes)


def _annee_osm(tags: dict) -> date | None:
    """Date de mise en service, si OSM la porte (``start_date``)."""
    brut = tags.get("start_date") or ""
    m = re.match(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", str(brut))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2) or 1), int(m.group(3) or 1))
    except ValueError:
        return None


def attribuer_pays(cfg: Config, df: pl.DataFrame) -> pl.DataFrame:
    """Remplace le pays de requete par le pays REEL, deduit des coordonnees.

    Les boites de requete debordent largement : la boite francaise ramene
    « Rampion Wind Farm » (britannique), « Parque Eolico Buniel » (espagnol) et
    « Windpark Gau-Bickelheim » (allemand). Anodin pour un simple libelle, mais
    ici le pays pilote le recalage ENTSO-E : un parc espagnol compte comme
    francais gonflerait la France de plusieurs gigawatts.

    Constate avant correction : 33 337 MW attribues a l'eolien francais, pour
    un parc reel d'environ 24 GW.
    """
    if df.height == 0:
        return df.with_columns(pl.lit(None, dtype=pl.String).alias("boite"))
    f = frontieres.charger(cfg)
    iso = frontieres.pays_de(f, df["lat"].to_list(), df["lon"].to_list())
    return df.with_columns(
        pl.col("pays").alias("boite"),
        pl.Series("pays", iso, dtype=pl.String),
    )


def _ecrire(cfg: Config, df: pl.DataFrame, source: str, fusionner: bool,
            pays: list[str] | None = None) -> pl.DataFrame:
    """Ecrit le parc en cache, en ne remplacant que ce qui a ete rappele.

    ``pays`` designe les BOITES rappelees, pas les pays reels. Sans lui, relancer un seul
    pays effacerait les douze autres — et comme chacun coute plusieurs minutes
    a un service public gratuit, la reprise partielle doit etre sure.
    """
    chemin = reference_path(cfg)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if fusionner and chemin.exists():
        ancien = pl.read_parquet(chemin)
        if pays:
            colonne = "boite" if "boite" in ancien.columns else "pays"
            garde = ~((pl.col("source") == source) & pl.col(colonne).is_in(pays))
        else:
            garde = pl.col("source") != source
        ancien = ancien.filter(garde)
        df = pl.concat([ancien, df], how="diagonal_relaxed")
    df = df.unique(subset=["source", "id"])
    tmp = chemin.parent / f"{chemin.name}.tmp"
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(chemin)
    log.info("parc ecrit : %s (%d actifs, %.0f MW)",
             chemin, df.height, df["puissance_mw"].sum())
    return df


# --------------------------------------------------------------------------
# Marktstammdatenregister
# --------------------------------------------------------------------------

_PAGE_MASTR = "https://www.marktstammdatenregister.de/MaStR/Datendownload"

# Champs retenus dans l'export XML. Les noms sont ceux du MaStR.
_CHAMPS_MASTR = {
    "EinheitMastrNummer": "id",
    "NameStromerzeugungseinheit": "nom",
    "Breitengrad": "lat",
    "Laengengrad": "lon",
    "Bruttoleistung": "puissance_kw",
    "Inbetriebnahmedatum": "mise_en_service",
    "EinheitBetriebsstatus": "statut",
}
# 35 = « en service ». Les unites planifiees ou demantelees ne produisent pas.
_EN_SERVICE = "35"


def url_mastr(stichtag: str | None = None) -> str:
    """URL de l'export MaStR a une date de reference (``AAAAMMJJ``).

    Sans argument, rend l'export le plus recent. Preferer une date de
    reference proche de la periode etudiee : le parc y est decrit tel qu'il
    etait, sans avoir a retrancher les mises en service posterieures.
    """
    r = requests.get(_PAGE_MASTR, headers={"User-Agent": osm.UA}, timeout=60)
    r.raise_for_status()
    liens = sorted(
        set(re.findall(r"https?://[^\s\"'<>]*Gesamtdatenexport_\d{8}[^\s\"'<>]*\.zip",
                       r.text))
    )
    if not liens:
        raise RuntimeError("aucun export MaStR trouve sur la page de telechargement")
    if stichtag:
        choix = [x for x in liens if f"_{stichtag}" in x]
        if not choix:
            dispo = sorted({re.search(r"_(\d{8})", x).group(1) for x in liens})
            raise ValueError(f"date de reference {stichtag} indisponible. Dates : {dispo}")
        return choix[0]
    return max(liens, key=lambda x: re.search(r"_(\d{8})", x).group(1))


# Nombre de connexions simultanees pour le telechargement de l'archive.
# Mesure : une seule connexion plafonne a 0,13 Mo/s, six montent a 0,52 —
# la limitation est donc par connexion, pas globale. Six reste modeste pour un
# service public, et ramene 2,5 Go de cinq heures a environ quatre-vingts
# minutes.
CONNEXIONS_MASTR = 4
TAILLE_PLAGE = 32 << 20

# Nombre de passes sur les plages manquantes. Une plage qui echoue ne doit pas
# emporter le telechargement entier : les morceaux deja obtenus restent sur
# disque, et une nouvelle passe ne reprend que ce qui manque. Constate : la
# passe 1 a echoue sur une plage apres 993 Mo obtenus, qui auraient ete perdus
# sans cette reprise.
PASSES_MASTR = 8


def _telecharger_par_plages(url: str, cible: Path,
                            connexions: int = CONNEXIONS_MASTR) -> None:
    """Telecharge un gros fichier par plages paralleles, avec REPRISE.

    Chaque plage est ecrite dans son propre fichier temporaire, puis les
    morceaux sont concatenes. Une plage deja complete n'est pas retelechargee :
    une coupure ne fait perdre que les plages en cours, et non les deux
    gigaoctets deja obtenus.
    """
    from concurrent.futures import ThreadPoolExecutor

    entetes = {"User-Agent": osm.UA}
    h = requests.head(url, headers=entetes, timeout=60, allow_redirects=True)
    h.raise_for_status()
    total = int(h.headers.get("content-length", 0))
    if not total or h.headers.get("accept-ranges") != "bytes":
        raise RuntimeError(
            "le serveur ne declare pas les plages : telechargement parallele "
            "impossible"
        )

    morceaux = cible.parent / f"{cible.name}.morceaux"
    morceaux.mkdir(parents=True, exist_ok=True)
    bornes = [(d, min(d + TAILLE_PLAGE, total) - 1)
              for d in range(0, total, TAILLE_PLAGE)]
    log.info("MaStR : %.2f Go en %d plages, %d connexions",
             total / 1e9, len(bornes), connexions)

    def complete(i: int, d: int, f: int) -> bool:
        part = morceaux / f"{i:05d}.bin"
        return part.exists() and part.stat().st_size == f - d + 1

    def une_plage(i_bornes) -> bool:
        """Rend True si la plage est sur disque a la fin. Ne leve jamais."""
        i, (d, f) = i_bornes
        part = morceaux / f"{i:05d}.bin"
        attendu = f - d + 1
        if complete(i, d, f):
            return True
        for essai in range(3):
            try:
                # stream=True : la plage est ecrite au fil de l'eau, jamais
                # gardee entiere en memoire. Sans cela, quatre connexions a
                # 32 Mo suffisaient a faire echouer les allocations du reste du
                # projet sur cette machine — et reduire la taille des plages
                # aurait invalide le gigaoctet deja telecharge.
                tmp = part.with_suffix(".part")
                with requests.get(
                    url, headers={**entetes, "Range": f"bytes={d}-{f}"},
                    timeout=600, stream=True,
                ) as r:
                    if r.status_code not in (200, 206):
                        log.debug("plage %d : HTTP %s", i, r.status_code)
                        raise OSError(f"HTTP {r.status_code}")
                    ecrit = 0
                    with tmp.open("wb") as sortie:
                        for bloc in r.iter_content(chunk_size=1 << 20):
                            sortie.write(bloc)
                            ecrit += len(bloc)
                if ecrit == attendu:
                    tmp.replace(part)
                    return True
                tmp.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001 - on reessaie a la passe suivante
                log.debug("plage %d : %s", i, type(exc).__name__)
            time.sleep(4 * (essai + 1))
        return False

    debut = time.time()
    for passe in range(PASSES_MASTR):
        restantes = [(i, b) for i, b in enumerate(bornes) if not complete(i, *b)]
        if not restantes:
            break
        log.info("passe %d : %d plages a obtenir (%.2f Go)",
                 passe + 1, len(restantes), len(restantes) * TAILLE_PLAGE / 1e9)
        with ThreadPoolExecutor(max_workers=connexions) as pool:
            list(pool.map(une_plage, restantes))
        faits = sum(TAILLE_PLAGE for i, b in enumerate(bornes) if complete(i, *b))
        ecoule = max(time.time() - debut, 1e-9)
        log.info("  %.2f / %.2f Go — %.2f Mo/s",
                 min(faits, total) / 1e9, total / 1e9, faits / 1e6 / ecoule)

    manquantes = [i for i, b in enumerate(bornes) if not complete(i, *b)]
    if manquantes:
        raise RuntimeError(
            f"{len(manquantes)} plages toujours manquantes apres "
            f"{PASSES_MASTR} passes. Les morceaux obtenus sont conserves : "
            "relancer la meme commande reprendra ou elle s'est arretee."
        )

    tmp = cible.with_suffix(".assemblage")
    with tmp.open("wb") as sortie:
        for i in range(len(bornes)):
            sortie.write((morceaux / f"{i:05d}.bin").read_bytes())
    tmp.replace(cible)
    for f in morceaux.iterdir():
        f.unlink()
    morceaux.rmdir()
    log.info("MaStR telecharge : %.2f Go en %.0f min",
             cible.stat().st_size / 1e9, (time.time() - debut) / 60)


def telecharger_mastr(
    cfg: Config,
    stichtag: str = "20250701",
    fusionner: bool = True,
    puissance_min_kw: float = 0.0,
) -> pl.DataFrame:
    """Telecharge l'export MaStR et en extrait l'eolien et le solaire.

    L'archive fait ~2,5 Go compresses et contient plusieurs dizaines de Go de
    XML. On ne lit que les membres utiles (``EinheitenWind``,
    ``EinheitenSolar_*``) et on les parcourt en flux : la memoire reste plate
    quel que soit le nombre d'unites, ce qui compte, l'Allemagne comptant
    plusieurs millions d'installations photovoltaiques.

    ``puissance_min_kw`` permet d'ecarter le photovoltaique diffus. Le laisser
    a zero garde tout : pour une carte agregee a 10 km, la somme des petites
    installations est justement ce qui distingue le MaStR des autres sources.
    """
    url = url_mastr(stichtag)
    archive = cfg.root / "data" / "raw" / "mastr" / url.rsplit("/", 1)[-1]
    archive.parent.mkdir(parents=True, exist_ok=True)

    if not archive.exists():
        _telecharger_par_plages(url, archive)
    log.info("archive : %s (%.2f Go)", archive.name, archive.stat().st_size / 1e9)

    lignes: list[dict] = []
    with zipfile.ZipFile(archive) as z:
        membres = [
            n for n in z.namelist()
            if re.match(r"EinheitenWind|EinheitenSolar", n, re.IGNORECASE)
        ]
        log.info("membres utiles : %s", ", ".join(membres))
        for membre in membres:
            filiere = "eolien" if "wind" in membre.lower() else "solaire"
            n = _lire_membre(z, membre, filiere, lignes, puissance_min_kw)
            log.info("  %s : %d unites retenues", membre, n)

    df = pl.DataFrame(lignes, schema=SCHEMA)
    return _ecrire(cfg, df, "mastr", fusionner)


def _lire_membre(z: zipfile.ZipFile, membre: str, filiere: str,
                 lignes: list[dict], puissance_min_kw: float) -> int:
    """Parcourt un XML en flux et empile les unites exploitables."""
    retenus = 0
    with z.open(membre) as flux:
        # iterparse + clear() : la memoire ne croit pas avec le fichier.
        for _, element in ElementTree.iterparse(flux, events=("end",)):
            if not element.tag.endswith("EinheitSolar") and not element.tag.endswith(
                "EinheitWind"
            ):
                continue
            champs = {
                _CHAMPS_MASTR[e.tag]: e.text
                for e in element
                if e.tag in _CHAMPS_MASTR
            }
            element.clear()
            if champs.get("statut") != _EN_SERVICE:
                continue
            try:
                lat = float(champs["lat"])
                lon = float(champs["lon"])
                p_kw = float(champs["puissance_kw"])
            except (KeyError, TypeError, ValueError):
                continue
            if p_kw < puissance_min_kw:
                continue
            lignes.append(
                {
                    "source": "mastr",
                    "id": champs.get("id") or f"mastr/{retenus}",
                    "filiere": filiere,
                    "nom": champs.get("nom"),
                    "lat": lat,
                    "lon": lon,
                    "puissance_mw": p_kw / 1000.0,
                    "mise_en_service": _date_mastr(champs.get("mise_en_service")),
                    "pays": "DE",
                }
            )
            retenus += 1
    return retenus


def _date_mastr(brut: str | None) -> date | None:
    if not brut:
        return None
    try:
        return date.fromisoformat(str(brut)[:10])
    except ValueError:
        return None


def charger(cfg: Config, au: date | None = None) -> pl.DataFrame:
    """Relit le parc en cache, eventuellement tel qu'il etait a une date.

    ``au`` retranche les unites mises en service APRES cette date. C'est ce
    qui permet d'utiliser un export posterieur a la periode etudiee sans
    surestimer le parc : les unites sans date connue sont conservees, faute de
    savoir, et cette approximation doit etre signalee sur la figure.
    """
    chemin = reference_path(cfg)
    if not chemin.exists():
        raise FileNotFoundError(
            f"Parc absent : {chemin}. Lancez d'abord "
            "`parc.telecharger_osm(cfg)` puis `parc.telecharger_mastr(cfg)`."
        )
    df = pl.read_parquet(chemin)
    if au is not None:
        df = df.filter(
            pl.col("mise_en_service").is_null() | (pl.col("mise_en_service") <= au)
        )
    return df

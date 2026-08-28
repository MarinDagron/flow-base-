"""Acces aux donnees pour l'exploration : catalogue, schema, chargement filtre.

Tout est en **Polars** : lecture, catalogue et sorties. Les fonctions rendent
des ``pl.DataFrame``. Pour la couche d'analyse, encore en pandas, convertir
explicitement par ``.to_pandas()`` a la frontiere.

Concu pour un notebook, mais volontairement place dans le paquet plutot que
recopie dans les cellules : la logique de lecture est ainsi testable, et le
notebook ne contient que de la presentation.

Deux principes gouvernent ce module.

1. **Ne jamais charger un dataset en entier sans le demander.**
   ``final_domain`` compte plus de 4 millions de lignes ; concatener
   tous ses fichiers epuise la memoire (constate : 1,5 Go pour une seule
   journee en pandas). Toutes les fonctions de chargement filtrent par date et
   acceptent une liste de colonnes, et ``schema()`` lit le schema sans lire
   une seule ligne de donnees.

2. **Decouvrir ce qui est sur le disque plutot que le supposer.**
   Aucune liste de datasets n'est ecrite en dur ici : le catalogue est
   construit en parcourant ``data/``. Un dataset ajoute plus tard apparait
   donc sans modifier ce fichier.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from fbpilot.config import Config

# Couches de donnees : "raw" est le depot fidele (un fichier par journee),
# "processed" la sortie de get_data/run.py (un fichier par lot temporel).
LAYERS = ("raw", "processed")

_RE_DAY = re.compile(r"(\d{4}-\d{2}-\d{2})\.parquet$")
_RE_BATCH = re.compile(r"batch_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.parquet$")


def layer_dir(cfg: Config, layer: str) -> Path:
    if layer not in LAYERS:
        raise ValueError(f"Couche inconnue : {layer!r}. Choix : {LAYERS}")
    return cfg.raw_dir if layer == "raw" else cfg.processed_dir


@dataclass(frozen=True)
class FileRef:
    """Un fichier Parquet et la periode qu'il couvre."""

    path: Path
    start: date
    end: date

    def overlaps(self, start: date | None, end: date | None) -> bool:
        if start is not None and self.end < start:
            return False
        if end is not None and self.start > end:
            return False
        return True


def _parse(path: Path) -> FileRef | None:
    """Deduit la periode couverte du NOM du fichier.

    C'est volontaire : lire la colonne de temps de chaque fichier pour savoir
    s'il faut le charger reviendrait a tout charger. Le nom porte
    l'information, on s'en sert.
    """
    if m := _RE_BATCH.search(path.name):
        return FileRef(path, date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2)))
    if m := _RE_DAY.search(path.name):
        d = date.fromisoformat(m.group(1))
        return FileRef(path, d, d)
    return None


def datasets(cfg: Config, layer: str = "raw") -> list[str]:
    """Datasets presents sur le disque dans cette couche, par ordre alphabetique."""
    base = layer_dir(cfg, layer)
    if not base.exists():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir() and any(d.rglob("*.parquet")))


def files_for(
    cfg: Config,
    dataset: str,
    layer: str = "raw",
    start: date | None = None,
    end: date | None = None,
) -> list[FileRef]:
    """Fichiers d'un dataset chevauchant [start, end], tries par date."""
    base = layer_dir(cfg, layer) / dataset
    if not base.exists():
        return []
    refs = [r for p in base.rglob("*.parquet") if (r := _parse(p)) is not None]
    return sorted((r for r in refs if r.overlaps(start, end)), key=lambda r: (r.start, r.path.name))


def _meta(ref: FileRef) -> tuple[int, int, int] | None:
    """(lignes, colonnes, octets) d'un fichier, sans lire les donnees.

    Renvoie ``None`` si le fichier est illisible. Cas concret : lire le
    catalogue pendant qu'une collecte tourne en arriere-plan tombait sur un
    fichier a moitie ecrit et faisait echouer toute la cellule. L'ecriture est
    desormais atomique cote ingestion, mais on reste tolerant ici -- un seul
    fichier abime ne doit jamais empecher d'inventorier les 5 000 autres.
    ``unreadable`` les recense.
    """
    try:
        md = pq.ParquetFile(ref.path).metadata
    except Exception:  # noqa: BLE001 - fichier tronque, corrompu, ou en cours d'ecriture
        return None
    return md.num_rows, md.num_columns, ref.path.stat().st_size


def unreadable(cfg: Config, layer: str = "raw", workers: int = 16) -> list[Path]:
    """Fichiers Parquet illisibles de cette couche. Vide = tout va bien."""
    refs = [r for ds in datasets(cfg, layer) for r in files_for(cfg, ds, layer)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_meta, refs))
    return [r.path for r, m in zip(refs, res, strict=True) if m is None]


def catalogue(cfg: Config, layer: str = "raw", workers: int = 16) -> pl.DataFrame:
    """Inventaire : un dataset par ligne, sans lire les donnees.

    Le nombre de lignes vient des metadonnees Parquet (``metadata.num_rows``),
    jamais d'un chargement : le cout ne depend pas de la taille des fichiers,
    seulement de leur NOMBRE.

    C'est justement pourquoi les lectures sont parallelisees : ouvrir un
    en-tete Parquet est une operation d'entree-sortie, et le dossier compte
    plusieurs milliers de fichiers une fois la collecte avancee (~4 000, soit
    une minute en sequentiel). Aucun etat n'est partage entre les taches, donc
    aucune precaution de thread-safety n'est requise ici -- a la difference du
    telechargement, ou les clients HTTP et le manifeste en demandent.
    """
    todo = [(ds, r) for ds in datasets(cfg, layer) for r in files_for(cfg, ds, layer)]
    if not todo:
        return pl.DataFrame(
            schema={
                "dataset": pl.String, "fichiers": pl.Int64, "debut": pl.Date,
                "fin": pl.Date, "lignes": pl.Int64, "colonnes": pl.Int64, "Mo": pl.Float64,
            }
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        metas = list(pool.map(_meta, [r for _, r in todo]))

    agg: dict[str, dict] = {}
    for (ds, ref), meta in zip(todo, metas, strict=True):
        if meta is None:      # fichier illisible : voir unreadable()
            continue
        n_rows, n_cols, size = meta
        a = agg.setdefault(
            ds,
            {"fichiers": 0, "debut": ref.start, "fin": ref.end,
             "lignes": 0, "colonnes": 0, "octets": 0},
        )
        a["fichiers"] += 1
        a["lignes"] += n_rows
        a["colonnes"] = max(a["colonnes"], n_cols)
        a["octets"] += size
        a["debut"] = min(a["debut"], ref.start)
        a["fin"] = max(a["fin"], ref.end)

    rows = [
        {
            "dataset": ds,
            "fichiers": a["fichiers"],
            "debut": a["debut"],
            "fin": a["fin"],
            "lignes": a["lignes"],
            "colonnes": a["colonnes"],
            "Mo": round(a["octets"] / 1e6, 1),
        }
        for ds, a in agg.items()
    ]
    return pl.DataFrame(rows).sort("lignes", descending=True)


def schema(cfg: Config, dataset: str, layer: str = "raw") -> pl.DataFrame:
    """Colonnes et types d'un dataset, SANS charger de donnees.

    On retient le fichier le plus RICHE en colonnes, pas le plus recent. Le
    schema n'est pas stable d'un fichier a l'autre : une reponse partielle ou
    une journee venue du miroir plutot que de l'API expose moins de colonnes.
    Prendre le plus recent revenait a decrire ``final_domain`` avec 22 colonnes
    au lieu de 70 — constate sur les donnees du projet. Voir
    ``schema_variants`` pour rendre cette dispersion visible.
    """
    refs = files_for(cfg, dataset, layer)
    if not refs:
        raise FileNotFoundError(f"Aucun fichier pour {dataset!r} dans la couche {layer!r}")
    sch = pq.ParquetFile(richest_file(cfg, dataset, layer).path).schema_arrow
    return pl.DataFrame({"colonne": sch.names, "type": [str(t) for t in sch.types]})


def richest_file(cfg: Config, dataset: str, layer: str = "raw") -> FileRef:
    """Fichier retenu comme reference de schema : celui qui a le plus de
    colonnes. Expose separement parce qu'un DataFrame Polars n'a pas de
    ``.attrs`` ou ranger cette information."""
    refs = files_for(cfg, dataset, layer)
    if not refs:
        raise FileNotFoundError(f"Aucun fichier pour {dataset!r} dans la couche {layer!r}")
    return max(refs, key=lambda r: pq.ParquetFile(r.path).metadata.num_columns)


def schema_variants(cfg: Config, dataset: str, layer: str = "raw") -> pl.DataFrame:
    """Regroupe les fichiers par schema : une ligne par forme rencontree.

    Plusieurs variantes signalent presque toujours un probleme a traiter avant
    toute analyse : melange API / miroir (nommages differents), reponse
    tronquee enregistree comme reussie, ou rupture de schema (passage au pas
    de 15 minutes, hubs virtuels de l'AHC).
    """
    groups: dict[tuple[str, ...], list[FileRef]] = {}
    for r in files_for(cfg, dataset, layer):
        key = tuple(pq.ParquetFile(r.path).schema_arrow.names)
        groups.setdefault(key, []).append(r)

    rows = []
    for key, refs in sorted(groups.items(), key=lambda kv: -len(kv[0])):
        rows.append(
            {
                "colonnes": len(key),
                "fichiers": len(refs),
                "debut": min(r.start for r in refs),
                "fin": max(r.end for r in refs),
                "lignes_totales": sum(pq.ParquetFile(r.path).metadata.num_rows for r in refs),
                "exemple": refs[0].path.name,
            }
        )
    return pl.DataFrame(rows)


def load(
    cfg: Config,
    dataset: str,
    layer: str = "raw",
    start: date | None = None,
    end: date | None = None,
    columns: list[str] | None = None,
    max_files: int | None = None,
) -> pl.DataFrame:
    """Charge un dataset, filtre par periode et par colonnes.

    ``columns`` est le levier principal contre la saturation memoire : sur
    ``final_domain``, ne demander que ``mtu``, ``cne_name`` et ``ram`` divise
    la consommation par un ordre de grandeur par rapport aux 70 colonnes.
    Les colonnes absentes du fichier sont ignorees silencieusement — le
    schema varie d'une source a l'autre.

    ``max_files`` borne le nombre de fichiers lus : utile pour degrossir un
    dataset volumineux sans attendre.
    """
    refs = files_for(cfg, dataset, layer, start, end)
    if not refs:
        raise FileNotFoundError(
            f"Aucun fichier pour {dataset!r} (couche={layer}, {start} -> {end})"
        )
    if max_files is not None:
        refs = refs[:max_files]

    frames = []
    for r in refs:
        cols = None
        if columns is not None:
            present = set(pq.ParquetFile(r.path).schema_arrow.names)
            cols = [c for c in columns if c in present]
            if not cols:
                continue
        frames.append(pl.read_parquet(r.path, columns=cols))
    if not frames:
        raise ValueError(f"Aucune des colonnes demandees n'existe dans {dataset!r}")
    # « diagonal_relaxed » : les fichiers d'un meme dataset n'ont pas tous le
    # meme schema (reponse tronquee, journee venue du miroir). Une
    # concatenation stricte echouerait sur ces melanges.
    return pl.concat(frames, how="diagonal_relaxed")


def coverage(cfg: Config, dataset: str, layer: str = "raw") -> pl.DataFrame:
    """Lignes par fichier, pour reperer les journees incompletes.

    Une chute brutale du nombre de lignes un jour donne signale presque
    toujours un telechargement partiel, pas un evenement de marche.
    """
    refs = files_for(cfg, dataset, layer)
    return pl.DataFrame(
        [
            {
                "debut": r.start,
                "fin": r.end,
                "lignes": pq.ParquetFile(r.path).metadata.num_rows,
                "fichier": r.path.name,
            }
            for r in refs
        ]
    )

"""Interface en ligne de commande.

    uv run fbpilot plan
    uv run fbpilot fetch
    uv run fbpilot status
    uv run fbpilot profile

IMPORTANT — jao-py parallelise sa pagination avec ``multiprocessing.Pool``.
Le point d'entree est protege par ``if __name__ == "__main__"`` en bas de ce
fichier, et l'installation en tant que script console fait de meme. N'appelez
pas ``ingest()`` depuis le corps d'un notebook sans precaution sous Windows ou
macOS.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from fbpilot.config import load_config
from fbpilot.ingest.entsoe_client import MissingApiKey
from fbpilot.ingest.manifest import Manifest
from fbpilot.ingest.run import (
    DATASETS,
    dataset_universe,
    enabled_datasets,
    entsoe_dataset_names,
    ingest,
    load_raw,
    raw_path,
)
from fbpilot.qa.profile import profile_dataset, to_markdown

app = typer.Typer(
    add_completion=False, help="Pilote d'ingestion des donnees flow-based JAO + ENTSO-E"
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)


@app.command()
def plan() -> None:
    """Affiche ce qui serait telecharge, sans rien telecharger."""
    cfg = load_config()
    days = cfg.all_days()
    datasets = enabled_datasets(cfg)
    manifest = Manifest(cfg.manifest_path)

    todo = sum(
        1 for d in days for ds in datasets if not manifest.is_done(d.strftime("%Y-%m-%d"), ds)
    )

    jao_ds = [d for d in datasets if not d.startswith("entsoe_")]
    entsoe_ds = entsoe_dataset_names(cfg)

    table = Table(title="Plan d'ingestion", show_header=False)
    table.add_row("Region JAO", cfg.region)
    table.add_row("Mois pilote", f"{cfg.pilot_start} -> {cfg.pilot_end}")
    table.add_row("Sondes", ", ".join(str(d) for d in cfg.probes) or "aucune")
    table.add_row("Journees", str(len(days)))
    table.add_row("Datasets JAO", ", ".join(jao_ds) or "aucun")
    table.add_row("Source du domaine", cfg.domain_source)
    table.add_row(
        "Zones ENTSO-E",
        ", ".join(cfg.entsoe_zones) if cfg.entsoe_enabled else "desactive ([entsoe].enabled)",
    )
    table.add_row("Datasets ENTSO-E", str(len(entsoe_ds)))
    table.add_row("Taches restantes", f"{todo} / {len(days) * len(datasets)}")
    console.print(table)

    if cfg.domain_source in {"api", "mirror_then_api"}:
        console.print(
            "\n[yellow]Note[/yellow] : en repli sur l'API, le domaine final est "
            "interroge [bold]une requete par heure[/bold] avec pagination interne. "
            "Comptez large sur la duree du premier passage."
        )

    if entsoe_ds and not os.environ.get("ENTSOE_API_KEY", "").strip():
        console.print(
            "\n[red]Attention[/red] : des datasets ENTSO-E sont actives mais "
            "[bold]ENTSOE_API_KEY[/bold] est absente. Renseignez-la dans [bold].env[/bold] "
            "avant de lancer [bold]fetch[/bold], sinon la premiere requete ENTSO-E echouera."
        )


@app.command()
def fetch(
    days: str = typer.Option(
        "", "--days", help="Jours precis, separes par des virgules (YYYY-MM-DD)"
    ),
    datasets: str = typer.Option(
        "",
        "--datasets",
        help=(
            f"Sous-ensemble parmi : {', '.join(DATASETS)}, "
            "entsoe_prices__<zone>, entsoe_load__<zone>, entsoe_generation__<zone> "
            "(voir `fbpilot plan` pour la liste complete selon config.toml)"
        ),
    ),
    force: bool = typer.Option(False, "--force", help="Retelecharge meme si deja present"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Telecharge et depose en couche brute (idempotent)."""
    _setup_logging(verbose)
    cfg = load_config()

    day_list = None
    if days:
        day_list = [pd.Timestamp(d.strip(), tz=cfg.market_tz) for d in days.split(",")]
    ds_list = [d.strip() for d in datasets.split(",")] if datasets else None
    if ds_list:
        unknown = set(ds_list) - set(dataset_universe(cfg))
        if unknown:
            raise typer.BadParameter(f"Dataset(s) inconnu(s) : {sorted(unknown)}")

    try:
        manifest = ingest(cfg, days=day_list, datasets=ds_list, force=force)
    except MissingApiKey as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    console.print("\n[bold]Resume[/bold]")
    table = Table()
    table.add_column("dataset")
    for status in ("ok", "empty", "error"):
        table.add_column(status, justify="right")
    for dataset, counts in sorted(manifest.summary().items()):
        table.add_row(
            dataset,
            str(counts.get("ok", 0)),
            str(counts.get("empty", 0)),
            str(counts.get("error", 0)),
        )
    console.print(table)

    failures = manifest.failures()
    if failures:
        console.print(
            f"\n[red]{len(failures)} echec(s).[/red] Relancez la commande : "
            "les journees deja reussies seront ignorees."
        )
        for entry in failures[:5]:
            console.print(f"  {entry.day} · {entry.dataset} · {entry.error[:100]}")


@app.command()
def status() -> None:
    """Etat du manifeste : ce qui est fait, vide, ou en echec."""
    cfg = load_config()
    manifest = Manifest(cfg.manifest_path)
    summary = manifest.summary()
    if not summary:
        console.print("Manifeste vide — lancez [bold]fetch[/bold].")
        raise typer.Exit()

    table = Table(title="Etat de l'ingestion")
    table.add_column("dataset")
    for col in ("ok", "empty", "error"):
        table.add_column(col, justify="right")
    for dataset, counts in sorted(summary.items()):
        table.add_row(
            dataset,
            str(counts.get("ok", 0)),
            str(counts.get("empty", 0)),
            str(counts.get("error", 0)),
        )
    console.print(table)

    for entry in manifest.failures():
        console.print(f"[red]echec[/red] {entry.day} · {entry.dataset} · {entry.error[:120]}")


@app.command()
def profile(
    out: Path = typer.Option(
        Path("reports/01_dictionnaire_donnees.md"), "--out", help="Fichier Markdown de sortie"
    ),
) -> None:
    """Produit le dictionnaire de donnees a partir de la couche brute."""
    cfg = load_config()
    profiles = []
    for dataset in DATASETS:
        try:
            df = load_raw(cfg, dataset)
        except FileNotFoundError:
            console.print(f"[dim]{dataset} : absent, ignore[/dim]")
            continue
        console.print(f"Profilage de [bold]{dataset}[/bold] ({len(df):,} lignes)".replace(",", " "))
        profiles.append(profile_dataset(df, dataset, market_tz=cfg.market_tz))

    if not profiles:
        console.print("[red]Aucune donnee brute trouvee.[/red] Lancez d'abord [bold]fetch[/bold].")
        raise typer.Exit(code=1)

    target = cfg.root / out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(to_markdown(profiles), encoding="utf-8")
    console.print(f"\n[green]Ecrit[/green] {target.relative_to(cfg.root)}")
    console.print("Relisez-le et remplissez la colonne [bold]signification[/bold].")


@app.command()
def analyze(
    out: Path = typer.Option(Path("reports"), "--out", help="Dossier de sortie"),
    eps: float = typer.Option(
        0.01, "--eps", help="Seuil de prix ombre (€/MWh) au-dela duquel une contrainte est active"
    ),
    top_n: int = typer.Option(20, "--top", help="Taille du palmares"),
) -> None:
    """Etape 2 : analyses A1, A3, A5 et diagnostic d'identite."""
    from fbpilot.analysis.report import run_analysis
    from fbpilot.normalize.schema import normalize_domain

    cfg = load_config()

    try:
        shadow = normalize_domain(load_raw(cfg, "shadow_prices"), market_tz=cfg.market_tz)
    except FileNotFoundError:
        console.print(
            "[red]Dataset shadow_prices absent.[/red] C'est le socle de l'analyse : "
            "lancez [bold]fbpilot fetch --datasets shadow_prices[/bold]."
        )
        raise typer.Exit(code=1) from None

    try:
        domain = normalize_domain(load_raw(cfg, "final_domain"), market_tz=cfg.market_tz)
    except FileNotFoundError:
        console.print("[dim]final_domain absent : la section A5 sera ignoree.[/dim]")
        domain = None

    console.print(f"shadow_prices : {len(shadow):,} lignes".replace(",", " "))
    if domain is not None:
        console.print(f"final_domain  : {len(domain):,} lignes".replace(",", " "))

    target = cfg.root / out
    run_analysis(shadow, domain, out_dir=target, eps=eps, top_n=top_n)
    md = (target / "02_analyses_pilote.md").relative_to(cfg.root)
    console.print(f"\n[green]Ecrit[/green] {md}")
    console.print(f"[green]Figures[/green] {(target / 'figures').relative_to(cfg.root)}/")


@app.command()
def peek(
    dataset: str = typer.Argument(
        ...,
        help=(
            f"Un parmi : {', '.join(DATASETS)}, "
            "ou entsoe_<indicateur>__<zone> (voir `fbpilot plan`)"
        ),
    ),
    day: str = typer.Option("", "--day", help="YYYY-MM-DD ; par defaut, le premier disponible"),
    rows: int = typer.Option(10, "--rows"),
) -> None:
    """Coup d'oeil rapide sur un extrait brut."""
    cfg = load_config()
    if day:
        path = raw_path(cfg, dataset, pd.Timestamp(day, tz=cfg.market_tz))
        if not path.exists():
            console.print(f"[red]Absent :[/red] {path}")
            raise typer.Exit(code=1)
        df = pd.read_parquet(path)
    else:
        df = load_raw(cfg, dataset)

    console.print(
        f"[bold]{dataset}[/bold] — {len(df):,} lignes, {df.shape[1]} colonnes".replace(",", " ")
    )
    console.print(list(df.columns))
    console.print(df.head(rows).to_string())


@app.command()
def dashboard(
    port: int = typer.Option(8501, "--port", help="Port du serveur Streamlit"),
) -> None:
    """Lance le tableau de bord Streamlit (squelette, cf. src/fbpilot/dashboard/)."""
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    console.print(f"[bold]Tableau de bord[/bold] sur http://localhost:{port}")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)],
        check=False,
    )


if __name__ == "__main__":
    app()

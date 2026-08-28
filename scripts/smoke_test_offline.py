"""Verification bout-en-bout SANS reseau.

Injecte des extraits synthetiques dans data/raw comme si l'ingestion avait
tourne, puis deroule tout l'aval : relecture, normalisation, profilage, ecriture
du dictionnaire de donnees.

Sert a deux choses :
  - valider le pipeline avant d'avoir un acces reseau qui fonctionne,
  - reproduire un bug sans redemander des donnees a JAO.

    uv run python scripts/smoke_test_offline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from make_fixtures import api_style, dst_day, mirror_style  # noqa: E402

from fbpilot.config import load_config  # noqa: E402
from fbpilot.ingest.manifest import Entry, Manifest  # noqa: E402
from fbpilot.ingest.run import _write, load_raw, raw_path  # noqa: E402
from fbpilot.normalize.schema import normalize_domain, validate_cnec_key  # noqa: E402
from fbpilot.qa.profile import profile_dataset, to_markdown  # noqa: E402


def main() -> int:
    cfg = load_config()
    cfg.ensure_dirs()
    manifest = Manifest(cfg.manifest_path)

    print("1. Injection d'extraits synthetiques")
    cas = [
        ("2025-05-14", api_style("2025-05-14"), "api"),
        ("2025-05-15", mirror_style("2025-05-15"), "mirror"),  # schema different !
        ("2025-10-26", dst_day("2025-10-26"), "api"),  # journee de 25 heures
    ]
    for day_str, df, source in cas:
        day = pd.Timestamp(day_str, tz=cfg.market_tz)
        path = raw_path(cfg, "final_domain", day)
        rows = _write(df, path, source)
        manifest.append(
            Entry(
                day=day_str,
                dataset="final_domain",
                status="ok",
                source=source,
                rows=rows,
                path=str(path.relative_to(cfg.root)),
            )
        )
        print(f"   {day_str}  {source:7s}  {rows:5d} lignes  ->  {path.name}")

    print("\n2. Relecture de la couche brute")
    raw = load_raw(cfg, "final_domain")
    print(f"   {len(raw)} lignes, {raw.shape[1]} colonnes")
    print(f"   sources presentes : {sorted(raw['_source'].unique())}")

    print("\n3. Normalisation (les deux schemas doivent converger)")
    out = normalize_domain(raw)
    manquantes = [c for c in ("mtu_utc", "business_day", "cnec_key", "ram") if c not in out]
    if manquantes:
        print(f"   ECHEC : colonnes manquantes {manquantes}")
        return 1
    vides = out[["ram", "fmax", "amr"]].isna().mean()
    print(
        f"   taux de vide  ram={vides['ram']:.1%}  fmax={vides['fmax']:.1%}  amr={vides['amr']:.1%}"
    )
    if vides.max() > 0.01:
        print("   ECHEC : les deux schemas n'ont pas fusionne (colonnes a moitie vides)")
        return 1
    print("   OK : aucune colonne a moitie vide")

    print("\n4. Controle de la cle CNEC")
    for k, v in validate_cnec_key(out).items():
        if k != "duplicate_examples":
            print(f"   {k:42s} {v}")

    print("\n5. Journee de changement d'heure")
    n = out[out["business_day"] == "2025-10-26"]["mtu_utc"].nunique()
    print(f"   2025-10-26 : {n} MTU distincts {'(OK, 25 attendus)' if n == 25 else '(PROBLEME)'}")
    if n != 25:
        return 1

    print("\n6. Dictionnaire de donnees")
    md = to_markdown([profile_dataset(raw, "final_domain", market_tz=cfg.market_tz)])
    target = cfg.root / "reports" / "00_smoke_test.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(md, encoding="utf-8")
    print(f"   ecrit {target.relative_to(cfg.root)} ({len(md.splitlines())} lignes)")

    print("\nPipeline valide de bout en bout (hors reseau).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

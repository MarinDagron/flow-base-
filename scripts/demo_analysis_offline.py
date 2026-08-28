"""Deroule toute la chaine d'analyse sur un mois synthetique.

    uv run python scripts/demo_analysis_offline.py

Aucun reseau requis. Sert a valider les modules d'analyse et a voir a quoi
ressemblera le rapport, avant d'avoir les vraies donnees.

ATTENTION : les chiffres produits sont SYNTHETIQUES. Ils n'ont aucune valeur
descriptive du marche europeen. Le rapport genere est ecrit dans
``reports/_demo_synthetique/`` pour ne pas etre confondu avec le vrai.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from synthetic_month import synthetic_month  # noqa: E402

from fbpilot.analysis.report import run_analysis  # noqa: E402
from fbpilot.normalize.schema import (  # noqa: E402
    build_cnec_key,
    build_element_key,
    build_ptdf_signature,
)


def main() -> int:
    print("1. Generation d'un mois synthetique")
    shadow, domain = synthetic_month(start="2025-05-01", days=31, n_elements=420)
    print(f"   shadow_prices : {len(shadow):,} lignes".replace(",", " "))
    print(f"   final_domain  : {len(domain):,} lignes".replace(",", " "))

    print("\n2. Application des cles d'identite")
    shadow = build_element_key(build_cnec_key(shadow))
    domain = build_ptdf_signature(build_element_key(build_cnec_key(domain)))
    print(f"   cles CNEC (shadow)       : {shadow['cnec_key'].nunique()}")
    print(f"   cles OUVRAGE (shadow)    : {shadow['element_key'].nunique()}")
    print(f"   cles distinctes (domain) : {domain['cnec_key'].nunique()}")
    print(f"   signatures PTDF          : {domain['ptdf_signature'].nunique()}")
    print(f"   ouvrages reels (verite)  : {domain['_element_id_verite'].nunique()}")

    print("\n3. Analyses et rapport")
    out = ROOT / "reports" / "_demo_synthetique"
    report = run_analysis(shadow, domain, out_dir=out, top_n=15)

    figures = sorted((out / "figures").glob("*.png"))
    print(f"   rapport : {(out / '02_analyses_pilote.md').relative_to(ROOT)} "
          f"({len(report.splitlines())} lignes)")
    for f in figures:
        print(f"   figure  : {f.relative_to(ROOT)}")

    print("\nChaine d'analyse validee (donnees synthetiques).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

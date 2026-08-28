"""Tests de la geographie du tableau de bord : coordonnees, adjacence, et la
remise en forme large -> longue des flux transfrontaliers.

Aucun de ces tests ne touche Streamlit ni le reseau.
"""

from __future__ import annotations

import pandas as pd

from fbpilot.dashboard.geo import (
    ADJACENT_PAIRS,
    ZONE_COORDS,
    adjacent_pairs,
    crossborder_long,
    zone_coords,
)


class TestCoordsEtAdjacence:
    def test_toutes_les_paires_ont_des_coordonnees(self):
        """Une arete vers une zone sans coordonnees ne se dessinerait pas :
        autant le savoir a la relecture plutot qu'a l'ecran."""
        for a, b in ADJACENT_PAIRS:
            assert a in ZONE_COORDS, f"{a} n'a pas de coordonnees"
            assert b in ZONE_COORDS, f"{b} n'a pas de coordonnees"

    def test_zone_coords_insensible_a_la_casse(self):
        assert zone_coords("de_lu") == zone_coords("DE_LU")

    def test_zone_inconnue_renvoie_none(self):
        assert zone_coords("XX") is None

    def test_adjacent_pairs_filtre_sur_le_perimetre_demande(self):
        pairs = adjacent_pairs(["FR", "BE"])
        assert pairs == [("FR", "BE")]

    def test_adjacent_pairs_perimetre_cwe_par_defaut(self):
        """Les 5 zones par defaut de config.toml donnent les 6 interconnexions
        CWE reelles -- pas plus, pas moins."""
        pairs = adjacent_pairs(["DE_LU", "FR", "BE", "NL", "AT"])
        assert len(pairs) == 6


class TestCrossborderLong:
    def test_melt_vers_le_format_long(self):
        wide = pd.DataFrame(
            {
                "mtu_local": pd.to_datetime(["2025-05-14 00:00", "2025-05-14 01:00"]),
                "FR": [100.0, 120.0],
                "BE": [50.0, 60.0],
                "sum": [150.0, 180.0],
                "zone": ["DE_LU", "DE_LU"],
                "_source": ["api", "api"],
                "_fetched_at": ["x", "x"],
            }
        )
        long = crossborder_long(wide, "DE_LU")

        assert set(long["to_zone"]) == {"FR", "BE"}
        assert "sum" not in set(long["to_zone"])
        assert (long["from_zone"] == "DE_LU").all()
        assert len(long) == 4  # 2 MTU x 2 voisins

    def test_valeurs_non_numeriques_deviennent_nan_pas_une_exception(self):
        wide = pd.DataFrame(
            {"mtu_local": pd.to_datetime(["2025-05-14 00:00"]), "FR": ["pas un nombre"]}
        )
        long = crossborder_long(wide, "DE_LU")
        assert long["flow_mw"].isna().all()

"""Tests de la couche d'ingestion : nommage des datasets, frontieres de journee.

Aucun de ces tests ne touche le reseau : ``EntsoeSource``/``JaoSource`` ne sont
jamais instancies, seules des fonctions pures et le chargement de
``config.toml`` sont exerces.
"""

from __future__ import annotations

import pandas as pd

from fbpilot.config import load_config
from fbpilot.ingest._time import day_bounds
from fbpilot.ingest.run import (
    dataset_universe,
    entsoe_dataset_name,
    entsoe_dataset_names,
    is_entsoe_dataset,
    parse_entsoe_dataset_name,
)


class TestNommageDatasetsEntsoe:
    def test_aller_retour(self):
        """Le code de zone contient lui-meme un underscore : le separateur
        double doit rester analysable sans ambiguite."""
        name = entsoe_dataset_name("prices", "DE_LU")
        assert name == "entsoe_prices__de_lu"
        kind, zone = parse_entsoe_dataset_name(name)
        assert (kind, zone) == ("prices", "DE_LU")

    def test_reconnait_les_datasets_entsoe(self):
        assert is_entsoe_dataset("entsoe_prices__de_lu")
        assert not is_entsoe_dataset("shadow_prices")
        assert not is_entsoe_dataset("final_domain")

    def test_zone_a_underscore_ne_casse_pas_le_partitionnement(self):
        for zone in ("DE_LU", "FR", "AT"):
            for kind in ("prices", "load", "generation"):
                k, z = parse_entsoe_dataset_name(entsoe_dataset_name(kind, zone))
                assert (k, z) == (kind, zone)


class TestConfigEntsoe:
    def test_config_toml_expose_la_section_entsoe(self):
        """Le pilote embarque sa propre config.toml : ce test protege contre
        une regression de schema (cle renommee, section supprimee)."""
        cfg = load_config()
        assert cfg.entsoe_enabled is True
        assert "DE_LU" in cfg.entsoe_zones

    def test_entsoe_dataset_names_respecte_les_indicateurs_actives(self):
        cfg = load_config()
        names = entsoe_dataset_names(cfg)
        for zone in cfg.entsoe_zones:
            assert entsoe_dataset_name("prices", zone) in names

    def test_dataset_universe_contient_jao_et_entsoe(self):
        cfg = load_config()
        universe = dataset_universe(cfg)
        assert "shadow_prices" in universe
        assert any(is_entsoe_dataset(d) for d in universe)


class TestDayBounds:
    """Meme frontiere de journee que JAO -- voir jao_client.mtus_of_day."""

    def test_journee_ordinaire(self):
        day = pd.Timestamp("2025-05-14", tz="Europe/Amsterdam")
        start, end = day_bounds(day)
        assert (end - start) == pd.Timedelta(hours=24)

    def test_journee_a_23h_mars(self):
        day = pd.Timestamp("2025-03-30", tz="Europe/Amsterdam")
        start, end = day_bounds(day)
        assert (end - start) == pd.Timedelta(hours=23)

    def test_journee_a_25h_octobre(self):
        day = pd.Timestamp("2025-10-26", tz="Europe/Amsterdam")
        start, end = day_bounds(day)
        assert (end - start) == pd.Timedelta(hours=25)

    def test_bornes_semi_ouvertes(self):
        """end appartient au jour SUIVANT, jamais au jour courant."""
        day = pd.Timestamp("2025-05-14", tz="Europe/Amsterdam")
        _, end = day_bounds(day)
        assert end.strftime("%Y-%m-%d") == "2025-05-15"

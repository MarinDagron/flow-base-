"""Tests de fbpilot.explore : decoupage des noms de fichiers et selection.

Tout se joue sur un faux arbre de fichiers ecrit dans tmp_path : aucun acces
reseau, et aucune dependance aux donnees reellement collectees.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from fbpilot import explore as ex
from fbpilot.config import load_config


@pytest.fixture
def faux_projet(tmp_path):
    """Arbre minimal : un dataset par couche, aux deux conventions de nommage."""
    cfg = replace(load_config(), raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed")

    # raw : un fichier par journee
    d = cfg.raw_dir / "shadow_prices" / "month=2025-05"
    d.mkdir(parents=True)
    for jour in ("2025-05-01", "2025-05-02", "2025-05-14"):
        pd.DataFrame({"mtu": [f"{jour}T00:00:00Z"], "shadow_price": [42.0]}).to_parquet(
            d / f"{jour}.parquet", index=False
        )

    # processed : un fichier par lot temporel
    d2 = cfg.processed_dir / "shadow_prices"
    d2.mkdir(parents=True)
    pd.DataFrame({"mtu": ["2025-05-01T00:00:00Z"], "shadow_price": [42.0]}).to_parquet(
        d2 / "batch_2025-05-01_2025-05-07.parquet", index=False
    )
    return cfg


class TestDecoupageDesNoms:
    def test_les_deux_conventions_sont_reconnues(self, faux_projet):
        raw = ex.files_for(faux_projet, "shadow_prices", "raw")
        assert len(raw) == 3
        assert raw[0].start == raw[0].end == date(2025, 5, 1)  # journee : debut == fin

        proc = ex.files_for(faux_projet, "shadow_prices", "processed")
        assert len(proc) == 1
        assert (proc[0].start, proc[0].end) == (date(2025, 5, 1), date(2025, 5, 7))

    def test_couche_inconnue_echoue_clairement(self, faux_projet):
        with pytest.raises(ValueError, match="Couche inconnue"):
            ex.files_for(faux_projet, "shadow_prices", "inexistante")


class TestFiltrageParDate:
    """Le filtrage se fait sur le NOM du fichier : lire la colonne de temps de
    chaque fichier pour decider s'il faut le charger reviendrait a tout
    charger, ce que ce module existe precisement pour eviter."""

    def test_borne_haute(self, faux_projet):
        refs = ex.files_for(faux_projet, "shadow_prices", "raw", end=date(2025, 5, 2))
        assert [r.start.isoformat() for r in refs] == ["2025-05-01", "2025-05-02"]

    def test_borne_basse(self, faux_projet):
        refs = ex.files_for(faux_projet, "shadow_prices", "raw", start=date(2025, 5, 14))
        assert len(refs) == 1

    def test_lot_a_cheval_est_retenu(self, faux_projet):
        """Un lot du 1er au 7 doit sortir si l'on demande le 3, alors qu'aucune
        de ses deux bornes ne tombe dans l'intervalle demande."""
        refs = ex.files_for(
            faux_projet, "shadow_prices", "processed",
            start=date(2025, 5, 3), end=date(2025, 5, 3),
        )
        assert len(refs) == 1

    def test_periode_hors_perimetre_ne_renvoie_rien(self, faux_projet):
        assert ex.files_for(faux_projet, "shadow_prices", "raw", start=date(2026, 1, 1)) == []


class TestChargement:
    def test_colonnes_restreintes(self, faux_projet):
        df = ex.load(faux_projet, "shadow_prices", "raw", columns=["shadow_price"])
        assert list(df.columns) == ["shadow_price"]

    def test_colonne_absente_ignoree_sans_planter(self, faux_projet):
        """Le schema varie d'une source a l'autre : demander une colonne qui
        n'existe pas ne doit pas faire echouer le chargement."""
        df = ex.load(faux_projet, "shadow_prices", "raw", columns=["shadow_price", "inexistante"])
        assert list(df.columns) == ["shadow_price"]

    def test_max_files_borne_la_lecture(self, faux_projet):
        assert len(ex.load(faux_projet, "shadow_prices", "raw", max_files=1)) == 1

    def test_dataset_absent_echoue_clairement(self, faux_projet):
        with pytest.raises(FileNotFoundError, match="Aucun fichier"):
            ex.load(faux_projet, "dataset_inexistant", "raw")


class TestSchema:
    def test_schema_retient_le_fichier_le_plus_riche(self, tmp_path):
        """Regression : prendre le fichier le plus RECENT decrivait
        final_domain avec 22 colonnes au lieu de 70, parce que les dernieres
        journees collectees etaient des reponses tronquees."""
        cfg = replace(load_config(), raw_dir=tmp_path)
        d = cfg.raw_dir / "ds" / "month=2025-05"
        d.mkdir(parents=True)
        riche = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        riche.to_parquet(d / "2025-05-01.parquet", index=False)
        # plus recent, mais tronque : ne doit PAS faire autorite
        pd.DataFrame({"a": [1]}).to_parquet(d / "2025-05-02.parquet", index=False)

        sch = ex.schema(cfg, "ds", "raw")
        assert sch["colonne"].to_list() == ["a", "b", "c"]
        # Un DataFrame Polars n'a pas de .attrs : le fichier de reference est
        # expose par une fonction dediee.
        assert ex.richest_file(cfg, "ds", "raw").path.name == "2025-05-01.parquet"

    def test_variantes_de_schema_detectees(self, tmp_path):
        cfg = replace(load_config(), raw_dir=tmp_path)
        d = cfg.raw_dir / "ds" / "month=2025-05"
        d.mkdir(parents=True)
        pd.DataFrame({"a": [1], "b": [2]}).to_parquet(d / "2025-05-01.parquet", index=False)
        pd.DataFrame({"a": [1]}).to_parquet(d / "2025-05-02.parquet", index=False)

        v = ex.schema_variants(cfg, "ds", "raw")
        assert v.height == 2
        assert v["colonnes"].to_list() == [2, 1]  # trie du plus riche au plus pauvre


def test_catalogue_ne_liste_que_les_datasets_peuples(faux_projet):
    (faux_projet.raw_dir / "dataset_vide").mkdir(parents=True)
    assert "dataset_vide" not in ex.datasets(faux_projet, "raw")
    assert "shadow_prices" in ex.datasets(faux_projet, "raw")

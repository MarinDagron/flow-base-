"""Tests de get_data/run.py : uniquement la logique pure (decoupage en
batches, selection de datasets). Rien ici ne touche JAO, ENTSO-E ni le
disque -- ``run_fetch_batch``/``run_process_batch`` ne sont pas exerces,
c'est le rappel explicite du module que le script est lance a la main.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "get_data"))

from run import CNEC_SHAPED, make_batches, select_datasets  # noqa: E402

from fbpilot.config import load_config
from fbpilot.ingest.run import JAO_DATASETS


class TestMakeBatches:
    def test_periode_plus_courte_que_le_batch(self):
        batches = make_batches(date(2025, 5, 1), date(2025, 5, 3), batch_days=7)
        assert batches == [(date(2025, 5, 1), date(2025, 5, 3))]

    def test_decoupage_exact(self):
        batches = make_batches(date(2025, 5, 1), date(2025, 5, 14), batch_days=7)
        assert batches == [
            (date(2025, 5, 1), date(2025, 5, 7)),
            (date(2025, 5, 8), date(2025, 5, 14)),
        ]

    def test_dernier_batch_plus_court_ne_deborde_pas(self):
        batches = make_batches(date(2025, 5, 1), date(2025, 5, 10), batch_days=7)
        assert batches[-1] == (date(2025, 5, 8), date(2025, 5, 10))
        assert batches[-1][1] == date(2025, 5, 10)  # jamais au-dela de end

    def test_un_seul_jour(self):
        assert make_batches(date(2025, 5, 14), date(2025, 5, 14), batch_days=7) == [
            (date(2025, 5, 14), date(2025, 5, 14))
        ]

    def test_batch_days_invalide(self):
        import pytest

        with pytest.raises(ValueError, match="batch_days"):
            make_batches(date(2025, 5, 1), date(2025, 5, 2), batch_days=0)


class TestSelectDatasets:
    def test_source_jao_ignore_entsoe(self):
        cfg = load_config()
        datasets = select_datasets(cfg, "jao", "")
        assert "shadow_prices" in datasets
        assert all(not d.startswith("entsoe_") for d in datasets)

    def test_source_entsoe_ignore_jao(self):
        cfg = load_config()
        datasets = select_datasets(cfg, "entsoe", "")
        assert all(d.startswith("entsoe_") for d in datasets)

    def test_restriction_par_datasets(self):
        cfg = load_config()
        datasets = select_datasets(cfg, "jao", "shadow_prices, final_domain")
        assert datasets == ["shadow_prices", "final_domain"]

    def test_dataset_inconnu_echoue_clairement(self):
        import pytest

        cfg = load_config()
        with pytest.raises(SystemExit, match="inconnu"):
            select_datasets(cfg, "jao", "ce_dataset_n_existe_pas")


class TestFormeDesDatasets:
    """Regression : tous les datasets JAO ne se normalisent pas pareil.

    Rencontre en executant le script : ``normalize_domain`` a ete applique a
    ``net_positions``, qui est LARGE (une ligne par MTU, une colonne par
    zone). Le snake_case a transforme les codes de zone en capitales -- "ALBE"
    est devenu "a_l_b_e" -- puis la construction de la cle CNEC a echoue,
    faute de colonnes CNEC. Ces noms de colonnes sont pourtant la donnee.
    """

    def test_seuls_shadow_prices_et_final_domain_sont_cnec(self):
        assert CNEC_SHAPED == {"shadow_prices", "final_domain"}

    def test_les_datasets_larges_sont_exclus_de_la_normalisation_cnec(self):
        larges = {"net_positions", "maxbex", "minmax_np", "lta"}
        assert larges.isdisjoint(CNEC_SHAPED)

    def test_cnec_shaped_est_un_sous_ensemble_des_datasets_jao(self):
        """Un renommage cote fbpilot ne doit pas laisser CNEC_SHAPED pointer
        dans le vide en silence."""
        assert CNEC_SHAPED <= set(JAO_DATASETS)

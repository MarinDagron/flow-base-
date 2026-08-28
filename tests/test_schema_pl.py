"""Equivalence pandas / Polars de la normalisation.

Le portage Polars n'a d'interet que s'il produit EXACTEMENT les memes cles :
changer de valeur de hachage invaliderait toute analyse deja produite. Ces
tests comparent donc les deux implementations sortie par sortie, sur les
memes fixtures que ``test_schema.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from make_fixtures import api_style, mirror_style  # noqa: E402

from fbpilot.normalize import schema as pds  # noqa: E402
from fbpilot.normalize import schema_pl as pls  # noqa: E402


def _cmp(a_pd: pd.DataFrame, b_pl: pl.DataFrame, colonnes: list[str]) -> None:
    """Compare colonne par colonne, en texte pour ignorer les differences de
    dtype entre les deux moteurs."""
    b = b_pl.to_pandas()
    assert len(a_pd) == len(b), "nombre de lignes different"
    for c in colonnes:
        gauche = a_pd[c].astype(str).tolist()
        droite = b[c].astype(str).tolist()
        assert gauche == droite, f"divergence sur {c}"


class TestNormalisationDesLibelles:
    """La normalisation Unicode est le point le plus delicat du portage :
    Polars n'a pas d'equivalent direct de unicodedata.combining, on passe par
    NFKD puis une expression reguliere sur la plage des diacritiques."""

    @pytest.mark.parametrize(
        "libelle",
        [
            "Ligné Müller",
            "LIGNE_MULLER",
            "Line_AVELIN-MASTAING_380",
            "line avelin - mastaing 380",
            "St. Peter 2 - Weibern 203A ",
            "L 400kV N0 2 CREYS-ST-VULBAS-OUEST",
            "",
            "   ",
            "___",
            "é",
            None,
        ],
    )
    def test_identique_a_la_reference_pandas(self, libelle):
        attendu = pds._normalize_label(libelle)
        obtenu = (
            pl.DataFrame({"x": [libelle]}, schema={"x": pl.String})
            .select(pls._normalized("x").alias("n"))["n"]
            .item()
        )
        assert obtenu == attendu


class TestEquivalenceSurFixtures:
    def test_pipeline_complet_api(self):
        src = api_style()
        a = pds.normalize_domain(src)
        b = pls.normalize_domain(src)
        _cmp(a, b, ["cnec_key", "cnec_key_parts", "element_key", "element_label",
                    "ptdf_signature", "business_day"])

    def test_pipeline_complet_miroir(self):
        src = mirror_style()
        a = pds.normalize_domain(src)
        b = pls.normalize_domain(src)
        _cmp(a, b, ["cnec_key", "element_key", "business_day"])

    def test_melange_des_deux_sources(self):
        """Le cas qui a motive coalesce_duplicate_columns : deux colonnes
        temporelles d'origines differentes doivent fusionner de la meme facon
        dans les deux moteurs."""
        melange = pd.concat([api_style("2025-05-14"), mirror_style("2025-05-15")],
                            ignore_index=True)
        a = pds.normalize_domain(melange)
        b = pls.normalize_domain(melange)
        _cmp(a, b, ["cnec_key", "business_day"])
        assert b["mtu_utc"].null_count() == 0


class TestContratsPreserves:
    def test_accepte_pandas_et_polars(self):
        src = api_style()
        depuis_pandas = pls.normalize_domain(src)
        depuis_polars = pls.normalize_domain(pl.from_pandas(src))
        assert depuis_pandas.equals(depuis_polars)

    def test_champs_cnec_absents_echouent_clairement(self):
        with pytest.raises(KeyError, match="Aucun des champs"):
            pls.build_cnec_key(pl.DataFrame({"autre": [1]}))

    def test_absence_de_ptdf_toleree(self):
        """Certains endpoints n'ont pas de PTDF : normalize_domain doit passer
        outre, comme la version pandas."""
        with pytest.raises(KeyError, match="Aucune colonne PTDF"):
            pls.build_ptdf_signature(pl.DataFrame({"cnec_name": ["a"]}))

    def test_horodatage_invalide_echoue_bruyamment(self):
        with pytest.raises(ValueError, match="non analysables"):
            pls.add_time_columns(pl.DataFrame({"mtu": ["pas une date"]}))

    def test_validation_detecte_les_doublons(self):
        df = pls.normalize_domain(api_style())
        doublons = pl.concat([df, df])
        rapport = pls.validate_cnec_key(doublons)
        assert rapport["n_duplicate_rows_within_mtu"] > 0


def test_hachage_ne_calcule_qu_une_fois_par_valeur_unique():
    """L'optimisation qui permet de garder blake2s : hacher les valeurs
    uniques, pas les lignes. On verifie la correction, pas la vitesse."""
    s = pl.Series("x", ["a", "b", "a", "a", "b"])
    out = pls._hash_series(s).to_list()
    assert out[0] == out[2] == out[3]
    assert out[1] == out[4]
    assert out[0] != out[1]
    assert out[0] == pls._blake2s("a")

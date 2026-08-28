"""Tests de la couche de normalisation.

Ils protegent les trois points ou le pipeline peut casser silencieusement :
le double nommage, le changement d'heure, et l'identite des CNEC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from make_fixtures import api_style, dst_day, mirror_style  # noqa: E402

from fbpilot.normalize.schema import (  # noqa: E402
    _normalize_label,
    add_time_columns,
    build_cnec_key,
    build_ptdf_signature,
    canonicalize_columns,
    expected_mtu_count,
    normalize_domain,
    report_unmapped_columns,
    validate_cnec_key,
)


class TestNommage:
    def test_les_deux_sources_convergent(self):
        """Le test central : API et miroir doivent produire le meme schema."""
        a = canonicalize_columns(api_style())
        m = canonicalize_columns(mirror_style())
        essentielles = {"cnec_name", "contingency_name", "tso", "ram", "fmax", "amr"}
        assert essentielles <= set(a.columns)
        assert essentielles <= set(m.columns), (
            "Le schema miroir ne converge pas — completez COLUMN_ALIASES"
        )
        assert set(a.columns) == set(m.columns)

    def test_ptdf_prefixe_et_majuscules(self):
        cols = canonicalize_columns(api_style()).columns
        ptdf = [c for c in cols if c.startswith("ptdf_")]
        assert len(ptdf) == 7
        assert all(c == c.split("ptdf_")[0] + "ptdf_" + c[5:].upper() for c in ptdf)

    def test_colonnes_inconnues_signalees(self):
        df = canonicalize_columns(api_style())
        df["une_colonne_inedite"] = 1
        assert "une_colonne_inedite" in report_unmapped_columns(df)

    def test_nomenclature_cne_de_final_domain(self):
        """Regression : query_final_domain (endpoint finalComputation) nomme
        ses colonnes cne_name/cont_name, pas cnecName/cnec_name comme
        shadowPrices. Rencontre en executant normalize_domain sur de vraies
        donnees final_domain pour la premiere fois -- KeyError sur cnec_name,
        jamais vu avant faute d'avoir survecu au chargement en memoire."""
        df = pd.DataFrame(
            {
                "mtu": pd.to_datetime(["2025-05-01T00:00:00Z"]),
                "cne_name": ["St. Peter 2 - Weibern 203A"],
                "cont_name": ["Prestice - Etzenricht 442"],
                "tso": ["APG"],
                "direction": ["DIRECT"],
                "ram": [1234.0],
            }
        )
        norm = canonicalize_columns(df)
        assert norm["cnec_name"].iloc[0] == "St. Peter 2 - Weibern 203A"
        assert norm["contingency_name"].iloc[0] == "Prestice - Etzenricht 442"


class TestTemps:
    def test_mtu_utc_est_bien_utc(self):
        df = add_time_columns(canonicalize_columns(api_style()))
        assert str(df["mtu_utc"].dt.tz) == "UTC"

    def test_business_day_suit_le_fuseau_marche(self):
        """23:30 UTC un 14 mai, c'est deja le 15 mai en heure marche."""
        df = pd.DataFrame({"mtu": pd.to_datetime(["2025-05-14T23:30:00Z"])})
        out = add_time_columns(df)
        assert out["business_day"].iloc[0] == "2025-05-15"

    @pytest.mark.parametrize(
        "jour,attendu",
        [("2025-05-14", 24), ("2025-03-30", 23), ("2025-10-26", 25)],
    )
    def test_heures_attendues_par_journee(self, jour, attendu):
        assert expected_mtu_count(jour) == attendu

    def test_journee_de_25_heures_reconnue(self):
        df = add_time_columns(canonicalize_columns(dst_day()))
        n = df[df["business_day"] == "2025-10-26"]["mtu_utc"].nunique()
        assert n == 25, "La journee de bascule automne doit compter 25 MTU"

    def test_horodatage_invalide_echoue_bruyamment(self):
        df = pd.DataFrame({"mtu": ["pas une date"]})
        with pytest.raises(ValueError, match="non analysables"):
            add_time_columns(df)


class TestIdentiteCnec:
    def test_libelles_sales_normalises_pareil(self):
        assert _normalize_label("Line_AVELIN-MASTAING_380") == _normalize_label(
            "line avelin - mastaing 380"
        )
        assert _normalize_label("LIGNE_MUeHLBACH") != _normalize_label("Ligne Muhlbach")

    def test_accents_retires(self):
        assert _normalize_label("Ligné Müller") == "LIGNE_MULLER"

    def test_valeurs_manquantes_tolerees(self):
        assert _normalize_label(None) == ""
        assert _normalize_label(float("nan")) == ""

    def test_cle_deterministe(self):
        df = canonicalize_columns(api_style())
        k1 = build_cnec_key(df)["cnec_key"]
        k2 = build_cnec_key(df)["cnec_key"]
        pd.testing.assert_series_equal(k1, k2)

    def test_validation_detecte_les_doublons(self):
        df = normalize_domain(api_style())
        doublons = pd.concat([df, df], ignore_index=True)
        rapport = validate_cnec_key(doublons)
        assert rapport["n_duplicate_rows_within_mtu"] > 0

    def test_signature_ptdf_regroupe_les_variantes(self):
        """Deux libelles du meme ouvrage partagent la meme signature PTDF."""
        df = build_ptdf_signature(canonicalize_columns(api_style()))
        premier_mtu = df[df["mtu"] == df["mtu"].iloc[0]]
        variantes = premier_mtu[
            premier_mtu["cnec_name"].str.lower().str.replace(r"[^a-z]", "", regex=True)
            == "lineavelinmastaing"
        ]
        assert len(variantes) == 2
        assert variantes["ptdf_signature"].nunique() == 1, (
            "La signature PTDF doit reconnaitre le meme element sous deux libelles"
        )


class TestPipelineComplet:
    def test_normalize_domain_sur_les_deux_sources(self):
        for source in (api_style(), mirror_style()):
            out = normalize_domain(source)
            for col in ("mtu_utc", "business_day", "cnec_key", "ptdf_signature", "ram"):
                assert col in out.columns
            assert len(out) == len(source)

    def test_aucune_ligne_perdue(self):
        src = api_style()
        assert len(normalize_domain(src)) == len(src)


class TestFusionColonnes:
    """La couche brute melange les deux sources : les homonymes doivent fusionner."""

    def test_colonnes_homonymes_fusionnees(self):
        a = api_style("2025-05-14")
        m = mirror_style("2025-05-15")
        melange = pd.concat([a, m], ignore_index=True)
        # Avant fusion : deux colonnes temporelles, chacune a moitie vide.
        assert {"mtu", "dateTimeUtc"} <= set(melange.columns)

        out = canonicalize_columns(melange)
        assert list(out.columns).count("mtu") == 1
        assert out["mtu"].isna().sum() == 0, "La fusion doit combler les trous"
        assert len(out) == len(melange)

    def test_pipeline_survit_au_melange_des_sources(self):
        melange = pd.concat(
            [api_style("2025-05-14"), mirror_style("2025-05-15")], ignore_index=True
        )
        out = normalize_domain(melange)
        assert out["mtu_utc"].isna().sum() == 0
        assert out["ram"].isna().sum() == 0
        assert sorted(out["business_day"].unique()) == ["2025-05-14", "2025-05-15"]

    def test_colonnes_de_tracabilite_preservees(self):
        df = api_style()
        df["_source"] = "api"
        out = canonicalize_columns(df)
        assert "_source" in out.columns
        assert "_source" not in report_unmapped_columns(out)

    def test_coalesce_sans_doublon_est_neutre(self):
        from fbpilot.normalize.schema import coalesce_duplicate_columns

        df = canonicalize_columns(api_style())
        pd.testing.assert_frame_equal(coalesce_duplicate_columns(df), df)

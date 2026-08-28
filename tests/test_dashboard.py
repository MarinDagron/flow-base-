"""Tests du tableau de bord : uniquement ce qui ne touche pas Streamlit.

``app.py`` et ``data.py`` s'importent sans lever d'exception -- c'est le
garde-fou minimal contre une erreur de syntaxe ou d'import qui ne se verrait
qu'au lancement de ``streamlit run``. Les fonctions decorees par
``st.cache_data`` ne sont pas appelees ici : hors d'un contexte Streamlit
reel, seule ``data_version`` (une fonction pure) est exercee.
"""

from __future__ import annotations

from fbpilot.config import load_config


def test_les_modules_du_dashboard_simportent():
    from fbpilot.dashboard import app, data  # noqa: F401

    assert hasattr(app, "main")


def test_data_version_est_stable_sans_manifeste():
    from fbpilot.dashboard.data import data_version

    cfg = load_config()
    v1 = data_version(cfg)
    v2 = data_version(cfg)
    assert v1 == v2  # pas de changement entre deux appels si rien n'a ete ecrit


def test_dataset_version_est_independante_entre_datasets(tmp_path):
    """Regression directe du second bug observe : une cle de cache calee sur
    le manifeste ENTIER invalide tout des qu'UN SEUL dataset est ecrit. Avec
    une collecte de fond qui ecrit toutes les 1-2 secondes, ca recalculait
    absolument tout a chaque rechargement -- y compris des onglets sans
    rapport avec ce qui venait d'etre ecrit -- au point qu'un onglet tardif
    dans le script (Carte) semblait ne jamais finir de charger.
    ``dataset_version`` doit ignorer ce qui se passe dans un AUTRE dataset."""
    from dataclasses import replace

    from fbpilot.dashboard.data import dataset_version

    cfg = load_config()
    cfg2 = replace(cfg, raw_dir=tmp_path)  # Config est un dataclass frozen

    (tmp_path / "shadow_prices" / "month=2025-05").mkdir(parents=True)
    (tmp_path / "final_domain" / "month=2025-05").mkdir(parents=True)
    (tmp_path / "shadow_prices" / "month=2025-05" / "2025-05-14.parquet").write_bytes(b"x")

    v_shadow_avant = dataset_version(cfg2, "shadow_prices")
    v_domain_avant = dataset_version(cfg2, "final_domain")

    # On "ecrit" dans final_domain uniquement -- shadow_prices ne doit pas bouger.
    (tmp_path / "final_domain" / "month=2025-05" / "2025-05-14.parquet").write_bytes(b"y")

    assert dataset_version(cfg2, "shadow_prices") == v_shadow_avant
    assert dataset_version(cfg2, "final_domain") != v_domain_avant


def test_safe_tab_isole_une_exception():
    """Regression directe du bug observe : un MemoryError dans l'onglet A5
    (final_domain devenu volumineux) faisait tomber TOUTE la page, Carte
    comprise, parce que Streamlit execute le corps de tous les onglets a
    chaque rechargement -- ``st.tabs`` ne fait que les masquer en CSS, pas
    sauter leur execution.

    L'onglet A5 a depuis ete retire et l'application reduite au seul Atlas ;
    les onglets d'analyse vivent dans ``dashboard/analyses.py``, mis de cote.
    Le filet reste teste parce que la cause n'etait pas cet onglet-la mais la
    semantique de ``st.tabs`` : tout onglet reintroduit s'y heurtera."""
    from fbpilot.dashboard.analyses import _safe_tab

    def _boom(cfg):
        raise MemoryError("simule le plantage observe sur final_domain")

    _safe_tab(_boom, cfg=None)  # ne doit pas lever

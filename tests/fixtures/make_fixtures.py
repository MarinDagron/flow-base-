"""Fabrique des extraits synthetiques imitant les deux schemas de JAO.

Ils ne remplacent pas les vraies donnees : ils servent a verifier que la couche
de normalisation encaisse bien les deux nommages, les changements d'heure et les
libelles sales. A remplacer par de vrais extraits anonymises des le premier
telechargement reussi.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

ZONES = ["FR", "DE_LU", "BE", "NL", "AT", "CZ", "PL"]

# Verite terrain : quel libelle designe quel ouvrage physique. C'est ce que le
# projet cherche a reconstituer sur les vraies donnees ; ici on le connait, ce
# qui permet de tester si la signature PTDF y parvient.
ELEMENT_OF = {
    "Line_AVELIN-MASTAING_380": "AVELIN_MASTAING",
    "line avelin - mastaing 380": "AVELIN_MASTAING",  # meme ouvrage, libelle sale
    "Trafo Gronau 380/220": "GRONAU_TRAFO",
    "LIGNE_MUeHLBACH_ST-PETER": "MUHLBACH_A",
    "Ligne Muhlbach St Peter": "MUHLBACH_B",  # ouvrages voisins mais distincts
}


def _stable_seed(text: str) -> int:
    """hash() n'est pas deterministe entre processus Python. blake2s l'est."""
    return int.from_bytes(hashlib.blake2s(text.encode(), digest_size=4).digest(), "big")


def _rows_for(mtus: pd.DatetimeIndex, n_cnec: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    # Libelles volontairement heterogenes : casse, accents, espaces, tirets.
    names = list(ELEMENT_OF)[:n_cnec]
    contingencies = ["N-1 BUSBAR_A", "n-1 busbar a", "BASECASE"][: max(1, n_cnec // 2)]

    rows = []
    for mtu in mtus:
        for i, name in enumerate(names):
            co = contingencies[i % len(contingencies)]
            fmax = float(rng.uniform(1500, 3200))
            fref = float(rng.uniform(200, 1400))
            frm = float(rng.uniform(150, 500))
            fav = float(rng.uniform(-200, 50))
            amr = float(max(0.0, rng.normal(150, 200)))
            ram = fmax - fref - frm + fav + amr
            row = {
                "dateTimeUtc": mtu.isoformat(),
                "cnecName": name,
                "contingencyName": co,
                "tso": rng.choice(["RTE", "AMPRION", "ELIA", "CEPS"]),
                "direction": rng.choice(["DIRECT", "OPPOSITE"]),
                "presolved": bool(rng.random() > 0.3),
                "fmax": fmax,
                "fref": fref,
                "frm": frm,
                "fav": fav,
                "amr": amr,
                "ram": ram,
                "shadowPrice": float(rng.uniform(0, 40)) if rng.random() > 0.85 else np.nan,
            }
            # PTDF stables par element : c'est ce qui permet a la signature de
            # regrouper deux libelles differents du meme ouvrage.
            elem_rng = np.random.default_rng(_stable_seed(ELEMENT_OF[name]))
            for z in ZONES:
                row[f"ptdf_{z}"] = round(float(elem_rng.normal(0, 0.25)), 4)
            rows.append(row)
    return rows


def api_style(day: str = "2025-05-14", n_cnec: int = 5) -> pd.DataFrame:
    """Schema tel que renvoye par jao-py apres son parser : snake_case, tz-aware."""
    mtus = pd.date_range(f"{day} 00:00", periods=24, freq="1h", tz="Europe/Amsterdam")
    df = pd.DataFrame(_rows_for(mtus.tz_convert("UTC"), n_cnec, seed=1))
    df = df.rename(
        columns={
            "dateTimeUtc": "mtu",
            "cnecName": "cnec_name",
            "contingencyName": "contingency_name",
            "shadowPrice": "shadow_price",
        }
    )
    df["mtu"] = pd.to_datetime(df["mtu"], utc=True).dt.tz_convert("Europe/Amsterdam")
    return df


def mirror_style(day: str = "2025-05-14", n_cnec: int = 5) -> pd.DataFrame:
    """Schema du CSV d'export : camelCase, horodatage en texte, pas de fuseau."""
    mtus = pd.date_range(f"{day} 00:00", periods=24, freq="1h", tz="Europe/Amsterdam")
    return pd.DataFrame(_rows_for(mtus.tz_convert("UTC"), n_cnec, seed=2))


def dst_day(day: str = "2025-10-26", n_cnec: int = 3) -> pd.DataFrame:
    """Journee de bascule automne : 25 heures locales."""
    start = pd.Timestamp(f"{day} 00:00", tz="Europe/Amsterdam")
    end = pd.Timestamp("2025-10-27 00:00", tz="Europe/Amsterdam")
    mtus = pd.date_range(start, end, freq="1h", inclusive="left").tz_convert("UTC")
    df = pd.DataFrame(_rows_for(mtus, n_cnec, seed=3))
    df = df.rename(
        columns={
            "dateTimeUtc": "mtu",
            "cnecName": "cnec_name",
            "contingencyName": "contingency_name",
        }
    )
    df["mtu"] = pd.to_datetime(df["mtu"], utc=True).dt.tz_convert("Europe/Amsterdam")
    return df

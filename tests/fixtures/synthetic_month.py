"""Mois synthetique realiste, pour valider la chaine d'analyse hors reseau.

Les proprietes reproduites sont celles que la litterature documente : quelques
ouvrages structurellement contraignants, une longue traine d'elements rarement
actifs, des prix ombres a distribution tres asymetrique, et un profil horaire
marque. Les valeurs n'ont AUCUNE signification de marche — elles servent
uniquement a verifier que les analyses tournent et que les figures tiennent.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

ZONES = ["FR", "DE_LU", "BE", "NL", "AT", "CZ", "PL", "SK", "HU", "SI", "HR", "RO"]
TSOS = ["RTE", "AMPRION", "50HERTZ", "TENNETGMBH", "TRANSNETBW", "ELIA", "TENNETBV",
        "CEPS", "APG", "PSE", "SEPS", "MAVIR"]


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.blake2s(text.encode(), digest_size=4).digest(), "big")


def _build_catalogue(n_elements: int, rng: np.random.Generator) -> pd.DataFrame:
    """Catalogue d'ouvrages, avec une propension a la congestion tres inegale."""
    # Loi de puissance : quelques ouvrages tres exposes, une longue traine inerte.
    propensity = rng.pareto(1.1, n_elements) + 0.02
    propensity = np.clip(propensity / propensity.max(), 0.0005, 0.9)

    rows = []
    for i in range(n_elements):
        tso = TSOS[i % len(TSOS)]
        base = f"{tso}_ELEM_{i:03d}"
        rows.append(
            {
                "element_id": base,
                "tso": tso,
                "propensity": propensity[i],
                "fmax": float(rng.uniform(1200, 3400)),
                "direction": "DIRECT" if i % 3 else "OPPOSITE",
            }
        )
    cat = pd.DataFrame(rows)

    # PTDF stables par ouvrage : c'est ce qui rend la signature discriminante.
    for z in ZONES:
        cat[f"ptdf_{z}"] = [
            round(float(np.random.default_rng(_seed(e + z)).normal(0, 0.22)), 4)
            for e in cat["element_id"]
        ]
    return cat


def _dirty_labels(catalogue: pd.DataFrame, n_dirty: int, rng: np.random.Generator) -> dict:
    """Introduit des variantes de graphie pour un sous-ensemble d'ouvrages.

    Reproduit le probleme d'identite reel : le meme ouvrage apparait sous
    plusieurs libelles selon la journee.
    """
    targets = rng.choice(catalogue["element_id"].to_numpy(), size=n_dirty, replace=False)
    variants = {}
    for elem in targets:
        variants[elem] = [
            elem,
            elem.lower().replace("_", " "),
            elem.replace("_", "-"),
        ]
    return variants


def synthetic_month(
    start: str = "2025-05-01",
    days: int = 31,
    n_elements: int = 420,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (shadow_prices, final_domain) au schema deja normalise."""
    rng = np.random.default_rng(seed)
    cat = _build_catalogue(n_elements, rng)
    variants = _dirty_labels(cat, n_dirty=25, rng=rng)

    mtus = pd.date_range(
        pd.Timestamp(f"{start} 00:00", tz="Europe/Amsterdam"),
        periods=days * 24,
        freq="1h",
    ).tz_convert("UTC")

    # Facteur de tension horaire : pointe du soir marquee, creux nocturne.
    local_hour = mtus.tz_convert("Europe/Amsterdam").hour.to_numpy()
    tension = 0.45 + 0.55 * np.exp(-((local_hour - 19) ** 2) / 12)
    tension += 0.25 * np.exp(-((local_hour - 8) ** 2) / 8)
    # Variabilite journaliere : certains jours sont bien plus tendus.
    day_index = (mtus - mtus[0]).days
    day_factor = rng.gamma(2.0, 0.5, days)[day_index]
    tension = tension * day_factor

    shadow_rows: list[dict] = []
    domain_rows: list[dict] = []

    prop = cat["propensity"].to_numpy()
    contingencies = ["N-1_BUSBAR_A", "N-1_LINE_B", "BASECASE", "N-1_TRAFO_C"]

    for t, (mtu, tens) in enumerate(zip(mtus, tension, strict=True)):
        # Sous-ensemble surveille pour ce MTU (le perimetre bouge legerement).
        n_watch = int(rng.uniform(0.75, 0.95) * n_elements)
        watched = rng.choice(n_elements, size=n_watch, replace=False)

        p_active = np.clip(prop[watched] * tens * 0.55, 0, 0.95)
        active = rng.random(n_watch) < p_active

        for j, idx in enumerate(watched):
            row = cat.iloc[idx]
            elem = row["element_id"]
            label = (
                variants[elem][t % 3] if elem in variants else elem
            )
            co = contingencies[(idx + t) % len(contingencies)]

            fmax = row["fmax"]
            fref = float(rng.uniform(0.15, 0.55) * fmax)
            frm = float(rng.uniform(0.06, 0.18) * fmax)
            fav = float(rng.normal(-40, 60))
            # AMR : d'autant plus eleve que l'ouvrage est deja charge.
            deficit = max(0.0, 0.70 * fmax - (fmax - fref - frm + fav))
            amr = float(deficit * rng.uniform(0.4, 1.0)) if rng.random() < 0.55 else 0.0
            ram = fmax - fref - frm + fav + amr

            # Prix ombre : lognormal, tres asymetrique, comme observe.
            sp = float(rng.lognormal(1.1, 1.15)) if active[j] else np.nan

            common = {
                "mtu_utc": mtu,
                "business_day": mtu.tz_convert("Europe/Amsterdam").strftime("%Y-%m-%d"),
                "cnec_name": label,
                "contingency_name": co,
                "tso": row["tso"],
                "direction": row["direction"],
                "_element_id_verite": elem,  # verite terrain, absente du reel
            }

            shadow_rows.append({**common, "shadow_price": sp,
                                "presolved": bool(rng.random() > 0.35)})

            # Le domaine complet n'est echantillonne qu'une heure sur six, pour
            # rester leger : suffisant pour l'analyse RAM/AMR.
            if t % 6 == 0:
                d = {**common, "fmax": fmax, "fref": fref, "frm": frm,
                     "fav": fav, "amr": amr, "ram": ram,
                     "presolved": bool(rng.random() > 0.35)}
                for z in ZONES:
                    d[f"ptdf_{z}"] = row[f"ptdf_{z}"]
                domain_rows.append(d)

    shadow = pd.DataFrame(shadow_rows)
    domain = pd.DataFrame(domain_rows)
    return shadow, domain

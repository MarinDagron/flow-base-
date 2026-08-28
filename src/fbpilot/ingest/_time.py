"""Frontieres de journee de livraison, communes a toutes les sources.

Piege partage par JAO et ENTSO-E : une journee de changement d'heure ne fait
pas 24 h.

Extrait de ``jao_client.py`` pour que les deux sources decoupent exactement la
meme journee de la meme facon : un desaccord d'une heure entre JAO et ENTSO-E
sur un jour de bascule glisserait silencieusement dans toute jointure future
sur ``mtu_utc``.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd


def day_bounds(day: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Bornes [debut, fin) d'une journee de livraison, dans le fuseau de ``day``.

    ATTENTION a ne PAS calculer ``end`` en ajoutant ``Timedelta(days=1)`` (une
    duree absolue) a un horodatage deja localise : le 26 octobre 2025 (jour de
    recul, 25 h), cela avance de 24 h physiques mais retombe a 23 h le MEME
    jour calendaire -- ``end`` egalerait alors ``start`` et produirait un
    intervalle vide. On passe donc par l'objet ``date`` nu (sans fuseau, donc
    sans ambiguite DST) pour calculer le jour suivant, et on ne localise
    qu'ensuite.
    """
    start = pd.Timestamp(day.strftime("%Y-%m-%d 00:00"), tz=day.tz)
    next_date = day.date() + timedelta(days=1)
    end = pd.Timestamp(f"{next_date} 00:00", tz=day.tz)
    return start, end

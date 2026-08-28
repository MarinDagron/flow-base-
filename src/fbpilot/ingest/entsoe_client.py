"""Enveloppe autour de entsoe-py.

Pourquoi une enveloppe plutot qu'un appel direct :

1. **Un jeton, obligatoire.** Contrairement a JAO, ENTSO-E exige une cle
   personnelle (``ENTSOE_API_KEY``). On echoue tot et clairement si elle
   manque, plutot que de laisser entsoe-py lever une erreur HTTP 401 opaque
   au milieu d'une longue ingestion.

2. **Series ou DataFrame selon l'endpoint.** ``query_day_ahead_prices``
   renvoie une ``Series`` ; ``query_load`` et ``query_generation`` renvoient
   des ``DataFrame``, ce dernier avec des colonnes en MultiIndex (type de
   production x grandeur). On normalise systematiquement vers un DataFrame a
   colonnes plates avant d'ecrire, pour que ``_write`` (colonnes ``_source``,
   ``_fetched_at``) et le reste du pipeline n'aient pas besoin de le savoir.

3. **Meme frontiere de journee que JAO.** On reutilise ``day_bounds`` : les
   deux sources doivent decouper la meme journee de livraison de la meme
   facon, changement d'heure compris, sinon une jointure ulterieure sur
   ``mtu_utc`` glisserait d'une heure les jours de bascule.

4. **Reessais.** Meme logique que ``JaoSource`` : recul exponentiel sur les
   erreurs reseau plutot que d'abandonner sur un echec transitoire.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from fbpilot.ingest._time import day_bounds

log = logging.getLogger(__name__)


class MissingApiKey(RuntimeError):
    """ENTSOE_API_KEY absente de l'environnement."""


class EmptyResult(Exception):
    """La requete a abouti mais ENTSO-E n'a rien pour cette journee/zone."""


@dataclass
class Fetched:
    df: pd.DataFrame
    source: str = "api"


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Aplatit les colonnes MultiIndex de ``query_generation`` (type x grandeur).

    Sans quoi pyarrow refuse d'ecrire le Parquet : il n'accepte pas de colonnes
    tuple. ``("Wind Onshore", "Actual Aggregated")`` devient
    ``wind_onshore_actual_aggregated``.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    df = df.copy()
    df.columns = [
        "_".join(str(part) for part in tup if part not in (None, ""))
        .strip()
        .lower()
        .replace(" ", "_")
        for tup in df.columns
    ]
    return df


class EntsoeSource:
    def __init__(self, cfg) -> None:
        api_key = os.environ.get("ENTSOE_API_KEY", "").strip()
        if not api_key:
            raise MissingApiKey(
                "ENTSOE_API_KEY absente de l'environnement. Copiez .env.example vers "
                ".env et renseignez le jeton personnel (gratuit, demande via "
                "https://transparency.entsoe.eu -> My Account Settings -> "
                "Web Api Security Token)."
            )
        self.client = EntsoePandasClient(api_key=api_key)
        self.cfg = cfg
        self._retry = retry(
            stop=stop_after_attempt(cfg.max_retries),
            wait=wait_exponential(multiplier=cfg.backoff_seconds, max=120),
            retry=retry_if_exception_type((OSError, ValueError)),
            reraise=True,
        )

    # -- endpoints, un jour et une zone a la fois -----------------------------
    # Meme granularite que JAO (une requete = un jour) plutot qu'une requete par
    # plage : plus d'appels, mais boucle d'ingestion, manifeste et reprise
    # partages sans code supplementaire. Voir ``ingest/run.py``.

    def fetch_day_ahead_prices(self, zone: str, day: pd.Timestamp) -> Fetched:
        start, end = day_bounds(day)
        series = self._call(
            lambda: self.client.query_day_ahead_prices(zone, start=start, end=end), zone, day, end
        )
        return self._finish(series.rename("price_eur_mwh").to_frame(), zone)

    def fetch_load(self, zone: str, day: pd.Timestamp) -> Fetched:
        start, end = day_bounds(day)
        df = self._call(
            lambda: self.client.query_load(zone, start=start, end=end), zone, day, end
        )
        return self._finish(df, zone)

    def fetch_generation(self, zone: str, day: pd.Timestamp) -> Fetched:
        start, end = day_bounds(day)
        df = self._call(
            lambda: self.client.query_generation(zone, start=start, end=end, psr_type=None),
            zone,
            day,
            end,
        )
        return self._finish(_flatten_columns(df), zone)

    def fetch_crossborder_flows(self, zone: str, day: pd.Timestamp) -> Fetched:
        """Exports physiques de ``zone`` vers chacune de ses frontieres, en MW.

        Une colonne par zone voisine (``export=True`` : le sens est toujours
        ``zone -> voisin``, jamais l'inverse) plus une colonne ``sum``. Format
        volontairement large a l'ecriture -- le depot brut reste fidele a ce
        que l'API renvoie ; c'est le tableau de bord qui remet en forme
        (zone, voisin, flux) pour le graphe.
        """
        start, end = day_bounds(day)
        df = self._call(
            lambda: self.client.query_physical_crossborder_allborders(
                zone, start=start, end=end, export=True, per_hour=True
            ),
            zone,
            day,
            end,
        )
        return self._finish(df, zone)

    # -- utilitaires -----------------------------------------------------------

    def _call(self, fn, zone: str, day: pd.Timestamp, end: pd.Timestamp):
        try:
            result = self._retry(fn)()
        except NoMatchingDataError as exc:
            raise EmptyResult(f"Aucune donnee pour {zone} le {day.date()}") from exc
        except RetryError as exc:
            raise OSError(f"Echec repete pour {zone} le {day.date()}") from exc
        if result is None or len(result) == 0:
            raise EmptyResult(f"Reponse vide pour {zone} le {day.date()}")
        # Piege observe empiriquement : query_day_ahead_prices renvoie un
        # intervalle FERME [start, end], contrairement a query_load et
        # query_generation qui s'arretent avant `end`. Le dernier point vaut
        # alors exactement `end` et appartient au jour SUIVANT -- sans cette
        # troncature, deux fichiers de jours consecutifs se chevaucheraient
        # d'un MTU. On applique le meme garde-fou aux trois endpoints : chacun
        # doit respecter la semantique [start, end) de ``day_bounds``, quoi
        # que l'API renvoie reellement.
        result = result[result.index < end]
        if len(result) == 0:
            raise EmptyResult(f"Reponse vide apres troncature pour {zone} le {day.date()}")
        return result

    @staticmethod
    def _finish(df: pd.DataFrame, zone: str) -> Fetched:
        df = df.copy()
        df.index.name = "mtu_local"
        df["zone"] = zone
        return Fetched(df=df, source="api")

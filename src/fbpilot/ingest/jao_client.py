"""Enveloppe autour de jao-py.

Pourquoi une enveloppe plutot qu'un appel direct :

1. **Deux sources, deux schemas.** ``query_final_domain`` peut repondre depuis
   l'API (une requete par MTU, paginee, JSON complet passe par le parser de
   jao-py) ou depuis le miroir ``mirror.flowbased.eu`` (un CSV zippe par
   journee). Dans le second cas jao-py renvoie le CSV **tel quel**, sans passer
   par son parser : les noms de colonnes different. C'est un piege silencieux.
   On trace donc systematiquement la source retenue.

2. **Multiprocessing.** jao-py parallelise sa pagination avec
   ``multiprocessing.Pool``. Tout script appelant doit etre protege par
   ``if __name__ == "__main__":`` sous peine de fork en boucle sur Windows et
   macOS.

3. **Reessais.** Le service est public et gratuit. On reessaie avec un recul
   exponentiel plutot que de marteler.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import pandas as pd
from jao import (
    JaoPublicationToolPandasClient,
    JaoPublicationToolPandasIntraDay,
    JaoPublicationToolPandasItalyNorth,
    JaoPublicationToolPandasNordics,
)
from jao.exceptions import NoMatchingDataError
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from fbpilot.ingest._time import day_bounds

log = logging.getLogger(__name__)

CLIENTS = {
    "core": JaoPublicationToolPandasClient,
    "core_id": JaoPublicationToolPandasIntraDay,
    "nordic": JaoPublicationToolPandasNordics,
    "italynorth": JaoPublicationToolPandasItalyNorth,
}


class EmptyResult(Exception):
    """La requete a abouti mais JAO n'a rien pour cette periode."""


@dataclass
class Fetched:
    df: pd.DataFrame
    source: str  # "api" | "mirror"


class JaoSource:
    def __init__(self, region: str, cfg) -> None:
        if region not in CLIENTS:
            raise ValueError(f"Region inconnue : {region!r}. Choix : {sorted(CLIENTS)}")
        # jao-py lit cette variable pour sa temporisation sur HTTP 429.
        os.environ.setdefault("RATE_LIMIT_HANDLER", str(cfg.rate_limit_handler_seconds))
        self.region = region
        self.cfg = cfg
        self.client = CLIENTS[region]()
        self._retry = retry(
            stop=stop_after_attempt(cfg.max_retries),
            wait=wait_exponential(multiplier=cfg.backoff_seconds, max=120),
            retry=retry_if_exception_type((OSError, ValueError)),
            reraise=True,
        )

    # -- utilitaires ---------------------------------------------------------

    @staticmethod
    def mtus_of_day(day: pd.Timestamp) -> list[pd.Timestamp]:
        """Liste des heures d'une journee de livraison (23, 24 ou 25 elements)."""
        start, end = day_bounds(day)
        return list(pd.date_range(start, end, freq="1h", inclusive="left"))

    # -- domaine final -------------------------------------------------------

    def fetch_final_domain(self, day: pd.Timestamp, strategy: str) -> Fetched:
        """Domaine final d'une journee entiere.

        ``strategy`` : "mirror", "api" ou "mirror_then_api".
        """
        if strategy in {"mirror", "mirror_then_api"}:
            try:
                fetched = self._final_domain_mirror(day)
                if fetched is not None:
                    return fetched
            except Exception as exc:  # noqa: BLE001 - on veut degrader, pas planter
                if strategy == "mirror":
                    raise
                log.warning(
                    "Miroir indisponible pour %s (%s), bascule sur l'API",
                    day.date(),
                    type(exc).__name__,
                )

        if strategy == "mirror":
            raise EmptyResult(f"Miroir sans donnee pour {day.date()}")

        return self._final_domain_api(day)

    def _final_domain_mirror(self, day: pd.Timestamp) -> Fetched | None:
        """Une journee entiere en une requete. Rapide, mais schema d'export."""
        df = self.client._query_mirror(  # noqa: SLF001 - pas d'API publique equivalente
            name="final_domain", date=day.strftime("%Y-%m-%d")
        )
        if df is None or df.empty:
            return None
        return Fetched(df=df, source="mirror")

    def _final_domain_api(self, day: pd.Timestamp) -> Fetched:
        """Une requete par MTU. Lent, mais schema canonique et complet.

        Attention : le parser de jao-py ne conserve que la **premiere
        contingence** de chaque enregistrement. Voir la note dans le README.
        """
        frames: list[pd.DataFrame] = []
        for mtu in self.mtus_of_day(day):
            try:
                df = self._retry(self.client.query_final_domain)(mtu=mtu)
            except NoMatchingDataError:
                log.debug("Aucune donnee pour le MTU %s", mtu)
                continue
            except RetryError as exc:
                raise OSError(f"Echec repete sur le MTU {mtu}") from exc
            if df is not None and not df.empty:
                frames.append(df)

        if not frames:
            raise EmptyResult(f"Aucun MTU exploitable pour {day.date()}")
        return Fetched(df=pd.concat(frames, ignore_index=True), source="api")

    # -- endpoints "journee entiere" ----------------------------------------
    # Peu couteux (une requete par jour) et directement utiles au projet C.

    def fetch_shadow_prices(self, day: pd.Timestamp) -> Fetched:
        """Contraintes actives et prix ombres. Le coeur du projet.

        Attention a la semantique, c'est le piege conceptuel numero un :
          - ``presolved``  : la contrainte borne le domaine,
          - **actif**      : la contrainte est saturee a la solution retenue.
        Cet endpoint donne le second. Ne pas confondre les deux.
        """
        return self._simple(lambda: self.client.query_active_constraints(day=day), day)

    def fetch_net_positions(self, day: pd.Timestamp) -> Fetched:
        return self._simple(lambda: self.client.query_net_position(day=day), day)

    def fetch_maxbex(self, day: pd.Timestamp) -> Fetched:
        return self._simple(lambda: self.client.query_maxbex(day=day), day)

    def fetch_minmax_np(self, day: pd.Timestamp) -> Fetched:
        return self._simple(lambda: self.client.query_minmax_np(day=day), day)

    def fetch_lta(self, day: pd.Timestamp) -> Fetched:
        start, end = day_bounds(day)
        return self._simple(lambda: self.client.query_lta(d_from=start, d_to=end), day)

    def _simple(self, call, day: pd.Timestamp) -> Fetched:
        try:
            df = self._retry(call)()
        except NoMatchingDataError as exc:
            raise EmptyResult(f"Aucune donnee pour {day.date()}") from exc
        except RetryError as exc:
            raise OSError(f"Echec repete pour {day.date()}") from exc
        if df is None or len(df) == 0:
            raise EmptyResult(f"Reponse vide pour {day.date()}")
        return Fetched(df=df, source="api")

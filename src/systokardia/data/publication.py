"""Publication guards: what may leave the machine in a public export (ADR 0009).

The static export (P1-38) asks these before it writes anything. Every provider whose data may
appear in a public bundle is listed in ``PUBLIC_PROVIDERS`` with its terms and attribution;
data from any other provider blocks the export (fail closed).
"""

from __future__ import annotations

from dataclasses import dataclass

from systokardia.core.errors import DataError
from systokardia.data import binance_vision, ecb
from systokardia.data.provider import ProviderTerms
from systokardia.ledger import DatasetRecord
from systokardia.ledger.datasets import SYNTHETIC_PREFIX, SYNTHETIC_PROVIDER

#: The research-only line every public page and bundle carries.
FOOTER = "Research tool. Not investment or medical advice. No order execution."


@dataclass(frozen=True)
class PublicProvider:
    """A provider whose records may appear in a public bundle, with its attribution text."""

    name: str
    title: str
    terms: ProviderTerms
    attribution: tuple[str, ...]


PUBLIC_PROVIDERS: dict[str, PublicProvider] = {
    binance_vision.PROVIDER_NAME: PublicProvider(
        name=binance_vision.PROVIDER_NAME,
        title="Binance Vision",
        terms=binance_vision.TERMS,
        attribution=(
            f"Source of the market data: Binance Vision ({binance_vision.BASE_URL}), under the "
            f"{binance_vision.TERMS.title} version {binance_vision.TERMS.version} "
            f"dated {binance_vision.TERMS.date}.",
            "Content derived from this data is licensed under CC BY-NC-SA 4.0 "
            "(https://creativecommons.org/licenses/by-nc-sa/4.0/).",
            "Only provenance records and aggregate results are published; no raw files, trades "
            "or bar series.",
            "Systokardia is not affiliated with, endorsed by or sponsored by Binance.",
            "Research use only. Not investment advice.",
        ),
    ),
    ecb.PROVIDER_NAME: PublicProvider(
        name=ecb.PROVIDER_NAME,
        title="European Central Bank",
        terms=ecb.TERMS,
        attribution=(
            f"{ecb.ATTRIBUTION}.",
            f"Reuse under the ECB statistics reuse policy: {ecb.TERMS_URL}",
            "Figures computed by Systokardia from ECB statistics are not ECB output.",
        ),
    ),
}


def is_synthetic(record: DatasetRecord) -> bool:
    """Whether a dataset is generated test data, by its flag, provider or name."""
    return (
        record.synthetic
        or record.provider == SYNTHETIC_PROVIDER
        or record.dataset.startswith(SYNTHETIC_PREFIX)
    )


def check_exportable(record: DatasetRecord) -> PublicProvider:
    """Refuse a dataset that must never appear in a public export; return its provider entry.

    Raises:
        DataError: if the dataset is synthetic (ADR 0009 decision 6), or its provider is not in
            ``PUBLIC_PROVIDERS`` or publishes nothing.
    """
    label = (
        f"{record.provider}/{record.symbol}/{record.dataset} {record.period} ({record.dataset_id})"
    )
    if is_synthetic(record):
        raise DataError(
            f"{label} is synthetic; synthetic data is for tests and known-answer checks only and "
            "is never exported (ADR 0009 decision 6)"
        )
    provider = PUBLIC_PROVIDERS.get(record.provider)
    if provider is None or provider.terms.publishable == "none":
        raise DataError(f"{label}: provider {record.provider!r} has no public publication policy")
    return provider


def check_series_publishable(record: DatasetRecord) -> None:
    """Refuse to publish the values of a dataset. Bundles carry provenance and aggregates only.

    Raises:
        DataError: always, for now. ``aggregates`` providers never allow series. Unmodified ECB
            series (``series_with_attribution``) are a later item.
    """
    provider = check_exportable(record)
    if provider.terms.publishable == "aggregates":
        raise DataError(
            f"{record.provider} data is published as aggregates only; its series never are"
        )
    # TODO(ADR 0009 Tier E): publish unmodified ECB series with their attribution once the
    # static data adapter (P1-41) needs them. Until then this fails closed.
    raise DataError(f"publishing {record.provider} series values is not implemented yet")

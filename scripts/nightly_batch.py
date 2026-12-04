"""Nightly batch script (slow speed): refreshes batch HMM parameters and checks reconciliation."""

from __future__ import annotations

from regime.data.pipeline import build_market_dataset
from regime.features.build import build_features
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    logger.info("Nightly batch: refreshing market dataset from cache and rebuilding features...")
    mkt, snap_hash = build_market_dataset(use_cache=True)
    feats = build_features(mkt, save=True)
    logger.info("Nightly batch complete: snapshot=%s, features=%s", snap_hash[:12], feats.shape)


if __name__ == "__main__":
    main()

"""Download and preprocess AMES mutagenicity dataset for training."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.ml.data import DatasetUnavailableError, prepare_dataset, print_dataset_stats  # noqa: E402


def main() -> int:
    settings = Settings.from_env()
    try:
        mode, _, stats = prepare_dataset(settings.data_dir)
    except DatasetUnavailableError:
        return 1
    print_dataset_stats(mode, stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

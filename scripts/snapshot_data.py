"""CLI: convert raw PRISM CSVs into long-format parquet snapshots.

Idempotent: re-running with unchanged raw inputs is a no-op (cache hit on the
manifest hash). Use --force to invalidate the cache.

Examples:
    python scripts/snapshot_data.py
    python scripts/snapshot_data.py --force
    PRISM_CONFIG=configs/debug.yaml python scripts/snapshot_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/snapshot_data.py` from project root without install.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prism import io as prism_io  # noqa: E402
from prism import set_seeds, setup_logging  # noqa: E402
from prism.config import load_config  # noqa: E402
from prism.utils import resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=str, default=None,
                        help="Override config path (else PRISM_CONFIG or configs/default.yaml).")
    parser.add_argument("--force", action="store_true",
                        help="Force re-snapshot even if cache manifest matches.")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config)
    set_seeds(cfg.seed)

    log_dir = resolve_path(cfg.paths.logs, cfg.project_root) if cfg.logging.to_file else None
    log = setup_logging("snapshot", level=cfg.logging.level, log_dir=log_dir,
                        fmt=cfg.logging.format, date_fmt=cfg.logging.date_format)

    log.info("Snapshot starting (force=%s, raw=%s)", args.force, cfg.paths.raw)
    paths = prism_io.snapshot(cfg, force=args.force)
    for screen, p in paths.items():
        log.info("  %s -> %s", screen, p)
    log.info("Snapshot complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

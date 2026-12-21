#!/usr/bin/env python3
"""Generate the compact catalogue and web/metrics-manifest.json."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics_catalogue import generate_metrics_catalogue

DEFAULT_METRICS_BASE_DIRS = [
    "../data/metrics",
    "./metrics",
    "./data/metrics",
]


def main() -> int:
    web_dir = Path(__file__).resolve().parent
    metrics_dir = web_dir.parent / "data" / "metrics"
    output_path = web_dir / "metrics-manifest.json"

    if not metrics_dir.exists():
        raise FileNotFoundError(f"Missing metrics directory: {metrics_dir}")

    catalogue = generate_metrics_catalogue(metrics_dir)
    files = sorted(
        f"../data/metrics/{path.name}"
        for path in metrics_dir.iterdir()
        if path.is_file() and path.name.lower().endswith("_metrics.json")
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics_base_dirs": DEFAULT_METRICS_BASE_DIRS,
        "metrics_files": files,
        "metrics_catalogue": f"../data/metrics/{catalogue.name}",
    }

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote catalogue {catalogue} and {catalogue.name}.gz")
    print(f"Wrote {len(files)} entries to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate the read-only Stage 3D.6 final assessment package."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiments.final_assessment import ROOT, assemble, write_assessment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/numerical_diagnostics/final_assessment")
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    data = assemble(ROOT)
    write_assessment(data, out)
    print(f"Wrote Stage 3D.6 assessment to {out}")
    print(f"Source artifact integrity verified: {data['summary']['integrity'].get('source_integrity_verified')}")
    for row in data["readiness_rows"]:
        print(f"{row['model']}: {row['readiness_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

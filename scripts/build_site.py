"""Assemble the public site: verify site/bundle, then copy the web app build and bundle to dist/.

Build the web app first (npm run build in web/). Run with:
uv run python scripts/build_site.py [--out dist]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from systokardia.core.errors import SystokardiaError
from systokardia.publish import assemble_site

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    """Build the site directory; print the error and return 1 if the bundle does not verify."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", type=Path, default=ROOT / "web" / "dist")
    parser.add_argument("--bundle", type=Path, default=ROOT / "site" / "bundle")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    try:
        count = assemble_site(args.static, args.bundle, args.out)
    except SystokardiaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {count} files to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

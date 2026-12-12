"""Write tests/vectors/canonical_json.json from the Python canonical-JSON implementation.

Run with: uv run python scripts/make_canonical_vectors.py
"""

from __future__ import annotations

from pathlib import Path

from systokardia.publish.vectors import render

TARGET = Path(__file__).resolve().parent.parent / "tests" / "vectors" / "canonical_json.json"


def main() -> None:
    """Regenerate the vector file."""
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()

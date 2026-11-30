"""Assemble the dependency-free static demo into dist/."""

import json
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "demo"
OUTPUT = ROOT / "dist"
EXAMPLES = ROOT / "data/demo/examples.json"


def main() -> None:
    payload = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or len(payload.get("examples", [])) != 5:
        raise ValueError("Expected five verified demo examples with schema version 1")
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "data").mkdir(exist_ok=True)
    for name in ("index.html", "styles.css", "app.js", "favicon.svg"):
        copy2(SOURCE / name, OUTPUT / name)
    copy2(EXAMPLES, OUTPUT / "data/examples.json")
    print(f"Built static demo at {OUTPUT}")


if __name__ == "__main__":
    main()

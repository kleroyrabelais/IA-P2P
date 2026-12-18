"""Génère ou vérifie le schéma publié de l'enveloppe de contrôle v1 (T-318)."""
import argparse
import json
from pathlib import Path

from p2pinfer.control import schema

TARGET = Path(__file__).resolve().parents[1] / "schemas" / "control-v1.schema.json"


def render():
    return json.dumps(schema(), indent=2, ensure_ascii=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="échouer si le fichier publié diffère")
    args = parser.parse_args(argv)
    if args.check:
        if not TARGET.is_file() or TARGET.read_text(encoding="utf-8") != render():
            raise SystemExit("schéma publié différent du code")
        return
    TARGET.write_text(render(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

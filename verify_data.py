"""Check every file in an extracted article-data distribution."""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    root = parser.parse_args().data.resolve()
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise SystemExit(f"Missing or invalid file: {name}")
        with path.open("rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch: {name}")
    print(f"Verified {len(lines)} files.")


if __name__ == "__main__":
    main()

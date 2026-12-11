"""只給樣本卡驗證掛載與壞樣本用。"""

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-root", required=True, type=Path)
    args = parser.parse_args()
    return int((args.scan_root / "STOP").is_file())


if __name__ == "__main__":
    raise SystemExit(main())

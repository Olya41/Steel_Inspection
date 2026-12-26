"""Записать кадр АКИП-4129 с объёмом воды в имени CSV."""

import argparse
from pathlib import Path
import re
import sys


from barkhausen.acquisition.akip4129 import main as record_akip


DATA_DIR = Path("data/water")
UNIT_NAMES = {"ml": "мл", "kg": "кг"}


def volume_suffix(text, unit="ml"):
    label = UNIT_NAMES[unit]
    match = re.fullmatch(rf"([0-9]+(?:[.,][0-9]+)?)\s*(?:{unit}|{label})?", text.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"Укажите значение в {label}, например 2.5.")
    return f"{match[1].replace(',', '.')}{unit}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amount", help="масса в кг или объём в мл")
    parser.add_argument("--unit", choices=UNIT_NAMES, default="kg")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        suffix = volume_suffix(args.amount, args.unit)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    capture_args = ["--csv-only", "--output-dir", str(args.output_dir)]
    if args.config is not None:
        capture_args.extend(("--config", str(args.config)))
    return record_akip(capture_args, filename_suffix=f"_{suffix}")


if __name__ == "__main__":
    sys.exit(main())

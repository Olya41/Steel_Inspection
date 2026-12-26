"""Локальные настройки скриптов измерений на Python 3.11+."""

from pathlib import Path
from sys import float_info
import tomllib


SETTINGS_PATH = Path("settings.toml")


def read_settings(parser, path):
    location = path or SETTINGS_PATH
    try:
        with location.open("rb") as source:
            data = tomllib.load(source)
    except FileNotFoundError as error:
        if path is not None:
            parser.error(str(error))
        data = {}
    except (OSError, ValueError) as error:
        parser.error(f"{location}: {error}")
    return location, data


def read_table(parser, location, data, name, expected, *, nonnegative=()):
    table = data.get(name, {})
    if not isinstance(table, dict):
        parser.error(f"{location}: [{name}] должна быть таблицей TOML.")
    for key, value in table.items():
        types = expected.get(key)
        if types is None:
            parser.error(f"{location}: неизвестный параметр {name}.{key}.")
        if types == (str,):
            if not isinstance(value, str) or not value.strip():
                parser.error(f"{location}: {name}.{key} должен быть непустой строкой.")
        elif key in nonnegative:
            if type(value) not in types or not 0 <= value <= float_info.max:
                parser.error(f"{location}: {name}.{key} должен быть неотрицательным числом нужного типа.")
        elif type(value) not in types or not 0 < value <= float_info.max:
            parser.error(f"{location}: {name}.{key} должен быть положительным числом нужного типа.")
    return table


def load_settings(parser, path, section, **fields):
    """Вернуть настройки USBTMC Hantek и выбранного скрипта."""
    location, data = read_settings(parser, path)
    hantek = read_table(parser, location, data, "hantek", {"usb_timeout_ms": (int,), "min_rate_hz": (int, float)})
    if "usb_timeout_ms" in hantek and not 100 <= hantek["usb_timeout_ms"] <= 0xFFFFFFFF:
        parser.error(f"{location}: hantek.usb_timeout_ms должен быть от 100 до 4294967295 мс (USBTMC).")
    return hantek, read_table(parser, location, data, section, fields)

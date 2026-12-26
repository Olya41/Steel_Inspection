"""Сравнить распределения пиков шума CH2 для разных объёмов воды."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np


from barkhausen.analysis.pulse_distributions import DEFAULT_GAP_MS, measure, plt, save_plot
from barkhausen.experiments.water.capture import DATA_DIR, UNIT_NAMES


INTERVALS = {"ml": 1000, "kg": 1}


def excitation_frequency(data_dir):
    path = data_dir / "data.txt"
    if not path.exists():
        raise ValueError(f"В {data_dir.name} нет data.txt с частотой. Укажите её через --frequency-hz.")
    match = re.search(r"^\s*F\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*(?:Hz|Гц)\s*$",
                      path.read_text(encoding="utf-8-sig"), re.IGNORECASE | re.MULTILINE)
    if match is None:
        raise ValueError(f"{path.name}: ожидается строка вида F = 10 Hz.")
    return float(match[1].replace(",", "."))


def find_recordings(data_dir, *, unit="ml"):
    pattern = re.compile(rf"_([0-9]+(?:[.,][0-9]+)?){unit}\.csv$", re.IGNORECASE)
    groups = {}
    for path in sorted(data_dir.glob("akip4129_*.csv")):
        match = pattern.search(path.name)
        if match is None:
            print(f"Пропущен файл без суффикса {unit}: {path.name}", file=sys.stderr)
            continue
        volume = float(match[1].replace(",", "."))
        groups.setdefault(volume, []).append(path)
    if not groups:
        raise ValueError(f"В {data_dir} нет записей с суффиксом {unit}.")
    return dict(sorted(groups.items()))


def select_recordings(groups, *, interval_size=INTERVALS["ml"]):
    selected = {}
    for volume, files in sorted(groups.items()):
        interval = int(volume // interval_size)
        selected.setdefault(interval, (volume, files[0]))
    return list(selected.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с CSV измерений")
    parser.add_argument("--output", type=Path, help="куда сохранить PNG")
    parser.add_argument("--unit", choices=UNIT_NAMES, default="kg")
    parser.add_argument("--one-per-interval", action="store_true", help="одно измерение на 1 кг или 1 л")
    parser.add_argument("--linear", action="store_true", help="линейная шкала частоты превышений")
    parser.add_argument("--frequency-hz", type=float, help="частота возбуждения, Гц, по умолчанию из data.txt")
    parser.add_argument("--threshold-mv", type=float, default=1.5, help="порог пиков шума CH2, мВ")
    parser.add_argument("--merge-ms", type=float, default=DEFAULT_GAP_MS, help="максимальная пауза внутри события, мс")
    parser.add_argument("--bin-mv", type=float, default=0.1, help="ширина интервала гистограммы, мВ")
    parser.add_argument("--max-amplitude-mv", type=float, default=3,
                        help="правая граница оси амплитуды, мВ")
    parser.add_argument("--minimum", type=float, help="нижняя граница массы или объёма в единицах --unit")
    args = parser.parse_args(argv)
    data_dir, unit = args.data_dir, args.unit
    label, interval_size = UNIT_NAMES[unit], INTERVALS[unit]
    series_label = "при разной массе воды" if unit == "kg" else "при разных объёмах воды"
    show_all = not args.one_per_interval
    try:
        frequency = args.frequency_hz if args.frequency_hz is not None else excitation_frequency(data_dir)
        if (not np.isfinite((frequency, args.threshold_mv, args.bin_mv, args.merge_ms)).all()
                or frequency < 0 or args.threshold_mv <= 0 or args.bin_mv <= 0 or args.merge_ms < 0):
            raise ValueError("Частота и пауза должны быть неотрицательными, порог и ширина интервала — положительными.")
        if args.max_amplitude_mv is not None and (
            not np.isfinite(args.max_amplitude_mv) or args.max_amplitude_mv <= args.threshold_mv
        ):
            raise ValueError("Правая граница оси амплитуды должна быть больше порога.")
        groups = find_recordings(data_dir, unit=unit)
        minimum = args.minimum
        suffix = ""
        if minimum is not None:
            if not np.isfinite(minimum) or minimum < 0:
                raise ValueError("Нижняя граница должна быть неотрицательной.")
            groups = {volume: files for volume, files in groups.items() if volume >= minimum}
            if not groups:
                raise ValueError(f"Нет записей от {minimum:g} {label}.")
            suffix = f"_from_{minimum:g}{unit}"
        selected = groups if show_all else {volume: [path] for volume, path in
                                           select_recordings(groups, interval_size=interval_size)}
        labels = {volume: f"{volume:g} {label}" for volume in selected}
        colors = dict(zip(labels.values(), plt.get_cmap("turbo")(np.linspace(0.06, 0.94, len(labels)))))
        records = [measure(path, labels[volume], repeat, frequency, args.threshold_mv, args.merge_ms)
                   for volume, files in selected.items() for repeat, path in enumerate(files, 1)]
        output = args.output or Path("results/water") / f"noise_distributions{suffix}.png"
        volume_label = f"от {minimum:g} {label}" if minimum is not None else series_label
        title = f"Пики шума CH2 {volume_label} · возбуждение {frequency:g} Гц"
        save_plot(output, records, frequency, args.threshold_mv, args.merge_ms, args.bin_mv,
                  colors=colors, title=title, show_repeat=show_all, log_tail=not args.linear,
                  max_amplitude_mv=args.max_amplitude_mv)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка анализа шума: {error}\n")
    detail = f"{len(labels)} значений" if show_all else f"интервалы по {interval_size} {label}"
    print(f"Построено кривых: {len(records)} · {detail}.\n{output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

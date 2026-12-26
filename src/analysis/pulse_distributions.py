"""Сравнить распределения амплитуд импульсов CH2 на одной частоте возбуждения."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

from matplotlib.lines import Line2D
import numpy as np


from barkhausen.analysis.events import (
    DEFAULT_GAP_MS, REPEAT_MARKERS, REPEAT_STYLES, detect_pulses, plot_tail, plt, sample_colors,
)
from barkhausen.waveform import subtract_excitation


DATA_DIR = Path("data/barkhausen")
OUTPUT_DIR = Path("results/pulses")
FILENAME = re.compile(r"akip4129_\d{8}_\d{6}_\d+_(\d+)(?:Гц|Hz)\.csv", re.IGNORECASE)
DEFAULT_THRESHOLD_MV = 8.0
DEFAULT_BIN_MV = 0.5


@dataclass(frozen=True)
class Distribution:
    sample: str
    repeat: int
    duration_s: float
    amplitudes: np.ndarray


def find_recordings(data_dir, frequency):
    recordings = {}
    available = set()
    for path in sorted(data_dir.glob("*/akip4129_*.csv")):
        match = FILENAME.fullmatch(path.name)
        if match is None:
            print(f"Пропущен файл без частоты в имени: {path.relative_to(data_dir)}", file=sys.stderr)
            continue
        nominal = int(match[1])
        available.add(nominal)
        if nominal == frequency:
            recordings.setdefault(path.parent.name, []).append(path)
    if not recordings:
        frequencies = ", ".join(map(str, sorted(available))) or "нет"
        raise ValueError(f"В {data_dir} нет записей на {frequency} Гц. Доступные частоты, Гц: {frequencies}.")
    return recordings


def measure(path, sample, repeat, frequency, threshold_mv, merge_ms):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 3 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f"В {path} нужны числовые столбцы времени, CH1 и CH2.")
    time, *channels = data.T
    intervals = np.diff(time)
    step = float(np.median(intervals))
    if step <= 0 or not np.allclose(intervals, step, rtol=1e-5, atol=1e-12):
        raise ValueError(f"В {path} неравномерная временная сетка.")

    if frequency:
        channels, _ = subtract_excitation(time, np.asarray(channels), step, frequency, path.name)
    coil_mv = 1000 * channels[1]
    pulses = detect_pulses(coil_mv - np.median(coil_mv), step, threshold_mv, merge_ms)
    return Distribution(sample, repeat, len(time) * step, np.asarray([abs(pulse.peak_mv) for pulse in pulses]))


def save_plot(path, records, frequency, threshold_mv, merge_ms, bin_mv, *,
              colors=None, title=None, show_repeat=True, log_tail=True, max_amplitude_mv=None):
    if colors is None:
        colors = sample_colors({frequency: records})
        colors["воздух"] = "#202326"
    maximum = max((record.amplitudes.max() for record in records if record.amplitudes.size), default=threshold_mv)
    bin_count = max(1, int(np.ceil((maximum - threshold_mv) / bin_mv)))
    bins = threshold_mv + bin_mv * np.arange(bin_count + 1)
    legend_columns = min(4, len(records))
    legend_height = 0.24 * ((len(records) + legend_columns - 1) // legend_columns) + 0.25
    fig = plt.figure(figsize=(13, 4.8 + legend_height), layout="constrained")
    try:
        grid = fig.add_gridspec(2, 2, height_ratios=(4, legend_height))
        histogram = fig.add_subplot(grid[0, 0])
        tail = fig.add_subplot(grid[0, 1], sharex=histogram)
        legend = fig.add_subplot(grid[1, :])
        legend.set_axis_off()
        handles = []
        for record in records:
            color = colors[record.sample]
            style = REPEAT_STYLES[(record.repeat - 1) % len(REPEAT_STYLES)]
            marker = REPEAT_MARKERS[(record.repeat - 1) % len(REPEAT_MARKERS)]
            count = len(record.amplitudes)
            sample = record.sample.replace("_", " ")
            sample_label = f"{sample} · №{record.repeat}" if show_repeat else sample
            label = f"{sample_label} ({count})"
            handles.append(Line2D([], [], color=color, ls=style, lw=1.6, marker=marker, markersize=4, label=label))
            if count:
                counts, _ = np.histogram(record.amplitudes, bins=bins)
                histogram.stairs(100 * counts / count, bins, color=color, ls=style, linewidth=1.6)
                plot_tail(tail, record.amplitudes, record.duration_s, threshold_mv, color, style, marker)

        histogram.set(title="Распределение импульсов", xlabel="Пиковая амплитуда, мВ",
                      ylabel="Доля импульсов в интервале, %", ylim=(0, None))
        tail.set(title="Частота превышений", xlabel="Пиковая амплитуда A, мВ",
                 ylabel="События с амплитудой ≥ A, 1/с")
        if maximum <= threshold_mv:
            histogram.text(0.5, 0.5, "Пороговых событий нет", ha="center", transform=histogram.transAxes)
        elif log_tail:
            tail.set_yscale("log")
        if not log_tail:
            tail.set_ylim(bottom=0)
        for axis in (histogram, tail):
            axis.set_xlim(bins[0], bins[-1] if max_amplitude_mv is None else max_amplitude_mv)
            axis.grid(color="0.88", linewidth=0.7)
            axis.spines[["right", "top"]].set_visible(False)
        legend.legend(handles=handles, loc="center", ncol=legend_columns, fontsize=8, frameon=False)
        frequency_label = f"возбуждение {frequency:g} Гц" if frequency else "0 Гц · без возбуждения"
        title = title or f"Амплитуды импульсов CH2 · {frequency_label}"
        method = " · основная гармоника вычтена" if frequency else ""
        fig.suptitle(f"{title}\n"
                     f"Порог {threshold_mv:g} мВ · паузы до {merge_ms:g} мс объединены{method}",
                     fontsize=13)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=175, facecolor="white")
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frequency", type=int, help="частота возбуждения из имени записи, Гц")
    parser.add_argument("--threshold-mv", type=float, default=DEFAULT_THRESHOLD_MV, help="порог модуля CH2, мВ")
    parser.add_argument("--merge-ms", type=float, default=DEFAULT_GAP_MS, help="максимальная пауза внутри события, мс")
    parser.add_argument("--bin-mv", type=float, default=DEFAULT_BIN_MV, help="ширина интервала гистограммы, мВ")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с подкаталогами материалов")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="куда сохранить график")
    args = parser.parse_args(argv)
    limits = (args.threshold_mv, args.merge_ms, args.bin_mv)
    if (args.frequency < 0 or not np.isfinite(limits).all()
            or args.threshold_mv <= 0 or args.merge_ms < 0 or args.bin_mv <= 0):
        parser.error("Частота и пауза должны быть неотрицательными, порог и ширина интервала — положительными.")

    try:
        recordings = find_recordings(args.data_dir, args.frequency)
        records = [
            measure(path, sample, repeat, args.frequency, args.threshold_mv, args.merge_ms)
            for sample, paths in recordings.items()
            for repeat, path in enumerate(paths, 1)
        ]
        path = args.output_dir / f"pulse_amplitudes_{args.frequency}hz.png"
        save_plot(path, records, args.frequency, args.threshold_mv, args.merge_ms, args.bin_mv)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка анализа импульсов: {error}\n")
    print(f"{len(records)} записей · {len(recordings)} образцов и контролей.\n{path.resolve()}")


if __name__ == "__main__":
    main()

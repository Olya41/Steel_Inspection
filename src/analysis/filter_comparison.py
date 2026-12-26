"""Сравнить распределения CH2 до и после ФВЧ при одинаковом фазовом вычитании."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from barkhausen.analysis.excitation import (
    COLORS, DATA_DIR, TRIM_S, Recording, detect_pulses, distribution_figure, frequency_groups,
    highpass, input_recordings, load_record, phase_subtract, plt, save_figure, write_csv,
)


MODES = {"no_highpass": "Без ФВЧ", "hp300": "ФВЧ 300 Гц"}
VOLT_BINS = np.linspace(-128, 128, 1025)
DEFAULT_OUTPUT = Path("results/filter_comparison")


@dataclass
class Distribution:
    rec: Recording
    stats: dict
    volt_counts: np.ndarray
    peaks: np.ndarray


def measure_pair(rec):
    time, ref, raw, step, quality = load_record(rec)
    if quality["nonfinite_rows"] or not quality["uniform_time"]:
        raise ValueError(f"{rec.name}: есть пропуски или временная сетка неравномерна.")
    residual = phase_subtract(time, ref, raw, step, rec.hz)[0].residual if rec.hz else raw
    filtered = highpass(residual, 300, 1 / step, None)
    # Общий интервал обработки сохраняет одинаковое количество отсчётов по обе стороны.
    trim = int(np.ceil(TRIM_S / step))
    if len(residual) <= 2 * trim:
        raise ValueError(f"{rec.name}: запись слишком коротка для обрезки краёв.")
    pair = {}
    for mode, signal in zip(MODES, (residual, filtered)):
        x = signal[trim:-trim]
        counts, _ = np.histogram(x, bins=VOLT_BINS)
        if int(counts.sum()) != len(x):
            raise ValueError(f"{rec.name}: диапазон гистограммы не охватывает все отсчёты.")
        peaks = np.asarray([abs(event.peak_mv) for event in detect_pulses(x, step, 8, .3)])
        duration = len(x) * step
        p95, p99, p999 = np.quantile(np.abs(x), [.95, .99, .999])
        stats = dict(duration_s=duration, sample_count=len(x), mean_mv=np.mean(x),
                     rms_mv=np.sqrt(np.mean(x ** 2)), std_mv=np.std(x, ddof=1),
                     abs_p95_mv=p95, abs_p99_mv=p99, abs_p999_mv=p999,
                     fraction_gt_8mv=np.mean(np.abs(x) > 8),
                     event_count=len(peaks), event_rate_hz=len(peaks) / duration)
        pair[mode] = Distribution(rec, stats, counts, peaks)
    return pair


def paired_voltage(sample, groups, voltage_limits, output, *, english=False):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4), layout="constrained")
    widths = np.diff(VOLT_BINS)
    titles = {"no_highpass": "No high-pass filter", "hp300": "300 Hz high-pass filter"} if english else MODES
    unit = "Hz" if english else "Гц"
    xlabel = "CH2 voltage (mV)" if english else "Напряжение CH2, мВ"
    for (mode, group), axis in zip(groups.items(), axes):
        for hz, rows in group.items():
            n = sum(r.stats["sample_count"] for r in rows)
            counts = sum(r.volt_counts for r in rows)
            density = np.where(counts > 0, counts / (n * widths), np.nan)
            axis.stairs(density, VOLT_BINS, baseline=None, color=COLORS[hz], label=f"{hz} {unit}")
        axis.set(title=titles[mode], xlabel=xlabel,
                 yscale="log", xlim=voltage_limits)
        axis.grid(alpha=.22)
        axis.legend(frameon=False, ncol=2)
    axes[0].set_ylabel("Probability density (1/mV)" if english else "Плотность вероятности, 1/мВ")
    if not english:
        fig.suptitle(f"{sample.replace('_', ' ')} · мгновенное напряжение CH2")
        fig.supxlabel("При 1, 3 и 10 Гц средний период вычтен в обоих вариантах. При 0 Гц вычитания нет.")
    save_figure(fig, output, f"{sample}_instantaneous_comparison")


def draw_sample(sample, modes, output):
    entries = [r for records in modes.values() for r in records]
    nonempty = np.flatnonzero(sum(r.volt_counts for r in entries))
    limits = (VOLT_BINS[nonempty[0]], VOLT_BINS[nonempty[-1] + 1])
    max_peak = max((r.peaks.max() for r in entries if r.peaks.size), default=8.)
    groups = {mode: frequency_groups(records) for mode, records in modes.items()}
    paired_voltage(sample, groups, limits, output / "side_by_side")
    for mode, group in groups.items():
        distribution_figure(group, VOLT_BINS, output / mode, sample, filter_label=MODES[mode],
                            common_peak_max=max_peak, common_voltage_limits=limits, export_rates=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    data_dir = args.data_dir.resolve()
    if output == data_dir or data_dir in output.parents:
        parser.error("Папка результатов должна лежать отдельно от исходных записей.")
    for subdir in (*MODES, "side_by_side"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    by_sample = defaultdict(lambda: {mode: [] for mode in MODES})
    rows = []
    records = input_recordings(data_dir)
    for i, rec in enumerate(records, 1):
        for mode, result in measure_pair(rec).items():
            by_sample[rec.sample][mode].append(result)
            rows.append(dict(**rec.keys(), filter=mode, **result.stats))
        if i % 14 == 0 or i == len(records):
            print(f"Обработано {i}/{len(records)} записей", flush=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    for sample, modes in sorted(by_sample.items()):
        draw_sample(sample, modes, output)
    write_csv(output / "comparison_by_record.csv", rows)
    (output / "README.md").write_text(
        "# Распределения CH2 с ФВЧ и без ФВЧ\n\n"
        "В обоих вариантах для 1, 3 и 10 Гц вычитается средняя форма периода по фазе CH1. "
        "При 0 Гц фазового вычитания нет. Используются одинаковые интервалы отсчётов, "
        "шаг гистограмм мгновенного напряжения 0,25 мВ, порог событий 8 мВ и пауза 0,3 мс. "
        "В варианте без ФВЧ у воздуха и других записей при 0 Гц сохраняется постоянное смещение CH2.\n\n"
        "- [Мгновенные значения рядом, общие оси](side_by_side/)\n"
        "- [Все пять панелей до ФВЧ](no_highpass/)\n"
        "- [Все пять панелей после ФВЧ 300 Гц](hp300/)\n"
        "- [Числа для каждого исходного CSV](comparison_by_record.csv)\n",
        encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()

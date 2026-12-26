"""Построить среднюю пиковую амплитуду CH1 − CH2 в зависимости от координаты."""

import argparse
from collections import defaultdict
from fcntl import flock, LOCK_EX
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import matplotlib
import numpy as np


from barkhausen.waveform import fit_sinusoid_frequency, window_amplitudes


DATA_DIR = Path("data/distance")
REFERENCE_COORDINATES = (3.9, 10.0)
COORDINATE = re.compile(r"_([+-]?[0-9]+(?:[.,][0-9]+)?)cm\.csv$", re.IGNORECASE)
RAW_HEADER = "Time [s],CH1 [V],CH2 [V]"
SERIES_HEADER = f"Frame,{RAW_HEADER}"


def has_series(data_dir):
    for path in data_dir.glob("*.csv"):
        if COORDINATE.search(path.name):
            with path.open(encoding="utf-8-sig") as source:
                if source.readline().strip() == SERIES_HEADER:
                    return True
    return False


def read_frames(path):
    with path.open(encoding="utf-8-sig") as source:
        header = source.readline().strip()
        if header not in (RAW_HEADER, SERIES_HEADER):
            raise ValueError(f"{path.name}: нужны столбцы времени, CH1 и CH2.")
        data = np.loadtxt(source, delimiter=",", ndmin=2)
    if header == RAW_HEADER:
        yield 1, data
        return
    if data.shape[1] != 4 or len(data) == 0:
        raise ValueError(f"{path.name}: нет корректных кадров.")
    starts = np.r_[0, np.flatnonzero(data[1:, 0] != data[:-1, 0]) + 1]
    if not np.array_equal(data[starts, 0], np.arange(1, len(starts) + 1)):
        raise ValueError(f"{path.name}: номера кадров должны идти подряд с единицы.")
    for frame, (start, stop) in enumerate(zip(starts, np.r_[starts[1:], len(data)]), 1):
        yield frame, data[start:stop, 1:]


def waveform_columns(data, filename):
    if data.shape[1] != 3 or len(data) < 16 or not np.isfinite(data).all():
        raise ValueError(f"{filename}: недостаточно корректных отсчётов.")
    time, ch1, ch2 = data.T
    intervals = np.diff(time)
    step = float(np.median(intervals))
    if step <= 0 or not np.allclose(intervals, step, rtol=1e-5, atol=1e-12):
        raise ValueError(f"{filename}: время должно идти с равномерным шагом.")
    return time, ch1, ch2, step


def measure_amplitude(data, filename):
    time, ch1, ch2, step = waveform_columns(data, filename)
    frequency = fit_sinusoid_frequency(time, ch1, step)
    _, amplitude, _ = window_amplitudes(ch1 - ch2, step, frequency)
    amplitude_mv = amplitude * 1000
    return float(amplitude_mv.mean()), float(amplitude_mv.var())


def summarize(data_dir, *, per_csv):
    groups = defaultdict(list)
    for path in sorted(data_dir.glob("*.csv")):
        if path.name == "rms_ratio_by_file.csv":
            continue
        match = COORDINATE.search(path.name)
        if match is None:
            print(f"Пропущен CSV без координаты: {path.name}", file=sys.stderr)
            continue
        coordinate = float(match[1].replace(",", "."))
        key = (coordinate, path.name if per_csv else "")
        groups[key].extend(measure_amplitude(data, path.name) for _, data in read_frames(path))
    if not groups:
        raise ValueError(f"В {data_dir} нет CSV с координатой в имени.")

    summary = []
    for (coordinate, _), readings in sorted(groups.items()):
        means, variances = np.asarray(readings).T
        # Повторы имеют равный вес. Учитываем разброс по времени и между средними повторов.
        scatter = np.sqrt(variances.mean() + means.var())
        amplitude = np.sqrt(np.mean(means ** 2)) if per_csv else means.mean()
        summary.append((coordinate, float(amplitude), float(scatter), len(readings)))
    return summary


def save_plot(path, summary, *, per_csv):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coordinates, means, scatter, _ = np.asarray(summary).T
    fig, axis = plt.subplots(figsize=(9.5, 5), layout="constrained")
    pending = None
    try:
        for coordinate in REFERENCE_COORDINATES:
            axis.axvline(coordinate, color="0.45", linestyle="--", linewidth=1.1, zorder=1)
            label = f"{coordinate:.1f}".replace(".", ",") + " см"
            axis.text(coordinate, 0.99, label, transform=axis.get_xaxis_transform(),
                      ha="center", va="top", fontsize=9, color="0.35",
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})

        if not per_csv:
            axis.errorbar(coordinates, means, yerr=scatter, fmt="o-", color="#215ca0",
                          lw=1.3, elinewidth=1.15, capsize=4, zorder=2)
            axis.set_title("Точки — среднее по времени, планки — ±1 стандартное отклонение", fontsize=10)
        else:
            axis.scatter(coordinates, means, color="#215ca0", s=32, zorder=2)
        ylabel = ("RMS пиковых амплитуд CH1 − CH2, мВ" if per_csv
                  else "Средняя пиковая амплитуда CH1 − CH2, мВ")
        axis.set(xlabel="Координата датчика, см", ylabel=ylabel)
        axis.grid(axis="y", color="0.88", linewidth=0.7)
        axis.margins(y=0.15)
        fig.suptitle("Амплитуда сигнала в зависимости от координаты датчика", fontsize=14)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".png.part", delete=False) as image:
            pending = Path(image.name)
            fig.savefig(image, format="png", dpi=180, facecolor="white")
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с CSV измерений")
    args = parser.parse_args(argv)
    try:
        directory = os.open(args.data_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            flock(directory, LOCK_EX)
            per_csv = has_series(args.data_dir)
            summary = summarize(args.data_dir, per_csv=per_csv)
            path = args.data_dir / "amplitude_vs_distance.png"
            save_plot(path, summary, per_csv=per_csv)
        finally:
            os.close(directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка анализа амплитуды: {error}\n")
    for coordinate, mean, scatter, count in summary:
        print(f"{coordinate:g} см · {mean:.3f} ± {scatter:.3f} мВ · записей: {count}")
    print(path.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())

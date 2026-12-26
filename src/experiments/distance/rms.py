"""Построить RMS(CH1 − CH2) и отношение RMS по координате датчика."""

import argparse
from collections import defaultdict
import csv
from fcntl import flock, LOCK_EX
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import matplotlib
import numpy as np

from barkhausen.experiments.distance.amplitude import (
    COORDINATE, DATA_DIR, REFERENCE_COORDINATES, has_series, read_frames, waveform_columns,
)
from barkhausen.waveform import spectral_period


TABLE_NAME = "rms_ratio_by_file.csv"
BLOCKS = 10


class Reading(NamedTuple):
    coordinate_cm: float
    file: str
    rms_ch1_minus_ch2_V: float
    rms_ch2_V: float
    rms_ratio: float
    samples: int
    sample_rate_hz: float
    ch1_spectral_peak_hz: float | None
    rms_difference_block_sd_V: float
    rms_ratio_block_sd: float
    source_version: str
    frame: int = 1


def measure_channels(ch1, ch2, step, coordinate, filename, version="", frame=1):
    squares = np.column_stack(((ch1 - ch2) ** 2, ch2 ** 2))
    difference_rms, ch2_rms = np.sqrt(squares.mean(axis=0))
    block_difference, block_ch2 = np.sqrt([block.mean(axis=0) for block in np.array_split(squares, BLOCKS)]).T
    if np.any(block_ch2 == 0):
        raise ValueError(f"{filename}, кадр {frame}: RMS(CH2) равен нулю в одном или нескольких участках.")
    ratio_sd = np.std(block_difference / block_ch2, ddof=1)
    difference_sd = np.std(block_difference, ddof=1)
    period = spectral_period(ch1[:131072])
    frequency = 1 / (period * step) if period is not None else None
    return Reading(coordinate, filename, difference_rms, ch2_rms, difference_rms / ch2_rms,
                   len(ch1), 1 / step, frequency, difference_sd, ratio_sd, version, frame)


def source_version(path):
    info = path.stat()
    return f"{info.st_size}:{info.st_mtime_ns}"


def load_previous(table):
    try:
        with table.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) not in (Reading._fields, Reading._fields[:-1]):
                return {}
            rows = defaultdict(list)
            for row in reader:
                peak = row["ch1_spectral_peak_hz"]
                reading = Reading(float(row["coordinate_cm"]), row["file"], float(row["rms_ch1_minus_ch2_V"]),
                                  float(row["rms_ch2_V"]), float(row["rms_ratio"]), int(row["samples"]),
                                  float(row["sample_rate_hz"]), float(peak) if peak else None,
                                  float(row["rms_difference_block_sd_V"]), float(row["rms_ratio_block_sd"]),
                                  row["source_version"], int(row.get("frame", 1)))
                rows[reading.file].append(reading)
            return rows
    except (FileNotFoundError, TypeError, ValueError):
        return {}


def collect(data_dir, *, allow_empty=False):
    previous = load_previous(data_dir / TABLE_NAME)
    rows = []
    for path in sorted(data_dir.glob("*.csv")):
        if path.name == TABLE_NAME:
            continue
        match = COORDINATE.search(path.name)
        if match is None:
            raise ValueError(f"{path.name}: укажите координату в имени CSV, например _2.5cm.csv.")
        coordinate = float(match[1].replace(",", "."))
        version = source_version(path)
        old = previous.get(path.name, [])
        if old and all(row.source_version == version for row in old):
            rows.extend(old)
        else:
            for frame, data in read_frames(path):
                _, ch1, ch2, step = waveform_columns(data, path.name)
                rows.append(measure_channels(ch1, ch2, step, coordinate, path.name, version, frame))
    if not rows and not allow_empty:
        raise ValueError(f"В {data_dir} нет CSV с записями.")
    return sorted(rows)


def save_plot(path, coordinates, values, errors, *, ylabel, title, show_coordinates=False, show_errors=True):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ticks = sorted(set(coordinates)) if show_coordinates else []
    width = max(9.5, min(19, 0.30 * len(ticks)))
    fig, axis = plt.subplots(figsize=(width, 5), layout="constrained")
    pending = None
    try:
        for coordinate in REFERENCE_COORDINATES:
            axis.axvline(coordinate, color="0.5", linestyle="--", linewidth=1)
        if show_errors:
            axis.errorbar(coordinates, values, yerr=errors, fmt="o", markersize=5,
                          color="#215ca0", elinewidth=1, capsize=3, zorder=3)
            fig.supxlabel(f"Одна точка — один кадр · планки — ±1 стандартное отклонение по {BLOCKS} участкам", fontsize=9)
        else:
            axis.scatter(coordinates, values, color="#215ca0", s=25, zorder=3)
        axis.set(xlabel="Координата датчика, см", ylabel=ylabel, title=title)
        if show_coordinates:
            axis.set_xticks(ticks, [f"{coordinate:g}".replace(".", ",") for coordinate in ticks],
                            rotation=90, fontsize=8)
        axis.grid(axis="y", color="0.88", linewidth=0.7)
        with NamedTemporaryFile(dir=path.parent, suffix=".png.part", delete=False) as image:
            pending = Path(image.name)
            fig.savefig(image, format="png", dpi=180, facecolor="white")
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
        plt.close(fig)


def pooled_rms(rows):
    samples = [row.samples for row in rows]
    rms_values = np.array([(row.rms_ch1_minus_ch2_V, row.rms_ch2_V) for row in rows])
    return np.sqrt(np.average(rms_values ** 2, weights=samples, axis=0))


def save_rms_plots(data_dir, rows, *, per_csv):
    if per_csv:
        files = defaultdict(list)
        for row in rows:
            files[row.coordinate_cm, row.file].append(row)
        ordered = sorted(files)
        coordinates = [coordinate for coordinate, _ in ordered]
        difference_rms, ch2_rms = np.array([pooled_rms(files[key]) for key in ordered]).T
        differences = 1000 * difference_rms
        ratios = difference_rms / ch2_rms
        difference_errors = ratio_errors = None
    else:
        coordinates = [row.coordinate_cm for row in rows]
        differences = [1000 * row.rms_ch1_minus_ch2_V for row in rows]
        ratios = [row.rms_ratio for row in rows]
        difference_errors = [1000 * row.rms_difference_block_sd_V for row in rows]
        ratio_errors = [row.rms_ratio_block_sd for row in rows]
    difference_plot = data_dir / "rms_difference_vs_distance.png"
    save_plot(difference_plot, coordinates, differences, difference_errors,
              ylabel="RMS(CH1 − CH2), мВ", title="RMS(CH1 − CH2) от координаты датчика",
              show_coordinates=not per_csv, show_errors=not per_csv)
    ratio_plot = data_dir / "rms_ratio_vs_distance.png"
    save_plot(ratio_plot, coordinates, ratios, ratio_errors,
              ylabel="RMS(CH1 − CH2) / RMS(CH2)", title="Отношение RMS от координаты датчика",
              show_errors=not per_csv)


def save_rms_table(data_dir, rows):
    table = data_dir / TABLE_NAME
    with table.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(Reading._fields)
        writer.writerows(rows)


def update_plots(data_dir):
    rows = collect(data_dir)
    save_rms_plots(data_dir, rows, per_csv=has_series(data_dir))
    save_rms_table(data_dir, rows)
    print(f"{len(rows)} кадров.\n{(data_dir / 'rms_difference_vs_distance.png').resolve()}"
          f"\n{(data_dir / 'rms_ratio_vs_distance.png').resolve()}\n{(data_dir / TABLE_NAME).resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с CSV измерений")
    args = parser.parse_args(argv)
    try:
        directory = os.open(args.data_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            flock(directory, LOCK_EX)
            update_plots(args.data_dir)
        finally:
            os.close(directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка анализа RMS: {error}\n")


if __name__ == "__main__":
    main()

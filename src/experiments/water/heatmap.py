"""Построить тепловую карту частоты превышений пиков CH2 по массе воды."""

import argparse
from pathlib import Path

from matplotlib.colors import SymLogNorm
import numpy as np


from barkhausen.analysis.pulse_distributions import DEFAULT_GAP_MS, measure, plt
from barkhausen.experiments.water.capture import DATA_DIR
from barkhausen.experiments.water.distributions import excitation_frequency, find_recordings


THRESHOLD_MV = 1.5
MAX_AMPLITUDE_MV = 3.0
AMPLITUDE_STEP_MV = 0.025


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", action="store_true", help="сохранить только сглаженную карту на английском")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с CSV и data.txt")
    parser.add_argument("--frequency-hz", type=float, help="частота возбуждения, по умолчанию из data.txt")
    parser.add_argument("--max-mass-kg", type=float, help="верхняя граница массы на карте")
    parser.add_argument("--output", type=Path, help="куда сохранить PNG")
    args = parser.parse_args()
    frequency = args.frequency_hz if args.frequency_hz is not None else excitation_frequency(args.data_dir)
    if not np.isfinite(frequency) or frequency < 0:
        parser.error("Частота должна быть конечной и неотрицательной.")
    recordings = find_recordings(args.data_dir, unit="kg")
    if args.max_mass_kg is not None:
        if not np.isfinite(args.max_mass_kg) or args.max_mass_kg < 0:
            parser.error("Верхняя граница массы должна быть конечной и неотрицательной.")
        recordings = {mass: paths for mass, paths in recordings.items() if mass <= args.max_mass_kg}
    if len(recordings) < 2:
        raise ValueError("Для интерполяции нужны записи хотя бы двух масс.")
    masses = np.array(list(recordings))
    intervals = round((MAX_AMPLITUDE_MV - THRESHOLD_MV) / AMPLITUDE_STEP_MV)
    amplitudes = np.linspace(THRESHOLD_MV, MAX_AMPLITUDE_MV, intervals + 1)
    rates = []
    for mass, paths in recordings.items():
        runs = [measure(path, f"{mass:g} кг", repeat, frequency, THRESHOLD_MV, DEFAULT_GAP_MS)
                for repeat, path in enumerate(paths, 1)]
        peaks = np.sort(np.concatenate([run.amplitudes for run in runs]))
        counts = peaks.size - np.searchsorted(peaks, amplitudes, side="left")
        rates.append(counts / sum(run.duration_s for run in runs))
    rates = np.asarray(rates)

    positive = rates[rates > 0]
    minimum = float(positive.min()) if positive.size else 0.1
    maximum = max(float(rates.max()), minimum * 1.01)
    # Линейный участок возле нуля даёт плавный переход к нулевой частоте.
    norm = SymLogNorm(linthresh=minimum, vmin=0, vmax=maximum)

    # Линейная интерполяция частот сохраняет неотрицательность и убывание по A.
    dense_amplitudes = np.linspace(amplitudes[0], amplitudes[-1], 500)
    dense_masses = np.linspace(masses[0], masses[-1], 500)
    by_amplitude = np.array([np.interp(dense_amplitudes, amplitudes, row) for row in rates])
    dense_rates = np.array([np.interp(dense_masses, masses, column) for column in by_amplitude.T]).T

    if args.english:
        fig, smooth = plt.subplots(figsize=(8, 6), layout="constrained")
        axes = [smooth]
        xlabel, ylabel = "Peak amplitude A (mV)", "Water mass (kg)"
        mass_labels = [f"{mass:g}" for mass in masses]
        title = f"CH2 peak exceedance rate at {frequency:g} Hz excitation"
        rate_label = "Events with peak amplitude ≥ A (s⁻¹)"
        filename = "exceedance_rate_heatmap_en.png"
    else:
        fig, (measured, smooth) = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True,
                                               layout="constrained")
        axes = [measured, smooth]
        xlabel, ylabel = "Пиковая амплитуда A, мВ", "Масса воды, кг"
        mass_labels = [f"{mass:g}".replace(".", ",") for mass in masses]
        title = f"Частота превышений пиков CH2 · возбуждение {frequency:g} Гц"
        rate_label = "События с пиком ≥ A, 1/с"
        filename = "exceedance_rate_heatmap.png"
        amplitude_edges = np.r_[amplitudes - AMPLITUDE_STEP_MV / 2, amplitudes[-1] + AMPLITUDE_STEP_MV / 2]
        half_height = min(0.7, 0.45 * np.diff(masses).min())
        for mass, row in zip(masses, rates):
            measured.pcolormesh(amplitude_edges, (mass - half_height, mass + half_height),
                                row[np.newaxis, :], cmap="magma", norm=norm)
        measured.set_title("Измеренные массы")
        smooth.set_title("Линейная интерполяция между измерениями")
    heatmap = smooth.pcolormesh(dense_amplitudes, dense_masses, dense_rates,
                                cmap="magma", norm=norm, shading="nearest")
    axes[0].set(ylabel=ylabel, yticks=masses, yticklabels=mass_labels,
                xlim=(THRESHOLD_MV, MAX_AMPLITUDE_MV), ylim=(masses[0], masses[-1]))
    for axis in axes:
        axis.set_xlabel(xlabel)
    fig.suptitle(title)
    colorbar = fig.colorbar(heatmap, ax=axes, pad=0.025)
    colorbar.set_label(rate_label)
    output = args.output or Path("results/water") / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=185, facecolor="white")
    plt.close(fig)
    print(f"{sum(map(len, recordings.values()))} записей, {len(masses)} масс. "
          f"Диапазон частоты превышений: {rates.min():.3g}–{rates.max():.3g} 1/с.")
    print(output)


if __name__ == "__main__":
    main()

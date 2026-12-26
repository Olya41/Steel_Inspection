"""Выбор полных периодов генератора и построение графиков двух каналов."""

from math import ceil, floor

import numpy as np


def spectral_period(generator):
    """Оценить период в отсчётах по основной линии спектра."""
    if len(generator) < 16 or not np.ptp(generator):
        return None
    spectrum = np.abs(np.fft.rfft((generator - generator.mean()) * np.hanning(len(generator))))
    peak = int(np.argmax(spectrum[1:])) + 1
    return len(generator) / peak


def sinusoid_basis(time, frequency):
    phase = 2 * np.pi * frequency * time
    return np.column_stack((np.ones(time.size), np.cos(phase), np.sin(phase)))


def fit_sinusoid_frequency(time, reference, step, *, nominal_hz=None):
    """Уточнить частоту синусоиды по опорному сигналу."""
    from scipy.optimize import minimize_scalar

    if nominal_hz is None:
        period = spectral_period(reference)
        if period is None:
            raise ValueError("Не удалось определить частоту синусоиды по CH1.")
        nominal_hz = 1 / (period * step)

    time = time - time[len(time) // 2]
    half_bin = 0.5 / (len(time) * step)
    lower = max(nominal_hz - half_bin, half_bin)
    upper = min(nominal_hz + half_bin, 0.5 / step)
    stride = min(10, max(1, int(1 / (12 * upper * step))))
    probe_time = time[::stride]
    probe = reference[::stride]

    def error(frequency):
        design = sinusoid_basis(probe_time, frequency)
        coefficients = np.linalg.lstsq(design, probe, rcond=None)[0]
        residual = probe - design @ coefficients
        return np.dot(residual, residual)

    fit = minimize_scalar(error, bounds=(lower, upper), method="bounded", options={"xatol": 1e-8})
    if not fit.success:
        raise ValueError("Не удалось уточнить частоту синусоиды по CH1.")
    return float(fit.x)


def subtract_sinusoid(time, reference, signals, step, *, nominal_hz=None):
    """Вычесть синусоиду, сохранив постоянное смещение."""
    frequency = fit_sinusoid_frequency(time, reference, step, nominal_hz=nominal_hz)
    design = sinusoid_basis(time - time[len(time) // 2], frequency)
    coefficients = np.linalg.lstsq(design, signals.T, rcond=None)[0]
    tone = design[:, 1:] @ coefficients[1:]
    return signals - tone.T, frequency


def window_amplitudes(values, step, frequency, *, periods=10):
    """Оценить пиковую амплитуду синусоиды в последовательных окнах."""
    samples_per_period = 1 / (frequency * step)
    if samples_per_period <= 2:
        raise ValueError("Частота дискретизации недостаточна для оценки амплитуды.")
    if len(values) < ceil(samples_per_period):
        raise ValueError("Для оценки амплитуды нужен хотя бы один период сигнала.")
    size = min(len(values), round(periods * samples_per_period))
    count = len(values) // size
    windows = values[:count * size].reshape(count, size)
    design = sinusoid_basis(np.arange(size) * step, frequency)
    coefficients = windows @ np.linalg.pinv(design).T
    centers = (np.arange(count) * size + (size - 1) / 2) * step
    return centers, np.hypot(coefficients[:, 1], coefficients[:, 2]), size * step


def rising_crossings(generator):
    low, high = np.percentile(generator, (5, 95))
    swing = high - low
    if swing <= 0:
        return np.empty(0)

    midpoint = (low + high) / 2
    lower, upper = low + 0.25 * swing, high - 0.25 * swing
    outside = np.flatnonzero((generator <= lower) | (generator >= upper))
    rising = (generator[outside[:-1]] <= lower) & (generator[outside[1:]] >= upper)
    ends = outside[1:][rising]
    if not ends.size:
        return np.empty(0)
    crossings = np.flatnonzero((generator[:-1] < midpoint) & (generator[1:] >= midpoint))
    left = crossings[np.searchsorted(crossings, ends, side="left") - 1]
    return left + (midpoint - generator[left]) / (generator[left + 1] - generator[left])


def select_periods(generator, count=1):
    """Найти подряд идущие полные периоды с одинаковой фазой на границах."""
    spectral = spectral_period(generator)
    if spectral is None or spectral < 12 or len(generator) / spectral < 2:
        return None
    crossings = rising_crossings(generator)
    durations = np.diff(crossings)
    plausible = durations[np.abs(durations - spectral) <= 0.22 * spectral]
    if durations.size < count or plausible.size < max(2, 0.6 * durations.size):
        return None
    typical = float(np.median(plausible))
    stable = np.abs(durations - typical) <= max(1, 0.08 * typical)
    failures = np.r_[0, np.cumsum(~stable)]
    candidates = np.flatnonzero(failures[count:] == failures[:-count])
    if not candidates.size:
        return None
    centers = (crossings[candidates] + crossings[candidates + count]) / 2
    first = candidates[np.argmin(np.abs(centers - (len(generator) - 1) / 2))]
    return float(crossings[first]), float(crossings[first + count])


def plot_indices(values):
    # На длинном графике сохраняем оба экстремума каждого интервала.
    if len(values) <= 5000:
        return np.arange(len(values))
    edges = np.linspace(0, len(values), 2501, dtype=int)
    points = [0, len(values) - 1]
    for left, right in zip(edges[:-1], edges[1:]):
        span = values[left:right]
        points.extend((left + span.argmin(), left + span.argmax()))
    return np.unique(points)


def save_difference_amplitude(path, values, step, frequency):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time, amplitude, window = window_amplitudes(values, step, frequency)
    duration = len(values) * step
    milliseconds = duration < 1
    time_scale = 1000 if milliseconds else 1
    unit = "мс" if milliseconds else "с"
    points = plot_indices(amplitude)
    fig, axis = plt.subplots(figsize=(10.2, 4.8), layout="constrained")
    try:
        axis.plot(time[points] * time_scale, amplitude[points], color="#215ca0", lw=0.9,
                  marker="o" if len(time) == 1 else None)
        axis.set(title=f"Пиковая амплитуда CH1 − CH2 · {frequency:.6g} Гц · окно {1000 * window:.3g} мс",
                 xlabel=f"Время от начала записи, {unit}", ylabel="Амплитуда, В",
                 xlim=(0, duration * time_scale))
        axis.grid(axis="y", color="0.88", linewidth=0.7)
        fig.savefig(path, dpi=180, facecolor="white")
    finally:
        plt.close(fig)
    return path


def save_overlay(path, channels, step, names, period_count=None, separate=False, period_bounds=None,
                 *, independent_y=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    origin = 0.0
    span = channels.shape[1] - 1
    if period_bounds is not None:
        first, last = period_bounds
        start = floor(first)
        channels = channels[:, start:ceil(last) + 1]
        origin = first - start
        span = last - first
    count = channels.shape[1]
    milliseconds = (span + 1) * step < 1
    time_step = step * (1000 if milliseconds else 1)
    unit = "мс" if milliseconds else "с"

    fig, ax = plt.subplots(figsize=(10.2, 4.8), layout="constrained")
    try:
        axes = (ax, ax.twinx() if independent_y else ax)
        ax.spines[["right", "top"]].set_visible(False)
        if independent_y:
            axes[1].spines[["left", "bottom", "top"]].set_visible(False)
            ax.set_zorder(axes[1].get_zorder() + 1)
            ax.patch.set_visible(False)
        else:
            ax.axhline(0, color="#5c6879", lw=0.85, alpha=0.75)
            ax.set_ylabel("Напряжение, В")

        if period_count and 1 < period_count <= 12:
            margin = 0.25 * count / period_count
            crossings = rising_crossings(channels[0])
            boundaries = crossings[(crossings > margin) & (crossings < count - margin)]
            if len(boundaries) == period_count - 1:
                for boundary in boundaries:
                    ax.axvline((boundary - origin) * time_step, color="#7d8798", lw=0.85,
                               ls=(0, (4, 4)), alpha=0.6)
        labels = (f"{names[0]} · Генератор", f"{names[1]} · Катушка")
        lines = []
        for axis, values, name, label, color in zip(axes, channels, names, labels, ("#215ca0", "#008372")):
            points = plot_indices(values)
            linewidth, alpha = (0.65, 0.65) if axis is not ax else (1.35, 1)
            lines.extend(axis.plot((points - origin) * time_step, values[points], color=color, lw=linewidth, alpha=alpha,
                                   label=label, marker="o" if count == 1 else None))
            if independent_y:
                axis.set_ylabel(f"{name}, В", color=color)
                axis.tick_params(axis="y", colors=color)
        if independent_y:
            ax.spines["left"].set_color(lines[0].get_color())
            axes[1].spines["right"].set_color(lines[1].get_color())

        if period_count == 0.5:
            title = f"{names[0]} и {names[1]} · ½ периода"
        elif period_count:
            title = f"{names[0]} и {names[1]} · {period_count} пер."
        else:
            title = f"Наложение {names[0]} и {names[1]}"
        if separate:
            title += " · отдельный кадр"
        ax.set_title(title, loc="left", fontsize=16, fontweight="semibold", pad=12)
        ax.set_xlabel(f"Время от начала участка, {unit}")
        if count > 1:
            ax.set_xlim(0, span * time_step)
        ax.grid(axis="y", color="#dbe0e6", alpha=0.85, lw=0.7)
        ax.legend(handles=lines, loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, frameon=False)
        fig.savefig(path, dpi=180, facecolor="white")
    finally:
        plt.close(fig)
    return path


def subtract_excitation(time, channels, step, nominal_hz, filename):
    """Вычесть основную гармонику из всех каналов, оценив её частоту по CH1."""
    try:
        return subtract_sinusoid(time, channels[0], channels, step, nominal_hz=nominal_hz)
    except ValueError as error:
        raise ValueError(f"{filename}: {error}") from error

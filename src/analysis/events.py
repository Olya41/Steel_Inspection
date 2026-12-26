"""Pulse detection and plotting utilities."""

from dataclasses import dataclass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_GAP_MS = 0.3
REPEAT_MARKERS = ("o", "s", "^", "D")
REPEAT_STYLES = ("-", "--", "-.", ":")
SAMPLE_COLORS = {
    "воздух": "#69737d",
    "сталь без прорезей": "#00816d",
    "старая": "#654995",
}

@dataclass(frozen=True)
class Pulse:
    first: int
    last: int
    peak: int
    peak_mv: float


def detect_pulses(signal_mv, step, threshold_mv, merge_ms):
    """Один пик модуля на группу превышений, разделённых короткими паузами."""
    above = np.flatnonzero(np.abs(signal_mv) > threshold_mv)
    if not above.size:
        return []
    gap_samples = int(np.floor(merge_ms / (1000 * step) + 1e-8))
    split = np.flatnonzero(np.diff(above) > gap_samples + 1) + 1
    pulses = []
    for indices in np.split(above, split):
        first, last = int(indices[0]), int(indices[-1])
        if first <= gap_samples or last >= len(signal_mv) - 1 - gap_samples:
            continue  # У границы могло остаться продолжение события.
        peak = int(indices[np.argmax(np.abs(signal_mv[indices]))])
        pulses.append(Pulse(first, last, peak, float(signal_mv[peak])))
    return pulses


def plot_tail(axis, amplitudes, duration, threshold, color, linestyle, marker):
    values, counts = np.unique(amplitudes, return_counts=True)
    rate = np.cumsum(counts[::-1])[::-1] / duration
    axis.step(np.r_[threshold, values], np.r_[rate[0], rate], where="pre", color=color, ls=linestyle, lw=1.2)
    axis.scatter(amplitudes, rate[np.searchsorted(values, amplitudes)], color=color, marker=marker, s=8, alpha=0.65)


def sample_colors(groups):
    colors = dict(SAMPLE_COLORS)
    extra_samples = sorted({record.sample for group in groups.values() for record in group} - colors.keys())
    for index, sample in enumerate(extra_samples):
        colors[sample] = plt.get_cmap("tab10")(index % 10)
    return colors

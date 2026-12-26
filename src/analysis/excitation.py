"""Фазовое вычитание, PSD, статистика и контраст образцов."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
from pathlib import Path
import re

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from scipy.stats import gamma, kurtosis, skew

from barkhausen.analysis.pulse_distributions import DATA_DIR, FILENAME, detect_pulses, plt
from barkhausen.waveform import fit_sinusoid_frequency, rising_crossings, sinusoid_basis


OUT = Path("results/excitation")
FREQUENCIES = (0, 1, 3, 10)
CUTOFFS = (100, 300, 500, 1000)
THRESHOLDS = (6, 8, 10, 12)
GAPS = (0., .1, .3, .5)
TRIM_S = .05
REFERENCE = "сталь_новая"
DEFECT = "сталь_новая_с_прорезями"
PHASE_SAMPLES = ("воздух", "алюминий", REFERENCE, DEFECT)
COLORS = dict(zip(FREQUENCIES, ("#525761", "#00748a", "#b46525", "#82438d")))
SUMMARY_FIELDS = {
    "rms_mv": "RMS, мВ",
    "events_per_s": "События, 1/с",
    "events_per_cycle": "События за период",
    "delta_power_mv2": "Δ мощности, мВ²",
    "fraction_gt_8mv": "Доля |U| > 8 мВ",
    "fraction_gt_10mv": "Доля |U| > 10 мВ",
    "fraction_gt_12mv": "Доля |U| > 12 мВ",
    "abs_p99_mv": "99-й процентиль |U|, мВ",
}
PHASE_FIELDS = {"rms_mv": "RMS, мВ", "fraction_gt_8mv": "Доля |U| > 8 мВ",
                "events_per_s": "События, 1/с"}


@dataclass(frozen=True)
class Recording:
    file: Path
    name: str
    sample: str
    hz: int
    repeat: int

    def keys(self):
        return dict(file=self.name, sample=self.sample, excitation_hz=self.hz, repeat=self.repeat)


@dataclass
class Processed:
    time: np.ndarray
    raw: np.ndarray
    residual: np.ndarray
    phase: np.ndarray | None = None
    template: np.ndarray | None = None
    cycle_id: np.ndarray | None = None
    cycles: int = 0


@dataclass
class Result:
    rec: Recording
    stats: dict
    spectrum: np.ndarray
    volt_counts: np.ndarray
    peaks: np.ndarray
    phase_rows: list


def clean_cell(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.10g}" if np.isfinite(value) else ""
    return value


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: clean_cell(v) for k, v in row.items()} for row in rows)


def input_recordings(root):
    counts = defaultdict(int)
    records = []
    for path in sorted(root.glob("*/*.csv")):
        match = FILENAME.fullmatch(path.name)
        if match is None or int(match[1]) not in FREQUENCIES:
            print(f"Пропущен CSV без известной частоты в имени: {path}", flush=True)
            continue
        hz = int(match[1])
        sample = path.parent.name
        counts[sample, hz] += 1
        records.append(Recording(path, str(path.relative_to(root)), sample, hz, counts[sample, hz]))
    if not records:
        raise ValueError(f"{root}: нет подходящих файлов.")
    return records


def time_step_hint(path):
    with path.open() as file:
        next(file)
        t0, t1 = (float(next(file).split(",", 1)[0]) for _ in range(2))
    if not np.isfinite(t1 - t0) or t1 <= t0:
        raise ValueError("Начало временной сетки повреждено.")
    return t1 - t0


def load_record(rec):
    with rec.file.open(encoding="utf-8-sig") as file:
        header = next(csv.reader(file))
    if header != ["Time [s]", "CH1 [V]", "CH2 [V]"]:
        raise ValueError(f"Неизвестный формат или единицы: {header}")
    data = np.loadtxt(rec.file, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 3 or len(data) < 10:
        raise ValueError("Малый объём или неверное число столбцов.")
    time, ch1, ch2 = data.T
    valid_time = np.isfinite(time).all()
    intervals = np.diff(time)
    finite_intervals = intervals[np.isfinite(intervals)]
    step = float(np.median(finite_intervals)) if finite_intervals.size else np.nan
    uniform = valid_time and step > 0 and np.allclose(intervals, step, rtol=1e-5, atol=1e-12)
    missing = (int(np.sum(np.maximum(np.rint(finite_intervals / step).astype(int) - 1, 0)))
               if np.isfinite(step) and step > 0 else None)
    quality = dict(**rec.keys(), rows=len(time), time_unit="s", voltage_unit="V",
                   duration_s=float(time[-1] - time[0] + step), sample_rate_hz=1 / step,
                   uniform_time=bool(uniform), missing_samples_est=missing,
                   nonfinite_rows=int(np.sum(~np.isfinite(data).all(axis=1))),
                   first_step_s=float(intervals[0]), rail_note="Настройки и пределы АЦП отсутствуют в CSV")
    for label, channel in (("ch1", ch1), ("ch2", ch2)):
        values = channel[np.isfinite(channel)]
        if values.size:
            lo, hi = np.min(values), np.max(values)
            plateau = max((np.diff(np.flatnonzero(np.r_[True, values[1:] != values[:-1], True]))[
                values[np.r_[True, values[1:] != values[:-1]]] == edge].max(initial=0)
                           for edge in (lo, hi)), default=0)
            quality.update({f"{label}_min_v": lo, f"{label}_max_v": hi,
                            f"{label}_pp_v": hi-lo, f"{label}_at_min": np.count_nonzero(values == lo),
                            f"{label}_at_max": np.count_nonzero(values == hi),
                            f"{label}_extreme_plateau_samples": plateau})
            # Длинная площадка и частое достижение того же предела — только индикатор.
            extreme_fraction = max(quality[f"{label}_at_min"], quality[f"{label}_at_max"]) / len(values)
            quality[f"{label}_possible_clipping"] = bool(plateau >= 10 and extreme_fraction >= .01)
    return time, ch1, 1000 * ch2, step, quality


def phase_subtract(time, ref, signal, step, nominal):
    fs = 1 / step
    ffit = fit_sinusoid_frequency(time, ref, step, nominal_hz=nominal)
    basis = sinusoid_basis(time - time[0], ffit)
    _, cosine, sine = np.linalg.lstsq(basis[::10], ref[::10], rcond=None)[0]
    smooth = sosfiltfilt(butter(4, 5*nominal, fs=fs, output="sos"), ref)
    crossing_index = rising_crossings(smooth)
    crossings = np.interp(crossing_index, np.arange(len(time)), time)
    good = np.abs(np.diff(crossings) * ffit - 1.) < .1
    edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
    if not len(edges):
        raise ValueError("По CH1 не найдены полные периоды ожидаемой длительности.")
    start, stop = max(zip(edges[::2], edges[1::2]), key=lambda edge: edge[1] - edge[0])
    bounds = crossings[start:stop+1]
    if len(bounds) < 4:
        raise ValueError("По CH1 найдено меньше трёх последовательных полных периодов.")
    # Усредняем CH2 на сетке фазы, а вычитаем шаблон на исходной сетке времени.
    size = int(round(np.median(np.diff(bounds)) / step))
    grid = np.arange(size) / size
    template = np.zeros(size)
    for left, right in zip(bounds[:-1], bounds[1:]):
        template += np.interp(left + (right-left)*grid, time, signal)
    cycles = len(bounds)-1
    template /= cycles
    i, j = np.searchsorted(time, bounds[[0, -1]])
    x = time[i:j]
    continuous_phase = np.interp(x, bounds, np.arange(len(bounds)))
    phase = continuous_phase % 1.
    estimated = np.interp(phase, np.r_[grid, 1.], np.r_[template, template[0]])
    processed = Processed(x, signal[i:j], signal[i:j] - estimated, phase, template,
                          np.floor(continuous_phase).astype(int), cycles)
    return processed, dict(fitted_ch1_hz=ffit, crossing_hz=cycles/(bounds[-1]-bounds[0]),
                           fitted_ch1_phase_at_first_sample_deg=np.degrees(np.arctan2(cosine, sine)),
                           ch1_fitted_peak_v=np.hypot(sine, cosine), full_cycles=cycles,
                           cycle_duration_min_s=np.min(np.diff(bounds)),
                           cycle_duration_max_s=np.max(np.diff(bounds)))


def highpass(values, cutoff, fs, common_lowpass):
    if common_lowpass is not None:
        sos = butter(4, (cutoff, common_lowpass), btype="bandpass", fs=fs, output="sos")
    else:
        sos = butter(4, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, values)


def stats_of(x):
    abs_x = np.abs(x)
    return dict(mean_mv=np.mean(x), rms_mv=np.sqrt(np.mean(np.square(x))),
                std_mv=np.std(x, ddof=1), skewness=skew(x, bias=False),
                excess_kurtosis=kurtosis(x, bias=False),
                **dict(zip(("abs_p95_mv", "abs_p99_mv", "abs_p999_mv"),
                           np.quantile(abs_x, (.95, .99, .999)))),
                **{f"fraction_gt_{t}mv": np.mean(abs_x > t) for t in (8, 10, 12)})


def phase_stats(rec, phase, values, events, step):
    bins = np.minimum((phase * 36).astype(int), 35)
    n = np.bincount(bins, minlength=36)
    power = np.bincount(bins, weights=values**2, minlength=36)
    over = np.bincount(bins, weights=np.abs(values) > 8, minlength=36)
    count = np.bincount(bins[[event.peak for event in events]], minlength=36)
    return [dict(**rec.keys(), phase_center_deg=10*i+5, samples=n[i],
                 duration_s=n[i]*step, event_count=count[i],
                 rms_mv=np.sqrt(power[i]/n[i]), fraction_gt_8mv=over[i]/n[i],
                 events_per_s=count[i]/(n[i]*step))
            for i in range(36) if n[i]]


def save_figure(fig, output, stem):
    fig.savefig(output / f"{stem}.png", dpi=125, facecolor="white", bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def envelope(axis, time, voltage, color):
    # Min/max по группам сохраняют редкие пики на обзорном графике.
    step = max(1, len(voltage) // 1800)
    indices = np.arange(0, len(voltage), step)
    axis.fill_between(time[indices], np.minimum.reduceat(voltage, indices),
                      np.maximum.reduceat(voltage, indices), color=color, alpha=.72, lw=0)


def phase_diagnostic(rec, proc, output):
    if proc.phase is None:
        fig, axis = plt.subplots(figsize=(9, 2.8), layout="constrained")
        envelope(axis, proc.time, proc.raw, "#205784")
        axis.set(xlabel="Время, с", ylabel="CH2, мВ", title="Исходный CH2 · без возбуждения")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), layout="constrained")
        envelope(axes[0, 0], proc.time, proc.raw, "#205784")
        axes[0, 0].set(title="Исходный CH2 на полных периодах", xlabel="Время, с", ylabel="мВ")
        axes[0, 1].plot(360*np.arange(len(proc.template))/len(proc.template), proc.template,
                        color="#205784", lw=1, rasterized=True)
        axes[0, 1].set(title=f"Средняя форма · {proc.cycles} периодов", xlabel="Фаза CH1, °", ylabel="мВ")
        envelope(axes[1, 0], proc.time, proc.residual, "#a84d24")
        axes[1, 0].set(title="Остаток до ФВЧ", xlabel="Время, с", ylabel="мВ")
        take = proc.cycle_id < 3
        t = proc.time[take]
        for values, color, label in ((proc.raw, "#205784", "до"), (proc.residual, "#a84d24", "после")):
            step = max(1, len(t)//1800)
            axes[1, 1].plot(t[::step], values[take][::step], color=color, lw=.7, label=label)
        axes[1, 1].set(title="Три периода до и после вычитания", xlabel="Время, с", ylabel="мВ")
        axes[1, 1].legend(frameon=False)
    fig.suptitle(f"{rec.sample.replace('_',' ')} · {rec.hz} Гц · повтор {rec.repeat}")
    save_figure(fig, output, f"{rec.sample}_{rec.hz}hz_{rec.repeat}")


def main_record(rec, time, ref, raw, step, metadata, common_grid, common_lowpass, buckets,
                vol_bins, event_writer, diagnostic_dir):
    proc = Processed(time, raw, raw)
    if rec.hz:
        proc, phase_info = phase_subtract(time, ref, raw, step, rec.hz)
        metadata.update(phase_info)
    phase_diagnostic(rec, proc, diagnostic_dir)
    fs = 1 / step
    trim = int(np.ceil(TRIM_S / step))
    if len(proc.raw) < 2 * trim + round(fs):
        raise ValueError("После обрезки осталось меньше секунды сигнала.")
    time = proc.time[trim:-trim]
    duration = len(time) * step
    values = None
    for cutoff in CUTOFFS:
        if cutoff >= (common_lowpass or common_grid[-1]):
            continue
        filtered = highpass(proc.residual, cutoff, fs, common_lowpass)[trim:-trim]
        row = dict(**rec.keys(), cutoff_hz=cutoff, duration_s=duration, **stats_of(filtered))
        buckets["stats"].append(row)
        if cutoff == 300:
            values = filtered
            main = row
    if values is None:
        raise ValueError("Основной срез 300 Гц вне общей полосы.")
    raw_hp = highpass(proc.raw, 300, fs, common_lowpass)[trim:-trim]
    main["rms_before_phase_subtraction_mv"] = np.sqrt(np.mean(raw_hp**2))
    nperseg = round(fs)
    f, p = welch(values, fs=fs, nperseg=nperseg, noverlap=nperseg//2, window="hann")
    p = np.interp(common_grid, f, p)
    if rec.hz == 0:
        f_raw, p_raw = welch(proc.raw[trim:-trim], fs=fs, nperseg=nperseg,
                             noverlap=nperseg//2, window="hann")
        for stage, freq, power in (("raw", f_raw, p_raw), ("hp300", common_grid, p)):
            ind = find_peaks(10*np.log10(np.maximum(power, 1e-30)), prominence=10)[0]
            ind = ind[(freq[ind] >= 2) & (freq[ind] <= common_grid[-1])]
            for rank, i in enumerate(ind[np.argsort(power[ind])[-8:]][::-1], 1):
                buckets["lines"].append(dict(**rec.keys(), stage=stage, rank=rank,
                                             spectral_hz=freq[i], psd_mv2_hz=power[i]))
    main_events = []
    for threshold in THRESHOLDS:
        for gap in GAPS:
            events = detect_pulses(values, step, threshold, gap)
            buckets["sensitivity"].append(dict(**rec.keys(), threshold_mv=threshold, merge_ms=gap,
                                                duration_s=duration, event_count=len(events),
                                                events_per_s=len(events)/duration,
                                                events_per_cycle=(len(events)/duration/metadata["crossing_hz"]
                                                                  if rec.hz else None)))
            if (threshold, gap) == (8, .3):
                main_events = events
    phase = proc.phase[trim:-trim] if rec.hz else None
    for index, event in enumerate(main_events, 1):
        segment = values[event.first:event.last+1]
        event_writer.writerow((*rec.keys().values(), index, f"{time[event.first]:.8g}",
                               f"{time[event.peak]:.8g}", f"{time[event.last]:.8g}",
                               f"{event.peak_mv:.8g}", f"{abs(event.peak_mv):.8g}",
                               "+" if event.peak_mv > 0 else "-",
                               f"{1000*step*len(segment):.8g}",
                               f"{1000*step*np.abs(segment).sum():.8g}",
                               f"{1000*step*np.square(segment).sum():.8g}",
                               f"{360*phase[event.peak]:.7g}" if phase is not None else ""))
    main.update(event_count=len(main_events), events_per_s=len(main_events)/duration,
                events_per_cycle=(len(main_events)/duration/metadata["crossing_hz"] if rec.hz else None))
    magnitudes = np.abs([event.peak_mv for event in main_events])
    phase_rows = phase_stats(rec, phase, values, main_events, step) if rec.hz else []
    buckets["phase"].extend(phase_rows)
    for sign, x in (("+", values[values > 0]), ("-", -values[values < 0])):
        # Описательная подгонка всех фаз; отсчёты коррелированы.
        if len(x) > 1 and np.ptp(x) > 0:
            shape, _, scale = gamma.fit(x, floc=0)
            buckets["fits"].append(dict(**rec.keys(), statistic="instantaneous_gamma_all_phases",
                                         sign=sign, n=len(x), shape=shape, scale_mv=scale))
    for cutoff in (8, 9):
        excess = magnitudes[magnitudes > cutoff] - cutoff
        if excess.size:
            buckets["fits"].append(dict(**rec.keys(), statistic="peak_exponential",
                                         cutoff_mv=cutoff, n=len(excess), scale_mv=np.mean(excess)))
    counts, _ = np.histogram(values, bins=vol_bins)
    main["voltage_hist_outside_samples"] = len(values)-sum(counts)
    return Result(rec, main, p, counts, magnitudes, phase_rows)


def group_rows(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def differences(stats, sensitivity):
    baselines = defaultdict(list)
    for row in stats:
        if row["excitation_hz"] == 0:
            baselines[row["sample"], row["cutoff_hz"]].append(row["rms_mv"]**2)
    for row in stats:
        base = baselines.get((row["sample"], row["cutoff_hz"]))
        power = row["rms_mv"]**2
        row.update(power_mv2=power, baseline_repeats=len(base or []),
                   baseline_mean_power_mv2=np.mean(base) if base else None,
                   delta_power_mv2=power - np.mean(base) if base else None)
    rate_baselines = defaultdict(list)
    for row in sensitivity:
        if row["excitation_hz"] == 0:
            rate_baselines[row["sample"], row["threshold_mv"], row["merge_ms"]].append(row["events_per_s"])
    for row in sensitivity:
        base = rate_baselines.get((row["sample"], row["threshold_mv"], row["merge_ms"]))
        row["baseline_mean_events_per_s"] = np.mean(base) if base else None
        row["delta_events_per_s"] = row["events_per_s"] - np.mean(base) if base else None


def stats_groups(main):
    by_key = defaultdict(list)
    for row in main:
        by_key[row["sample"], row["excitation_hz"]].append(row)
    summary = []
    for (sample, hz), rows in sorted(by_key.items()):
        for metric in SUMMARY_FIELDS:
            v = np.array([row[metric] for row in rows if row.get(metric) is not None])
            if not v.size:
                continue
            resolution = .001
            if metric.startswith("fraction_"):
                resolution = 1 / sum(row["sample_count"] for row in rows)
            elif metric in ("events_per_s", "events_per_cycle"):
                exposure = sum(row["duration_s"] for row in rows)
                resolution = 1 / (exposure * (hz if metric == "events_per_cycle" else 1))
            summary.append(dict(sample=sample, excitation_hz=hz, metric=metric, n=len(v),
                                mean=np.mean(v), sd=np.std(v, ddof=1) if len(v)>1 else None,
                                minimum=np.min(v), maximum=np.max(v), reference_resolution=resolution))
    return summary


def contrasts(summary):
    lookup = {(row["sample"], row["excitation_hz"], row["metric"]): row for row in summary}
    rows = []
    for hz in FREQUENCIES:
        for metric in SUMMARY_FIELDS:
            a = lookup.get((REFERENCE, hz, metric))
            b = lookup.get((DEFECT, hz, metric))
            if a is None or b is None:
                continue
            delta = b["mean"]-a["mean"]
            # Для неположительной или близкой к нулю опоры сохраняем абсолютную разность.
            relative = 100*abs(delta)/a["mean"] if a["mean"]>a["reference_resolution"] else None
            separated = b["minimum"]>a["maximum"] or a["minimum"]>b["maximum"]
            rows.append(dict(excitation_hz=hz, metric=metric, reference_mean=a["mean"], reference_sd=a["sd"],
                             reference_n=a["n"], reference_min=a["minimum"], reference_max=a["maximum"],
                             defect_mean=b["mean"], defect_sd=b["sd"], defect_n=b["n"],
                             defect_min=b["minimum"], defect_max=b["maximum"],
                             signed_difference=delta, absolute_difference=abs(delta),
                             reference_resolution=a["reference_resolution"], contrast_pct=relative,
                             observed_ranges_separated=bool(separated)))
    return rows


def frequency_groups(results):
    groups = defaultdict(list)
    for result in results:
        groups[result.rec.hz].append(result)
    return dict(sorted(groups.items()))


def psd_figure(group, grid, output, sample, contrast):
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    x = grid[1:]
    base = np.mean([r.spectrum for r in group[0]], axis=0) if 0 in group else None
    scale = None
    for hz, rows in group.items():
        if contrast and (hz == 0 or base is None):
            continue
        spectra = np.array([r.spectrum for r in rows])
        if contrast:
            spectra = spectra - base
        for line in spectra:
            axis.plot(x, line[1:], lw=.45, alpha=.34, color=COLORS[hz], rasterized=True)
        mean = spectra.mean(axis=0)
        axis.plot(x, mean[1:], lw=.9, label=f"{hz} Гц", color=COLORS[hz], rasterized=True)
        if contrast:
            candidate = np.quantile(np.abs(mean[1:]), .25)
            scale = min(scale, candidate) if scale is not None else candidate
    if contrast:
        axis.axhline(0, color="0.35", lw=.65)
        axis.set_yscale("symlog", linthresh=max(scale or 0, 1e-8))
    else:
        axis.set_yscale("log")
    axis.set(xscale="log", xlabel="Частота спектра, Гц",
             ylabel="ΔPSD, мВ²/Гц" if contrast else "PSD, мВ²/Гц",
             title=sample.replace("_", " ") + (" · относительно 0 Гц" if contrast else " · PSD CH2"))
    axis.grid(alpha=.22)
    axis.legend(frameon=False, ncol=4)
    save_figure(fig, output, f"{sample}_{'delta_psd' if contrast else 'psd'}")


def save_psd_data(path, group, grid):
    columns = [grid]
    headers = ["frequency_hz"]
    base = np.mean([r.spectrum for r in group[0]], axis=0) if 0 in group else None
    for hz, rows in group.items():
        for r in rows:
            headers.append(f"psd_{hz}hz_run{r.rec.repeat}_mv2_hz")
            columns.append(r.spectrum)
            if hz and base is not None:
                headers.append(f"delta_psd_{hz}hz_run{r.rec.repeat}_mv2_hz")
                columns.append(r.spectrum-base)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as file:
        np.savetxt(file, np.column_stack(columns), fmt="%.9g", delimiter=",",
                   header=",".join(headers), comments="")


def survival(amplitudes, duration, levels):
    return (len(amplitudes) - np.searchsorted(np.sort(amplitudes), levels, side="left")) / duration


def distribution_figure(group, vol_bins, output, sample, *, filter_label="ФВЧ 300 Гц",
                        common_peak_max=None, common_voltage_limits=None, export_rates=True):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.3), layout="constrained")
    voltage, peak_rate, tail, delta, shape, empty = axes.flat
    empty.set_axis_off()
    entries = [r for repeats in group.values() for r in repeats]
    nonempty = np.flatnonzero(sum(r.volt_counts for r in entries))
    peak_max = max((np.max(r.peaks) for r in entries if r.peaks.size), default=8.)
    if common_peak_max is not None:
        peak_max = common_peak_max
    peak_bins = np.arange(8, max(9, np.ceil(peak_max))+.5, .5)
    levels = np.unique(np.concatenate([peak_bins, *[r.peaks for r in entries]]))
    baselines = group.get(0, [])
    baseline_rate = (np.mean([survival(r.peaks, r.stats["duration_s"], levels) for r in baselines], axis=0)
                     if baselines else None)
    export = []
    for hz, runs in group.items():
        coal = COLORS[hz]
        magnitude = np.concatenate([r.peaks for r in runs])
        duration = sum(r.stats["duration_s"] for r in runs)
        counts, _ = np.histogram(magnitude, peak_bins)
        vn = sum(r.volt_counts for r in runs)
        total_n = sum(r.stats["sample_count"] for r in runs)
        voltage.stairs(np.where(vn > 0, vn/(total_n*np.diff(vol_bins)), np.nan), vol_bins,
                       baseline=None, color=coal, label=f"{hz} Гц")
        peak_rate.stairs(counts/(duration*np.diff(peak_bins)), peak_bins, color=coal)
        if magnitude.size:
            shape.stairs(counts/magnitude.size, peak_bins, color=coal)
        rates = np.array([survival(r.peaks, r.stats["duration_s"], levels) for r in runs])
        for r, rate in zip(runs, rates):
            tail.step(levels, np.where(rate > 0, rate, np.nan), where="pre", color=coal, alpha=.32, lw=.7)
            if hz and baseline_rate is not None:
                delta.step(levels, rate-baseline_rate, where="pre", color=coal, alpha=.32, lw=.7)
            if export_rates:
                export.extend(dict(**r.rec.keys(), level_mv=level, rate_per_s=value,
                                   delta_rate_per_s=value-background if hz and baseline_rate is not None else None)
                              for level, value, background in zip(levels, rate,
                                  baseline_rate if baseline_rate is not None else np.zeros(len(levels))))
        average = rates.mean(axis=0)
        tail.step(levels, np.where(average > 0, average, np.nan), where="pre", color=coal)
        if hz and baseline_rate is not None:
            delta.step(levels, average-baseline_rate, where="pre", color=coal)
    voltage.set(title="Мгновенные значения CH2", xlabel="Напряжение, мВ", ylabel="Плотность, 1/мВ",
                yscale="log", xlim=common_voltage_limits or
                (vol_bins[nonempty[0]], vol_bins[nonempty[-1]+1]))
    peak_rate.set(title="Пики · в расчёте на время", xlabel="Пик, мВ", ylabel="События/(с·мВ)")
    tail.set(title="Частота превышений", xlabel="Граница амплитуды, мВ", ylabel="События, 1/с")
    if peak_max > 8:
        tail.set_yscale("log")
    delta.set(title="Разность частот относительно 0 Гц", xlabel="Граница амплитуды, мВ", ylabel="Δ событий, 1/с")
    delta.axhline(0, color="0.35", lw=.65)
    shape.set(title="Пики · форма распределения", xlabel="Пик, мВ", ylabel="Доля событий в интервале")
    for axis in (peak_rate, tail, delta, shape):
        axis.set_xlim(8, peak_bins[-1])
    for axis in (voltage, peak_rate, tail, delta, shape):
        axis.grid(alpha=.19)
    voltage.legend(frameon=False, ncol=2)
    fig.suptitle(f"{sample.replace('_',' ')} · {filter_label} · общий порог 8 мВ и пауза 0,3 мс")
    save_figure(fig, output, f"{sample}_distributions")
    return export


def phase_figures(results, output):
    for hz in FREQUENCIES[1:]:
        profiles = defaultdict(list)
        for result in results:
            if result.rec.hz == hz and result.phase_rows:
                profiles[result.rec.sample].append(result.phase_rows)
        if not profiles:
            continue
        samples = [sample for sample in PHASE_SAMPLES if sample in profiles] or sorted(profiles)
        colors = {sample: plt.get_cmap("tab20")(i % 20) for i, sample in enumerate(sorted(profiles))}
        colors.update(zip(PHASE_SAMPLES, COLORS.values()))
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
        for sample in samples:
            rows, color = profiles[sample], colors[sample]
            for metric, axis in zip(PHASE_FIELDS, axes):
                phases = [row["phase_center_deg"] for row in rows[0]]
                for i, repeat in enumerate(rows):
                    axis.plot([row["phase_center_deg"] for row in repeat], [row[metric] for row in repeat],
                              color=color, alpha=.28 if len(rows)>1 else .9, lw=.8,
                              label=sample.replace("_"," ") if len(rows)==1 and i==0 else None)
                if len(rows)>1 and all([row["phase_center_deg"] for row in repeat] == phases for repeat in rows):
                    axis.plot(phases, np.mean([[row[metric] for row in repeat] for repeat in rows], axis=0),
                              color=color, lw=1.5, label=sample.replace("_"," "))
                axis.set_ylabel(PHASE_FIELDS[metric])
                axis.grid(alpha=.24)
        axes[-1].set(xlabel="Фаза CH1, ° · 0° — восходящее пересечение", xlim=(0, 360),
                     xticks=np.arange(0,361,45))
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(frameon=False, ncol=2)
        fig.suptitle(f"Фазовая статистика · {hz} Гц · после вычитания средней формы и ФВЧ 300 Гц")
        save_figure(fig, output, f"phase_{hz}hz")


def summarize_phase(results):
    rows = []
    for r in results:
        if not r.phase_rows:
            continue
        rms = np.array([row["rms_mv"] for row in r.phase_rows])
        best = r.phase_rows[int(np.argmax(rms))]
        rows.append(dict(**r.rec.keys(), min_rms_mv=rms.min(), max_rms_mv=rms.max(),
                         phase_at_max_deg=best["phase_center_deg"],
                         max_to_min_rms=rms.max()/rms.min() if rms.min()>0 else None))
    groups = defaultdict(list)
    for r in results:
        if r.phase_rows:
            groups[r.rec.sample,r.rec.hz].append(r)
    repeatability = []
    for (sample, hz), runs in groups.items():
        if len(runs) < 2:
            continue
        profiles = [np.array([row["rms_mv"] for row in item.phase_rows]) for item in runs]
        if len({len(v) for v in profiles}) > 1:
            continue
        corr = np.corrcoef(profiles)
        peaks = [item.phase_rows[int(np.argmax(v))]["phase_center_deg"] for item,v in zip(runs,profiles)]
        gaps = [min(abs(a-b),360-abs(a-b)) for i,a in enumerate(peaks) for b in peaks[i+1:]]
        repeatability.append(dict(sample=sample, excitation_hz=hz, n=len(runs),
                                  mean_profile_correlation=np.mean(corr[np.triu_indices(len(runs),1)]),
                                  max_peak_phase_gap_deg=max(gaps)))
    return rows, repeatability


def summary_figures(summary, contrast, output):
    samples = sorted({row["sample"] for row in summary})
    colors = dict(zip(samples, plt.get_cmap("tab20")(np.linspace(0, .94, len(samples)))))
    colors.update({"воздух":"#333333", REFERENCE:"#086885", DEFECT:"#a94721"})
    for field, label in SUMMARY_FIELDS.items():
        field_rows = [r for r in summary if r["metric"] == field]
        if not field_rows:
            continue
        show_controls = any(r["sample"] in PHASE_SAMPLES for r in field_rows)
        fig, axes = plt.subplots(1, 2 if show_controls else 1, figsize=(11 if show_controls else 7, 4.2),
                                 sharey=True, squeeze=False, layout="constrained")
        left, *controls = axes[0]
        for sample in samples:
            rows = [r for r in field_rows if r["sample"] == sample]
            if not rows:
                continue
            x, y = [r["excitation_hz"] for r in rows], [r["mean"] for r in rows]
            c = colors[sample]
            left.plot(x,y,"o-",ms=3,color=c,label=sample.replace("_"," "))
            if sample in PHASE_SAMPLES:
                controls[0].errorbar(x,y,yerr=[r["sd"] or 0 for r in rows],fmt="o-",ms=4,capsize=3,
                                     color=c,label=sample.replace("_"," "))
        for axis,title in zip(axes[0], ("Все образцы · средние", "Контроли и две стали · среднее ± SD")):
            axis.set(title=title,xlabel="Возбуждение, Гц",xticks=FREQUENCIES)
            axis.grid(alpha=.23)
        left.set_ylabel(label)
        left.legend(frameon=False, fontsize=7,ncol=2)
        if controls:
            controls[0].legend(frameon=False,fontsize=8)
        save_figure(fig,output,f"frequency_{field}")
    if not contrast:
        return
    fig, axes = plt.subplots(2,4,figsize=(14,6.1),layout="constrained")
    for axis,(field,label) in zip(axes.flat,SUMMARY_FIELDS.items()):
        selected = [r for r in contrast if r["metric"]==field]
        if not selected:
            axis.set_axis_off()
            continue
        percent = all(r["contrast_pct"] is not None for r in selected)
        y = [r["contrast_pct"] if percent else r["absolute_difference"] for r in selected]
        x = [r["excitation_hz"] for r in selected]
        axis.plot(x,y,color="#1f6786",lw=1)
        for hz,v,r in zip(x,y,selected):
            axis.scatter(hz,v,color="#1f6786",facecolor="#1f6786" if r["observed_ranges_separated"] else "white")
        axis.set(title=label,xlabel="Возбуждение, Гц",ylabel="Контраст, %" if percent else "Абс. разность",
                 xticks=FREQUENCIES,ylim=(0,None))
        axis.grid(alpha=.22)
    fig.suptitle("Сталь с прорезями и без прорезей · залитая точка — диапазоны повторов не пересекаются")
    save_figure(fig,output,"steel_contrast")


def repeat_figures(rows, output):
    for field,label in SUMMARY_FIELDS.items():
        fig,axes = plt.subplots(3,4,figsize=(13,7.6),sharex=True,sharey=True,layout="constrained")
        for axis,(sample, group) in zip(axes.flat,sorted(group_rows(rows,"sample").items())):
            for hz,sub in sorted(group_rows(group,"excitation_hz").items()):
                values = np.asarray([r[field] for r in sorted(sub, key=lambda a:a["repeat"])
                                     if r.get(field) is not None])
                if not values.size:
                    continue
                axis.scatter(hz+np.linspace(-.11,.11,len(values)) if len(values)>1 else [hz],
                             values,color=COLORS[hz],alpha=.75,s=19)
                if len(values)>1:
                    axis.errorbar(hz,np.mean(values),yerr=np.std(values,ddof=1),
                                  marker="_",capsize=3,color="0.25",lw=.75)
            axis.set(title=sample.replace("_"," "),xticks=FREQUENCIES)
            axis.grid(axis="y",alpha=.22)
        for axis in list(axes.flat)[len({r["sample"] for r in rows}):]:
            axis.set_axis_off()
        fig.supxlabel("Возбуждение, Гц · точки — отдельные записи · чёрное — среднее ± SD")
        fig.supylabel(label)
        save_figure(fig,output,f"repeats_{field}")


def sensitivity_figure(rows, output):
    samples = [sample for sample in PHASE_SAMPLES if any(r["sample"] == sample for r in rows)]
    if not samples:
        return
    fig, axes = plt.subplots(2,2,figsize=(10,6.2),layout="constrained",sharex=True,sharey=True)
    for axis,sample in zip(axes.flat,samples):
        for hz in FREQUENCIES:
            v = [r for r in rows if r["sample"]==sample and r["excitation_hz"]==hz and r["threshold_mv"]==8]
            if not v:
                continue
            for _,sub in sorted(group_rows(v,"repeat").items()):
                axis.plot([r["merge_ms"] for r in sub],[r["events_per_s"] for r in sub],
                          color=COLORS[hz],lw=.65,alpha=.38)
            axis.plot(GAPS,[np.mean([r["events_per_s"] for r in v if r["merge_ms"]==g]) for g in GAPS],
                      "o-",color=COLORS[hz],ms=3,label=f"{hz} Гц")
        axis.set(title=sample.replace("_"," "),xticks=GAPS)
        axis.grid(alpha=.24)
    for axis in axes.flat[len(samples):]:
        axis.set_axis_off()
    if axes[0,0].get_legend_handles_labels()[0]:
        axes[0,0].legend(frameon=False,ncol=2)
    fig.supxlabel("Пауза объединения, мс · порог 8 мВ")
    fig.supylabel("События, 1/с")
    save_figure(fig,output,"merge_sensitivity")


def cutoff_figure(rows, output):
    samples = [sample for sample in PHASE_SAMPLES if any(
        r["sample"] == sample and r["excitation_hz"] != 0 and r["delta_power_mv2"] is not None for r in rows
    )]
    if not samples:
        return
    fig, axes = plt.subplots(2,2,figsize=(9,6.3),layout="constrained",sharex=True,sharey=True)
    for axis,sample in zip(axes.flat,samples):
        for hz in FREQUENCIES[1:]:
            items = [r for r in rows if r["sample"] == sample and r["excitation_hz"] == hz
                     and r["delta_power_mv2"] is not None]
            if not items:
                continue
            for _,sub in sorted(group_rows(items,"repeat").items()):
                axis.plot([r["cutoff_hz"] for r in sub],[r["delta_power_mv2"] for r in sub],
                          lw=.65,alpha=.45,color=COLORS[hz])
            groups = sorted(group_rows(items,"cutoff_hz").items())
            axis.plot([key for key,_ in groups],
                      [np.mean([r["delta_power_mv2"] for r in group]) for _,group in groups],
                      "o-",color=COLORS[hz],ms=3,label=f"{hz} Гц")
        axis.axhline(0,color=".4",lw=.65)
        axis.set(title=sample.replace("_"," "),xticks=CUTOFFS)
        axis.grid(alpha=.23)
    for axis in axes.flat[len(samples):]:
        axis.set_axis_off()
    if axes[0,0].get_legend_handles_labels()[0]:
        axes[0,0].legend(frameon=False)
    fig.supxlabel("Частота среза ФВЧ, Гц")
    fig.supylabel("Δ мощности относительно 0 Гц, мВ²")
    save_figure(fig,output,"cutoff_sensitivity")


def write_report(path, data, quality, buckets, summary, contrast):
    successful = [r for r in quality if r["status"]=="ok"]
    skipped = [r for r in quality if r["status"]!="ok"]
    primary = [r.stats for r in data]
    positives = [r for r in primary if r["excitation_hz"] and r["delta_power_mv2"] is not None
                 and r["delta_power_mv2"]>0]
    eligible = [r for r in primary if r["excitation_hz"] and r["delta_power_mv2"] is not None]
    baseline = [r for r in primary if not r["excitation_hz"]]
    rates = [r["events_per_s"] for r in baseline]
    clipping = [(r["file"],ch.upper()) for r in successful for ch in ("ch1","ch2")
                if r.get(f"{ch}_possible_clipping")]
    lines = ["# Возбуждение, фон и отличие стали с прорезями",
             "", f"Обработано **{len(data)} записей** для {len({r.rec.sample for r in data})} образцов и контролей. "
             f"Исключено из расчётов {len(skipped)} файлов. Режимы и качество записи — в [input_quality.csv](input_quality.csv).",
             "", "## Дополнительная мощность",
             "", f"После фазового вычитания и ФВЧ 300 Гц мощность превышает среднюю мощность при 0 Гц "
             f"в **{len(positives)} из {len(eligible)}** записей с возбуждением. "
             "Это разность мощностей измеренного остатка. В ней могут меняться и магнитный отклик, и фон установки.",
             "", "Средние ΔP по повторам, мВ². В порядке **1 / 3 / 10 Гц**.", ""]
    for sample in sorted({r.rec.sample for r in data}):
        rows = [r for r in summary if r["sample"]==sample and r["metric"]=="delta_power_mv2"]
        values = {r["excitation_hz"]:r["mean"] for r in rows}
        if values:
            lines.append(f"- {sample.replace('_',' ')} — "+" / ".join(
                f"{values[hz]:+.3f}" if hz in values else "—" for hz in FREQUENCIES[1:])+".")
    lines += ["", "## Сталь с прорезями и без прорезей", "",
              "Контраст рассчитан между средними двух повторов. "
              "Если опора неположительна или не превосходит разрешение (один отсчёт или событие, "
              "для амплитуд и мощности принят уровень 0,001 в соответствующих единицах), "
              "приведена абсолютная разность. Разделение диапазонов — описательная проверка по имеющимся повторам.", ""]
    for r in contrast:
        if r["metric"] not in ("rms_mv","events_per_s") or not r["excitation_hz"]:
            continue
        text = f'{r["contrast_pct"]:.1f}%' if r["contrast_pct"] is not None else f'{r["absolute_difference"]:.3g} (абс.)'
        lines.append(f'- {r["excitation_hz"]} Гц, {SUMMARY_FIELDS[r["metric"]]} — '
                     f'без прорезей {r["reference_mean"]:.3f}, с прорезями {r["defect_mean"]:.3f}, '
                     f'контраст {text}. Диапазоны повторов '
                     + ("разделены." if r["observed_ranges_separated"] else "пересекаются."))
    lines += ["", "## События без возбуждения и проверка детектора", ""]
    if rates:
        lines.append(f"При 0 Гц детектор регистрирует от {min(rates):.2f} до {max(rates):.2f} событий/с "
                     f"в {len(rates)} записях. Медиана по записям {np.median(rates):.2f} событий/с. "
                     "Эти события входят в фон конкретного образца. В таблице узких пиков PSD указаны "
                     "наблюдаемые частоты без назначения им физического источника.")
    for hz in FREQUENCIES[1:]:
        selected = [r for r in buckets["sensitivity"] if r["excitation_hz"] == hz
                    and r["threshold_mv"] == 8 and r["delta_events_per_s"] is not None]
        by_gap = {g: sum(r["delta_events_per_s"] < 0 for r in selected if r["merge_ms"]==g)
                  for g in (0., .3)}
        total = sum(r["merge_ms"]==0 for r in selected)
        lines.append(f"- {hz} Гц. Снижение частоты событий относительно 0 Гц в {by_gap[0.]}/{total} записей "
                     f"при паузе 0 мс и в {by_gap[.3]}/{total} при 0,3 мс.")
    lines += ["", "## Фаза возбуждения", "",
              "Отсчёты и события нормированы на экспозицию внутри каждого интервала в 10°. "
              "В таблице повторяемости указаны корреляция профилей RMS и расхождение фаз максимумов. "
              "Фаза относится к CH1. Фазовая зависимость у воздуха учитывается как контроль.", "",
              "## Методика и ограничения", "",
              "- Границы циклов определены по восходящим пересечениям среднего уровня сглаженного CH1. "
              "Средняя форма построена по полным циклам отдельно для каждого CSV и вычтена на исходной сетке. "
              "При 0 Гц фазового вычитания нет. ФВЧ применяется к непрерывному сигналу с обрезкой 50 мс по краям.",
              "- Задание задаёт срезы 100, 300, 500 и 1000 Гц. "
              "Сравниваемые спектры Уэлча используют одинаковую сетку частот, окно Ханна 1 с и перекрытие 50%. "
              "Отрицательные ΔPSD, ΔP и Δ частот превышения сохранены.",
              "- В качестве опоры для возбуждённой записи используется средний квадрат RMS двух записей "
              "того же образца при 0 Гц, если оба повтора доступны. Для воздуха контрольный повтор один. "
              "Фазовое вычитание применяется только к возбуждённой записи, поэтому часть фазово-когерентного "
              "отклика при возбуждении вычтена. В таблице есть диагностический RMS до этого вычитания после того же ФВЧ.",
              f"- Индикатор возможного клиппинга сработал в {len(clipping)} парах «файл–канал». "
              "Пределы АЦП и усиление не записаны в CSV. Повторение крайнего кода — диагностический признак.",
              "- Γ-подгонки мгновенных отсчётов по знакам и экспонента для пиков приведены в CSV как описательные. "
              "Здесь смешаны фазы цикла, а соседние отсчёты коррелированы.",
              "- Различие между двумя конкретными пластинами может зависеть от геометрии, "
              "контакта датчика и свойств материала. Два повтора не дают независимой калибровки дефекта.", "",
              "## Файлы", "",
              "- [Параметры каждого измерения](recording_metrics.csv) · [Средние и разброс](frequency_summary.csv) "
              "· [Контраст стали](steel_contrast.csv).",
              "- [Фазовые интервалы](phase_bins.csv) · [Повторяемость фазовых профилей](phase_repeatability.csv).",
              "- [События основного детектора](events.csv) · [Чувствительность к порогу и паузе](pulse_sensitivity.csv) "
              "· [Частоты превышений](exceedance_rates.csv).",
              "- [Спектральные пики при 0 Гц](background_spectral_peaks.csv) · [Спектральные данные](psd_data/) "
              "· [Графики PSD и ΔPSD](psd/).",
              "- [Графики распределений](distributions/) · [Итоговые графики](summary/) "
              "· [Проверка фазового вычитания](phase_subtraction/).", ""]
    path.write_text("\n".join(lines),encoding="utf-8")



def add_interpretation(output):
    """Добавить численные проверки из сохранённых таблиц в краткий отчёт."""
    def read(name):
        with (output / name).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    quality = [r for r in read("input_quality.csv") if r["status"] == "ok"]
    if not quality:
        return
    fs = [float(r["sample_rate_hz"]) for r in quality]
    durations = [float(r["duration_s"]) for r in quality]
    phase = read("phase_peaks.csv")
    repeatability = read("phase_repeatability.csv")
    stats = read("recording_metrics.csv")
    sensitivity = read("pulse_sensitivity.csv")
    lines = read("background_spectral_peaks.csv")
    main_rows = [r for r in stats if r["cutoff_hz"] == "300"]
    rms_baseline = [float(r["rms_mv"]) for r in main_rows if r["excitation_hz"] == "0"]
    candidate_lines = defaultdict(set)
    for r in lines:
        if r["stage"] == "hp300":
            candidate_lines[round(float(r["spectral_hz"]))].add(r["file"])
    common = sorted(candidate_lines, key=lambda hz: (-len(candidate_lines[hz]), hz))[:5]
    phase_10 = [r for r in phase if r["sample"] in PHASE_SAMPLES and r["excitation_hz"] == "10"]
    repeat_10 = [r for r in repeatability if r["sample"] in PHASE_SAMPLES and r["excitation_hz"] == "10"]
    stats_steels = {(r["sample"],r["excitation_hz"],r["repeat"]):r for r in main_rows
                    if r["sample"] in (REFERENCE,DEFECT)}
    before_zero = defaultdict(list)
    for r in main_rows:
        if r["excitation_hz"] == "0":
            before_zero[r["sample"]].append(float(r["rms_before_phase_subtraction_mv"])**2)
    before_drive = [r for r in main_rows if r["excitation_hz"] != "0" and r["sample"] in before_zero]
    before_positive = sum(float(r["rms_before_phase_subtraction_mv"])**2 > np.mean(before_zero[r["sample"]])
                          for r in before_drive)
    rate_range = f"{min(fs):.6g}" if np.isclose(min(fs), max(fs)) else f"{min(fs):.6g}–{max(fs):.6g}"
    time_range = (f"{min(durations):.6g}" if np.isclose(min(durations), max(durations))
                  else f"{min(durations):.6g}–{max(durations):.6g}")
    diagnostics = [
        "## Численные проверки",
        "",
        f"- Частота дискретизации {rate_range} выб/с. Длительность исходной записи {time_range} с. "
        "Во всех обработанных файлах временная сетка равномерная, пропуски не обнаружены.",
        f"- До вычитания средней формы периода, но с тем же ФВЧ, мощность выше уровня 0 Гц "
        f"в {before_positive}/{len(before_drive)} возбуждённых записей.",
    ]
    if rms_baseline:
        diagnostics.append(f"- При 0 Гц RMS после ФВЧ 300 Гц составляет "
                           f"{min(rms_baseline):.3f}–{max(rms_baseline):.3f} мВ.")
    if common:
        peaks = ", ".join(f"{hz} Гц ({len(candidate_lines[hz])} записей)" for hz in common)
        diagnostics.append(f"- Среди восьми самых сильных локальных пиков в каждой фоновой PSD после ФВЧ "
                           f"чаще появляются {peaks}. Частоты округлены до 1 Гц; "
                           "совпадение линии между файлами само по себе не устанавливает источник.")
    for sample in PHASE_SAMPLES:
        a = [r for r in phase_10 if r["sample"] == sample]
        b = next((r for r in repeat_10 if r["sample"] == sample), None)
        if a:
            text = ", ".join(f'{float(r["phase_at_max_deg"]):.0f}° '
                             f'({float(r["max_rms_mv"]):.2f} мВ)' for r in a)
            corr = f' Корреляция фазовых профилей повторов {float(b["mean_profile_correlation"]):.2f}.' if b else ""
            diagnostics.append(f"- 10 Гц, {sample.replace('_',' ')}. Максимумы по повторам: {text}.{corr}")
    for sample in (REFERENCE,DEFECT):
        instances = [r for r in sensitivity if r["sample"] == sample and r["threshold_mv"] == "8"
                     and r["excitation_hz"] != "0"]
        switches = []
        groups = defaultdict(dict)
        for r in instances:
            if r["delta_events_per_s"]:
                groups[r["excitation_hz"],r["repeat"]][float(r["merge_ms"])] = float(r["delta_events_per_s"])
        for (hz,repeat), group in groups.items():
            if 0. in group and .3 in group and (group[0.] < 0) != (group[.3] < 0):
                switches.append(f"{hz} Гц №{repeat}")
        diagnostics.append(f"- {sample.replace('_',' ')}. При смене паузы 0 → 0,3 мс "
                           + (f"знак изменения частоты событий меняется в записях {', '.join(switches)}."
                              if switches else "знак изменения частоты событий сохраняется во всех записях."))
    for sample in (REFERENCE,DEFECT):
        rows = [r for (s,hz,_),r in stats_steels.items() if s == sample and hz == "10"]
        if rows:
            text = ", ".join(f'{float(r["rms_before_phase_subtraction_mv"]):.3f} → {float(r["rms_mv"]):.3f} мВ'
                             for r in rows)
            diagnostics.append(f"- 10 Гц, {sample.replace('_',' ')}. RMS при одинаковом ФВЧ "
                               f"до → после фазового вычитания: {text}.")
    if (output / "upper_band_check.csv").exists():
        check = read("upper_band_check.csv")
        controls = [r for r in check if r["excitation_hz"] == "0"]
        if controls:
            before = np.median([float(r["hp300_events_per_s"]) for r in controls])
            after = np.median([float(r["band_events_per_s"]) for r in controls])
            diagnostics.append(f"- Дополнительный ФНЧ 20 кГц, без изменения порога 8 мВ, "
                               f"меняет медианную частоту фоновых событий с {before:.2f} до {after:.2f} событий/с. "
                               "Это проверка зависимости детектора от полосы. Само влияние ФНЧ "
                               "не позволяет отличить фон от коротких магнитных импульсов. "
                               "[Числа](upper_band_check.csv) · [График](summary/upper_band_check.png).")
            for sample in (REFERENCE, DEFECT):
                comparisons = [r for r in check if r["sample"] == sample and r["excitation_hz"] == "3"]
                if comparisons:
                    before = np.mean([float(r["hp300_events_per_s"]) for r in comparisons])
                    after = np.mean([float(r["band_events_per_s"]) for r in comparisons])
                    diagnostics.append(f"- При 3 Гц, {sample.replace('_',' ')}: среднее "
                                       f"{before:.2f} → {after:.2f} событий/с после добавления ФНЧ.")
            diagnostics.append("- Большая часть зарегистрированных фоновых превышений чувствительна к верхней "
                               "границе полосы. Контраст частоты событий при 3 Гц в исходной полосе "
                               "нельзя переносить на другую полосу или на другие пары пластин без повторной проверки.")
    path = output / "REPORT.md"
    content = path.read_text(encoding="utf-8").split("\n## Численные проверки",1)[0].rstrip()
    path.write_text(content + "\n\n" + "\n".join(diagnostics) + "\n", encoding="utf-8")


def upper_band_check(recs, output):
    rows = []
    for rec in recs:
        try:
            time, ref, raw, step, quality = load_record(rec)
            if not quality["uniform_time"] or quality["nonfinite_rows"]:
                continue
            fs = 1 / step
            if fs / 2 <= 20_000:
                continue
            proc = phase_subtract(time, ref, raw, step, rec.hz)[0] if rec.hz else Processed(time, raw, raw)
            trim = int(np.ceil(TRIM_S / step))
            unrestricted = highpass(proc.residual, 300, fs, None)
            restricted = sosfiltfilt(butter(4, 20_000, fs=fs, output="sos"), unrestricted)
        except (ValueError, OSError) as error:
            print(f"Пропуск в дополнительной полосовой проверке {rec.name}: {error}", flush=True)
            continue
        rows.append(dict(**rec.keys()))
        for label, signal in (("hp300", unrestricted), ("band", restricted)):
            signal = signal[trim:-trim]
            count = len(detect_pulses(signal, step, 8, .3))
            rows[-1].update({f"{label}_rms_mv":np.sqrt(np.mean(signal**2)),
                             f"{label}_events_per_s":count/(len(signal)*step)})
    if not rows:
        return
    write_csv(output/"upper_band_check.csv",rows)
    background = [r for r in rows if r["excitation_hz"] == 0]
    fig, axis = plt.subplots(figsize=(10,4.4),layout="constrained")
    grouped = sorted(group_rows(background,"sample").items())
    for i,(_,repeat) in enumerate(grouped):
        for r in repeat:
            axis.plot([i-.13,i+.13],[r["hp300_events_per_s"],r["band_events_per_s"]],
                      color=".65",lw=.8)
            axis.scatter(i-.13,r["hp300_events_per_s"],color="#265777",s=20,zorder=3)
            axis.scatter(i+.13,r["band_events_per_s"],color="#a54e23",s=20,zorder=3)
    axis.scatter([],[],color="#265777",label="ФВЧ 300 Гц")
    axis.scatter([],[],color="#a54e23",label="ФВЧ 300 Гц + ФНЧ 20 кГц")
    axis.set(title="Влияние верхней границы полосы на события при 0 Гц",
             ylabel="События, 1/с",xticks=range(len(grouped)),
             xticklabels=[s.replace("_"," ") for s,_ in grouped])
    axis.tick_params(axis="x",labelrotation=32)
    axis.grid(axis="y",alpha=.22)
    axis.legend(frameon=False)
    save_figure(fig,output/"summary","upper_band_check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--upper-band-check-only", action="store_true",
                        help="Обновить дополнительную проверку ФНЧ 20 кГц без пересчёта основных графиков.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    data_dir = args.data_dir.resolve()
    if output == data_dir or data_dir in output.parents:
        parser.error("Папка результатов должна лежать отдельно от исходных записей.")
    recs = input_recordings(data_dir)
    if args.upper_band_check_only:
        (output/"summary").mkdir(parents=True,exist_ok=True)
        upper_band_check(recs,output)
        if (output/"REPORT.md").exists():
            add_interpretation(output)
        return
    hints = {}
    quality = []
    for rec in recs:
        try:
            hints[rec.name] = 1/time_step_hint(rec.file)
        except (ValueError,OSError,StopIteration) as error:
            quality.append(dict(**rec.keys(),status="excluded",reason=str(error)))
    if not hints:
        raise ValueError("Не удалось определить частоту дискретизации ни в одном файле.")
    common_fs = min(hints.values())
    variable_fs = not np.allclose(list(hints.values()),common_fs,rtol=1e-5,atol=0.)
    common_lowpass = .45 * common_fs if variable_fs else None
    grid = np.arange(int(np.floor(common_lowpass or common_fs/2))+1,dtype=float)
    vol_bins = np.linspace(-128,128,1025)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    for subdir in ("phase_subtraction","psd","psd_data","distributions","summary"):
        (output/subdir).mkdir(parents=True,exist_ok=True)
    data = []
    buckets = defaultdict(list)
    with (output/"events.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.writer(file)
        writer.writerow("file sample excitation_hz repeat event start_s peak_s last_s signed_peak_mv "
                        "amplitude_mv sign duration_ms absolute_integral_mv_ms squared_integral_mv2_ms "
                        "peak_phase_deg".split())
        for i,rec in enumerate(recs,1):
            if rec.name not in hints:
                continue
            metadata = rec.keys()
            try:
                time,ref,raw,step,metadata = load_record(rec)
                if metadata["nonfinite_rows"] or not metadata["uniform_time"]:
                    raise ValueError("Есть пропуски или временная сетка неравномерна.")
                if not np.isclose(1/step,hints[rec.name],rtol=1e-5,atol=0):
                    raise ValueError("Шаг по всей записи отличается от первых отсчётов.")
                r = main_record(rec,time,ref,raw,step,metadata,grid,common_lowpass,buckets,
                                vol_bins,writer,output/"phase_subtraction")
                r.stats["sample_count"] = int(round(r.stats["duration_s"]/step))
                data.append(r)
            except (OSError,ValueError) as error:
                metadata.update(status="excluded",reason=str(error))
                print(f"Пропущен {rec.name}: {error}",flush=True)
            else:
                metadata["status"] = "ok"
            quality.append(metadata)
            if i%7==0 or i==len(recs):
                print(f"Записи: {i}/{len(recs)} · обработано {len(data)}",flush=True)
    write_csv(output/"input_quality.csv",quality)
    if not data:
        raise ValueError("Ни одна запись не прошла проверку.")
    good_files = {r.rec.name for r in data}
    for key in buckets:
        buckets[key] = [row for row in buckets[key] if row["file"] in good_files]
    differences(buckets["stats"],buckets["sensitivity"])
    summary = stats_groups([r.stats for r in data])
    contrast = contrasts(summary)
    phase_peak, phase_repeat = summarize_phase(data)
    for name,rows in (
        ("recording_metrics",buckets["stats"]),("pulse_sensitivity",buckets["sensitivity"]),
        ("frequency_summary",summary),("steel_contrast",contrast),("phase_bins",buckets["phase"]),
        ("phase_peaks",phase_peak),("phase_repeatability",phase_repeat),
        ("background_spectral_peaks",buckets["lines"]),("descriptive_fits",buckets["fits"])):
        write_csv(output/f"{name}.csv",rows)
    by_sample = defaultdict(list)
    for r in data:
        by_sample[r.rec.sample].append(r)
    export = []
    for sample,runs in sorted(by_sample.items()):
        group = frequency_groups(runs)
        psd_figure(group,grid,output/"psd",sample,False)
        if 0 in group and len(group)>1:
            psd_figure(group,grid,output/"psd",sample,True)
        save_psd_data(output/"psd_data"/f"{sample}.csv.gz",group,grid)
        export.extend(distribution_figure(group,vol_bins,output/"distributions",sample))
        print(f"PSD и распределения: {sample}",flush=True)
    write_csv(output/"exceedance_rates.csv",export)
    phase_figures(data,output/"summary")
    summary_figures(summary,contrast,output/"summary")
    repeat_figures([r.stats for r in data],output/"summary")
    sensitivity_figure(buckets["sensitivity"],output/"summary")
    cutoff_figure(buckets["stats"],output/"summary")
    write_report(output/"REPORT.md",data,quality,buckets,summary,contrast)
    add_interpretation(output)
    print(output,flush=True)


if __name__ == "__main__":
    main()

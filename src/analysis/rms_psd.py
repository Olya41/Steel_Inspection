"""Фазовый RMS, PSD по трём этапам и полосовая мощность CH2."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, welch

from barkhausen.analysis.excitation import (
    COLORS, DATA_DIR, DEFECT, FREQUENCIES, PHASE_SAMPLES, REFERENCE, TRIM_S,
    Recording, envelope, highpass, input_recordings, load_record, phase_subtract,
    plt, save_figure, time_step_hint, write_csv,
)


OUTPUT = Path("results/rms_psd")
STAGES = {"raw": "Исходный CH2", "phase_residual": "После вычитания среднего периода",
          "hp300": "После вычитания и ФВЧ 300 Гц"}
BANDS = ((300, 1000), (1000, 3000), (3000, 10000), (10000, 30000))
PHASE_DEG = 5 + 10 * np.arange(36)
LINE_STYLES = ("-", "--", "-.", ":")


@dataclass
class Profile:
    cycles: int
    rms: np.ndarray
    cycle_sd: np.ndarray
    drive: np.ndarray
    count: np.ndarray
    cycle_rms: np.ndarray


@dataclass
class Result:
    rec: Recording
    stage_rms: np.ndarray
    baseline_block_sd: float
    psd: np.ndarray
    profile: Profile | None


def rms(values):
    return np.sqrt(np.mean(np.square(values), axis=-1))


def phase_profile(proc, original_time, ch1_mv, filtered, trim):
    phase, cycle_id = proc.phase, proc.cycle_id
    i = np.searchsorted(original_time, proc.time[0])
    drive = ch1_mv[i:i+len(phase)]
    lo, hi = np.quantile(drive, (.05, .95))
    if hi <= lo:
        raise ValueError("Размах CH1 недостаточен для нормировки.")
    drive = (drive - (hi + lo) / 2) / ((hi - lo) / 2)
    # Отбрасываем целиком циклы, в которые попала краевая обрезка.
    full = (cycle_id > cycle_id[trim]) & (cycle_id < cycle_id[-trim-1])
    ids = cycle_id[full]
    if not ids.size or ids[-1] == ids[0]:
        raise ValueError("Недостаточно полных циклов после обрезки краёв.")
    index = (ids - ids[0]) * 36 + np.minimum((phase[full] * 36).astype(int), 35)
    n = np.bincount(index).reshape(-1, 36)
    if np.any(n == 0):
        raise ValueError("Пустые фазовые интервалы в полном цикле.")
    p = np.bincount(index, weights=filtered[full] ** 2).reshape(n.shape)
    normalized_drive = np.bincount(index, weights=drive[full]).reshape(n.shape)
    per_cycle = np.sqrt(p / n)
    counts = n.sum(axis=0)
    return Profile(len(n), np.sqrt(p.sum(axis=0) / counts),
                   per_cycle.std(axis=0, ddof=1), normalized_drive.sum(axis=0) / counts,
                   counts, per_cycle)


def condition(rec, time, ch1, ch2, step, grid, upper, quality, diagnostic_dir):
    phase_removed = ch2
    proc = None
    if rec.hz:
        proc, phase_info = phase_subtract(time, ch1, ch2, step, rec.hz)
        quality.update(phase_info)
        phase_removed = proc.residual
        time_view = proc.time
        raw = proc.raw
    else:
        time_view, raw = time, ch2
    fs = 1 / step
    filt = highpass(phase_removed, 300, fs, upper)
    trim = int(np.ceil(TRIM_S / step))
    samples = np.stack((raw, phase_removed, filt))[:, trim:-trim]
    nperseg = int(round(2 * fs))
    if samples.shape[-1] < nperseg:
        raise ValueError("В записи осталось меньше 2 с для общего окна Уэлча.")
    f, p = welch(samples, fs=fs, nperseg=nperseg, noverlap=nperseg//2,
                 window="hann", scaling="density", axis=-1)
    psd = np.array([np.interp(grid, f, row) for row in p], dtype=np.float32)
    baseline_sd = np.nan
    profile = None
    if proc is not None:
        profile = phase_profile(proc, time, 1000 * ch1, filt, trim)
    else:
        n = round(fs)
        blocks = samples[2, :samples.shape[-1]//n*n].reshape(-1, n)
        baseline_sd = rms(blocks).std(ddof=1) if len(blocks) > 1 else np.nan
    quality["psd_duration_s"] = samples.shape[-1] * step
    if rec.sample in PHASE_SAMPLES and rec.repeat == 1 and rec.hz in (0, 10):
        fig, axes = plt.subplots(3, 1, figsize=(9.5, 5), sharex=True, sharey=True, layout="constrained")
        start = min(len(time_view)-trim, trim + round((.3 if rec.hz else .5) * fs))
        for axis, key, values in zip(axes, STAGES, samples):
            t = time_view[trim:start]
            envelope(axis, t-t[0], values[:len(t)], "#145782")
            axis.set(title=STAGES[key], ylabel="CH2, мВ")
        axes[-1].set_xlabel("Время от начала фрагмента, с")
        fig.suptitle(f"{rec.sample.replace('_',' ')} · {rec.hz} Гц · повтор {rec.repeat}")
        save_figure(fig, diagnostic_dir, f"{rec.sample}_{rec.hz}hz_stages")
    return Result(rec, rms(samples), baseline_sd, psd, profile)


def peak_features(profile):
    # Трёхбинное сглаживание для диагностики, расстояние между пиками 90°.
    x = profile.rms
    smoothed = (np.roll(x, 1) + x + np.roll(x, -1)) / 3
    scale = np.mean(x)
    ext = np.tile(smoothed, 3)
    peaks, props = find_peaks(ext, distance=9, prominence=.02*scale, wlen=35)
    selected = (peaks >= 36) & (peaks < 72)
    candidates = (peaks[selected] - 36)[np.argsort(props["prominences"][selected])[::-1]]
    modulation = 100 * np.ptp(smoothed) / scale
    return dict(mean_rms_mv=scale, peak_to_trough_pct=modulation,
                mean_cycle_sd_mv=np.mean(profile.cycle_sd), peaks_over_2pct=len(candidates),
                peak1_deg=PHASE_DEG[candidates[0]] if len(candidates) else None,
                peak2_deg=PHASE_DEG[candidates[1]] if len(candidates)>1 else None,
                peak_pair_separation_deg=(min(abs(candidates[1]-candidates[0]),
                                              36-abs(candidates[1]-candidates[0]))*10
                                          if len(candidates)>1 else None))


def phase_tables(results):
    rows, cycles, features, repeats = [], [], [], []
    grouped = defaultdict(list)
    for result in results:
        rec, p = result.rec, result.profile
        if p is None:
            continue
        grouped[rec.sample, rec.hz].append(result)
        features.append(dict(**rec.keys(), cycles=p.cycles, **peak_features(p)))
        rows.extend(dict(**rec.keys(), phase_center_deg=deg, count=p.count[i], cycles=p.cycles,
                         rms_mv=p.rms[i], cycle_sd_mv=p.cycle_sd[i], ch1_normalized=p.drive[i])
                    for i, deg in enumerate(PHASE_DEG))
        cycles.extend(dict(**rec.keys(), cycle=j+1, phase_center_deg=deg, rms_mv=value)
                      for j, cycle in enumerate(p.cycle_rms) for deg, value in zip(PHASE_DEG, cycle))
    for (sample, hz), values in sorted(grouped.items()):
        for i, a in enumerate(values):
            for b in values[i+1:]:
                x, y = a.profile.rms, b.profile.rms
                phases = int(np.argmax(x)), int(np.argmax(y))
                offset = abs(phases[0]-phases[1])
                repeats.append(dict(sample=sample, excitation_hz=hz, repeat1=a.rec.repeat,
                                    repeat2=b.rec.repeat, correlation=np.corrcoef(x, y)[0,1],
                                    max_phase_gap_deg=10*min(offset,36-offset),
                                    rms_profile_difference_mv=rms(x-y)))
    return rows, cycles, features, repeats


def style(repeat):
    return LINE_STYLES[(repeat - 1) % len(LINE_STYLES)]


def phase_figure(sample, records, output, with_drive):
    fig, axis = plt.subplots(figsize=(10.5, 4.25), layout="constrained")
    ref = axis.twinx() if with_drive else None
    for result in records:
        rec, profile = result.rec, result.profile
        color = COLORS[rec.hz]
        if profile is None:
            y = result.stage_rms[-1]
            axis.axhline(y, color=color, lw=1.05, ls=style(rec.repeat),
                         label=f"0 Гц · №{rec.repeat}")
            if np.isfinite(result.baseline_block_sd):
                sd = result.baseline_block_sd
                axis.axhspan(max(0, y-sd), y+sd, color=color, alpha=.075)
            continue
        y, sd = profile.rms, profile.cycle_sd
        axis.plot(PHASE_DEG, y, color=color, lw=1.3, ls=style(rec.repeat),
                  label=f"{rec.hz} Гц · №{rec.repeat}")
        axis.fill_between(PHASE_DEG, np.maximum(0, y-sd), y+sd, color=color, alpha=.065, lw=0)
        if ref is not None:
            ref.plot(PHASE_DEG, profile.drive, lw=.9, ls=style(rec.repeat), color=color, alpha=.27)
    axis.set(xlim=(0, 360), xticks=np.arange(0, 361, 45), xlabel="Фаза CH1, °",
             ylabel="RMS CH2, мВ")
    if ref is not None:
        ref.set(ylabel="CH1 / амплитуда", ylim=(-1.5, 1.5))
    axis.grid(alpha=.22)
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=4, fontsize=8)
    fig.suptitle(sample.replace("_", " ") + (" · RMS и CH1" if with_drive else " · RMS от фазы"))
    fig.supxlabel("Заливка ±SD между периодами. При 0 Гц — горизонтальная опора ±SD по секундным блокам.",
                  fontsize=8)
    save_figure(fig, output, f"{sample}_{'phase_and_ch1' if with_drive else 'phase_rms'}")


def mean_baseline(records):
    base = [r.psd for r in records if r.rec.hz == 0]
    return np.mean(base, axis=0, dtype=np.float64) if base else None


def visible_harmonics(grid, spectra):
    # Метки — признаки узких линий у кратных 50 Гц, не атрибуция источника.
    visible = []
    for hz in range(50, min(500, int(grid[-1])) + 1, 50):
        near = np.abs(grid-hz) <= .5
        sides = (abs(grid-hz) >= 2) & (abs(grid-hz) <= 5)
        if not sides.any():
            continue
        ratios = np.max(spectra[:,near], axis=1) / np.maximum(np.median(spectra[:,sides], axis=1), 1e-30)
        if hz == 50 or np.max(ratios) >= 10 ** .8:
            visible.append(hz)
    return visible


def psd_figure(sample, records, grid, output, delta=False):
    base = mean_baseline(records)
    f = grid[1:]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for j, (axis, caption) in enumerate(zip(axes, STAGES.values())):
        spectra = np.array([r.psd[j] for r in records])
        lines = visible_harmonics(grid, spectra)
        for r, p in zip(records, spectra):
            if delta and r.rec.hz == 0:
                continue
            values = p[1:] - base[j,1:] if delta else p[1:]
            axis.plot(f, values, color=COLORS[r.rec.hz], ls=style(r.rec.repeat),
                      lw=.85, alpha=.30, rasterized=True, label=f"{r.rec.hz} Гц · №{r.rec.repeat}")
        for hz in sorted({r.rec.hz for r in records if r.rec.hz}):
            axis.axvline(hz, color=COLORS[hz], ls=":", lw=.75, alpha=.65)
        for hz in lines:
            axis.axvline(hz, color="0.35", ls=":", lw=.65, alpha=.40)
            axis.text(hz, .98, str(hz), transform=axis.get_xaxis_transform(),
                      fontsize=6, rotation=90, ha="right", va="top", color=".35")
        if delta:
            axis.axhline(0, color=".30", lw=.65)
            floor = max(float(np.quantile(np.abs(spectra[:, grid>=300]), .25)) * .2, 1e-8)
            axis.set_yscale("symlog", linthresh=floor)
        else:
            axis.set_yscale("log")
        axis.set(title=caption, ylabel="ΔPSD, мВ²/Гц" if delta else "PSD, мВ²/Гц")
        axis.grid(alpha=.19)
    axes[0].legend(frameon=False, loc="upper right", ncol=4, fontsize=8, labelcolor="linecolor")
    # Легенда остаётся читаемой при полупрозрачных кривых.
    for handle in axes[0].get_legend().get_lines():
        handle.set_alpha(.9)
    axes[-1].set(xscale="log", xlim=(grid[1], grid[-1]), xlabel="Частота спектра, Гц")
    fig.suptitle(f"{sample.replace('_',' ')} · " + ("относительно PSD при 0 Гц" if delta else "спектры Уэлча"))
    fig.supxlabel("Каждая линия — отдельная запись. Цветной пунктир — возбуждение, серый — линия у кратной 50 Гц.",
                  fontsize=8)
    save_figure(fig, output, f"{sample}_{'delta_psd' if delta else 'psd_stages'}")


def band_powers(result, base, grid):
    rows = []
    for stage_index, stage in enumerate(STAGES):
        for lo, hi in BANDS:
            if grid[-1] < hi:
                continue
            include = (grid >= lo) & (grid <= hi)
            x, power = grid[include], result.psd[stage_index, include]
            total = trapezoid(power, x)
            reference = base[stage_index, include] if base is not None else None
            if reference is None:
                baseline = delta = median_db = positive_share = None
            else:
                baseline = trapezoid(reference, x)
                delta = total - baseline
                ratio = np.maximum(power, 1e-30) / np.maximum(reference, 1e-30)
                median_db = np.median(10*np.log10(ratio))
                positive_share = np.mean(power > reference)
            rows.append(dict(**result.rec.keys(), stage=stage, band_low_hz=lo, band_high_hz=hi,
                             power_mv2=total, power_zero_mv2=baseline, delta_power_mv2=delta,
                             spectral_bins_above_baseline_fraction=positive_share,
                             median_psd_change_db=median_db))
    return rows


def band_figure(sample, rows, output):
    bands = [(lo, hi) for lo, hi in BANDS if any(r["band_low_hz"] == lo for r in rows)]
    if not bands:
        return
    fig, axes = plt.subplots(2, len(bands), figsize=(3.1*len(bands), 5.3), squeeze=False,
                             layout="constrained", sharex=True)
    for j, (lo, hi) in enumerate(bands):
        axes[0,j].set_title(f"{lo:g}–{hi:g} Гц")
        selected = [r for r in rows if r["band_low_hz"] == lo and r["stage"] == "hp300"]
        for i, key in enumerate(("power_mv2","delta_power_mv2")):
            axis = axes[i,j]
            for hz in FREQUENCIES:
                values = [r[key] for r in selected if r["excitation_hz"] == hz and r[key] is not None]
                if not values:
                    continue
                pos = hz + np.linspace(-.11,.11,len(values)) if len(values)>1 else [hz]
                axis.scatter(pos, values, s=22, color=COLORS[hz], zorder=3)
                if len(values)>1:
                    axis.errorbar(hz,np.mean(values),yerr=np.std(values,ddof=1),lw=.8,marker="_",
                                  color=".25",capsize=3)
            axis.set(xticks=FREQUENCIES)
            axis.grid(axis="y", alpha=.22)
            if i:
                axis.axhline(0,color=".35",lw=.6)
    axes[0,0].set_ylabel("Мощность, мВ²")
    axes[1,0].set_ylabel("Δ к 0 Гц, мВ²")
    fig.supxlabel("Возбуждение, Гц · точки — отдельные записи · чёрное — среднее ± SD")
    fig.suptitle(f"{sample.replace('_',' ')} · полосовая мощность после ФВЧ 300 Гц")
    save_figure(fig, output, f"{sample}_band_power")


def band_contrasts(rows):
    by_key = defaultdict(list)
    for r in rows:
        key = r["sample"], r["stage"], r["excitation_hz"], r["band_low_hz"], r["band_high_hz"]
        by_key[key].append(r["power_mv2"])
    comparisons = []
    for (sample, stage, hz, lo, hi), values in sorted(by_key.items()):
        if sample != REFERENCE or (DEFECT,stage,hz,lo,hi) not in by_key:
            continue
        x, y = np.asarray(values), np.asarray(by_key[DEFECT,stage,hz,lo,hi])
        delta = np.mean(y)-np.mean(x)
        comparisons.append(dict(stage=stage, excitation_hz=hz, band_low_hz=lo, band_high_hz=hi,
                                reference_mean_mv2=np.mean(x), defect_mean_mv2=np.mean(y),
                                reference_min_mv2=x.min(), reference_max_mv2=x.max(),
                                defect_min_mv2=y.min(), defect_max_mv2=y.max(),
                                reference_n=len(x), defect_n=len(y), signed_difference_mv2=delta,
                                contrast_pct=100*abs(delta)/np.mean(x) if np.mean(x)>1e-6 else None,
                                observed_ranges_separated=bool(y.min()>x.max() or x.min()>y.max())))
    return comparisons


def format_numbers(values, digits=2):
    return " / ".join(f"{value:.{digits}f}" for value in values)


def report(output, results, quality, phase_features, repeatability, powers, contrasts):
    ok = [q for q in quality if q["status"] == "ok"]
    flags = sum(bool(q.get(f"{ch}_possible_clipping")) for q in ok for ch in ("ch1","ch2"))
    lines = ["# RMS от фазы возбуждения и PSD",
             "", f"Обработано **{len(results)} записей**. Из расчёта исключено {len(quality)-len(results)} файлов. "
             f"Индикатор клиппинга сработал в {flags} парах «файл–канал». "
             "Клиппинг проверялся по повторению экстремальных кодов. Пределы АЦП в CSV отсутствуют.",
             "", "## Фазовая модуляция и повторы", "",
             "Размах сглаженного фазового профиля приведён относительно его среднего. "
             "Отдельные повторные измерения указаны через косую черту. "
             "Внутри одного измерения на графиках показано SD RMS между полными периодами.", ""]
    for sample in PHASE_SAMPLES:
        entries = []
        for hz in FREQUENCIES[1:]:
            p = [r for r in phase_features if r["sample"]==sample and r["excitation_hz"]==hz]
            if p:
                entries.append(f'{hz} Гц: {format_numbers([r["peak_to_trough_pct"] for r in p],1)}%')
        if entries:
            lines.append(f"- **{sample.replace('_',' ')}** — " + ", ".join(entries) + ".")
    focus = [r for r in repeatability if r["sample"] in (REFERENCE,DEFECT,"алюминий")]
    lines.extend(["", "Корреляции профилей повторов:", ""])
    for sample in ("алюминий", REFERENCE, DEFECT):
        p = [r for r in focus if r["sample"]==sample]
        if p:
            entries = ", ".join(f'{r["excitation_hz"]} Гц: {r["correlation"]:+.2f}, '
                                f'фаза максимума расходится на {r["max_phase_gap_deg"]}°' for r in p)
            lines.append(f"- {sample.replace('_',' ')} — {entries}.")
    lines.extend(["", "Кандидаты на два максимума считаются по круговому среднему на 30°, "
                 "с выступом от 2% среднего RMS и минимальным расстоянием 90°. "
                 "Это диагностический критерий, а не проверка статистической значимости.", ""])
    for sample in PHASE_SAMPLES:
        p = [r for r in phase_features if r["sample"]==sample]
        pairs = [r for r in p if r["peak2_deg"] is not None]
        if p:
            lines.append(f"- {sample.replace('_',' ')} — два и более кандидата в {len(pairs)} из {len(p)} записей.")
    lines.extend(["", "Фаза относится к напряжению CH1. Сдвиг относительно магнитного поля требует отдельного измерения.",
                 "", "## Широкополосная мощность", "",
                 "Ниже средние ΔP в мВ² при 1 / 3 / 10 Гц, после вычитания среднего периода и ФВЧ 300 Гц. "
                 "Опора — средняя PSD того же образца при 0 Гц. В скобках диапазоны отдельных повторов.", ""])
    for sample in (REFERENCE,DEFECT):
        lines.append(f"**{sample.replace('_',' ')}**")
        lines.append("")
        for lo,hi in BANDS:
            entries = []
            for hz in FREQUENCIES[1:]:
                v = [r["delta_power_mv2"] for r in powers if r["stage"]=="hp300" and r["sample"]==sample
                     and r["excitation_hz"]==hz and r["band_low_hz"]==lo and r["delta_power_mv2"] is not None]
                entries.append(f"{np.mean(v):+.3f} ({min(v):+.3f}…{max(v):+.3f})" if v else "—")
            if any(value != "—" for value in entries):
                lines.append(f"- {lo}–{hi} Гц — " + " / ".join(entries) + ".")
        lines.append("")
    lines.extend(["## Различия стали с прорезями и без прорезей", ""])
    filtered = [r for r in contrasts if r["stage"]=="hp300" and r["excitation_hz"]]
    separated = sorted((r for r in filtered if r["observed_ranges_separated"] and r["contrast_pct"] is not None),
                       key=lambda r:r["contrast_pct"],reverse=True)
    for r in separated[:5]:
        lines.append(f'- {r["excitation_hz"]} Гц, {r["band_low_hz"]}–{r["band_high_hz"]} Гц: '
                     f'без прорезей {r["reference_mean_mv2"]:.3f}, с прорезями {r["defect_mean_mv2"]:.3f} мВ², '
                     f'контраст {r["contrast_pct"]:.1f}%. Диапазоны двух повторов разделены.')
    if not separated:
        lines.append("Для проверенных полос диапазоны повторов двух пластин пересекаются.")
    lines.extend(["", "Разделение двух наблюдавшихся повторов ещё не означает, что по этому признаку "
                 "можно распознавать прорези на других пластинах. На результат влияют материал, геометрия и контакт.",
                 "", "## Как считали", "",
                 "- Единицы CH2 — мВ. Средняя форма CH2 определена по реальным восходящим пересечениям CH1. "
                 "Шаблон вычтен на исходной сетке. ФВЧ применён к непрерывному сигналу целиком. "
                 "В спектрах все три состояния берутся с одного интервала и с одинаковой обрезкой 50 мс.",
                 "- Welch: Hann 2 с, перекрытие 50%, спектральный шаг 0,5 Гц. Вертикальные серые линии — "
                 "50 Гц и обнаруженные узкие пики рядом с кратными 50 Гц, источник не установлен.",
                 "- В PSD и ΔPSD каждый повтор — отдельная полупрозрачная кривая. "
                 "Отрицательные ΔPSD и ΔP сохранены. Для полос CSV включает медианное изменение PSD в дБ "
                 "и долю спектральных отсчётов выше опоры. Эти показатели помогают отличать широкий подъём "
                 "от большого вклада нескольких линий.",
                 "- Фазовый RMS считается по полным циклам, оставшимся после обрезки. "
                 "Постоянные линии при 0 Гц считаются по всей доступной отфильтрованной записи, "
                 "заливка показывает SD RMS по секундным блокам. На 1 Гц полных периодов меньше, "
                 "а оценивание шаблона по тем же циклам частично уменьшает дисперсию остатка.",
                 "", "## Файлы", "",
                 "- [Фазовые графики](phase/) · [Таблица фазового RMS и SD](phase_profiles.csv) "
                 "· [Отдельные периоды](phase_per_cycle.csv) · [Максимумы](phase_peaks.csv) "
                 "· [Повторяемость](phase_repeatability.csv).",
                 "- [PSD и ΔPSD](psd/) · [Спектральные массивы](spectra.npz) "
                 "· [Примеры сигналов на трёх этапах](signal_examples/).",
                 "- [Полосовые графики](bands/) · [Полосовая мощность](band_power.csv) "
                 "· [Контраст двух сталей](band_steel_contrast.csv).",
                 "- [Аудит данных](input_quality.csv) · [RMS по трём этапам](stage_rms.csv).",
                 ""])
    (output/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    add_band_conclusion(output)


def add_band_conclusion(output):
    with (output/"band_power.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["stage"]=="hp300" and r["excitation_hz"]!="0"
                and r["sample"] in (REFERENCE,DEFECT) and r["delta_power_mv2"]]
    with (output/"band_steel_contrast.csv").open(encoding="utf-8-sig", newline="") as file:
        contrasts = [r for r in csv.DictReader(file) if r["stage"]=="hp300" and r["excitation_hz"]!="0"]
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["sample"],r["excitation_hz"],r["band_low_hz"],r["band_high_hz"]].append(r)
    consistent_up = {key: values for key, values in grouped.items() if len(values)>1
                     and all(float(r["delta_power_mv2"])>0 for r in values)}
    diagnostics = ["## Итог сравнения по полосам", ""]
    if grouped:
        key, values = max(grouped.items(),
                          key=lambda item: abs(np.mean([float(r["delta_power_mv2"]) for r in item[1]])))
        sample,hz,lo,hi = key
        mean = np.mean([float(r["delta_power_mv2"]) for r in values])
        diagnostics.append(f"- Наибольшая по модулю средняя разность мощности: "
                           f"{sample.replace('_',' ')}, возбуждение {hz} Гц, "
                           f"полоса {lo}–{hi} Гц, ΔP {mean:+.3f} мВ².")
    if not consistent_up:
        diagnostics.append("- Ни одна полоса у двух сталей не показала роста интегральной мощности в обоих повторах.")
    else:
        diagnostics.append("- Рост интегральной мощности в обоих повторах обнаружен в следующих сочетаниях. "
                           "Медианное изменение PSD по спектральным отсчётам приведено как "
                           "диагностика ширины подъёма, а не как тест значимости.")
        for (sample,hz,lo,hi),values in sorted(consistent_up.items()):
            powers = format_numbers([float(r["delta_power_mv2"]) for r in values],3)
            median = format_numbers([float(r["median_psd_change_db"]) for r in values])
            diagnostics.append(f"  - {sample.replace('_',' ')}, {hz} Гц, {lo}–{hi} Гц: "
                               f"ΔP {powers} мВ², медианное изменение PSD {median} дБ.")
        broad = [key for key, values in consistent_up.items()
                 if all(float(r["median_psd_change_db"])>0 for r in values)]
        if not broad:
            diagnostics.append("- Ни в одном из этих сочетаний медиана PSD не сдвинулась вверх в обоих повторах. "
                               "Воспроизводимого широкого подъёма в одной из проверенных полос не выявлено.")
    by_hz = defaultdict(list)
    for r in contrasts:
        by_hz[int(r["excitation_hz"])].append(r["observed_ranges_separated"]=="True")
    if by_hz:
        diagnostics.append("- Непересекающиеся наблюдавшиеся диапазоны двух сталей: "
                           + ", ".join(f"{hz} Гц — {sum(flags)} из {len(flags)} полос"
                                       for hz,flags in sorted(by_hz.items())) + ".")
    path = output/"REPORT.md"
    text = path.read_text(encoding="utf-8").split("\n## Итог сравнения по полосам",1)[0].rstrip()
    path.write_text(text+"\n\n"+"\n".join(diagnostics)+"\n",encoding="utf-8")


def render_results(output, grid, results, quality, features, repeats, *, resume=False):
    def needs_plot(subdir, stem):
        if not resume:
            return True
        png = output/subdir/f"{stem}.png"
        pdf = output/subdir/f"{stem}.pdf"
        if not png.is_file() or not pdf.is_file():
            return True
        with png.open("rb") as file:
            file.seek(-12, 2)
            png_complete = b"IEND" in file.read()
        with pdf.open("rb") as file:
            file.seek(-12, 2)
            return not png_complete or b"%%EOF" not in file.read()

    grouped = defaultdict(list)
    for result in results:
        grouped[result.rec.sample].append(result)
    powers = []
    for sample,records in sorted(grouped.items()):
        if needs_plot("phase", f"{sample}_phase_rms"):
            phase_figure(sample,records,output/"phase",False)
        if needs_plot("phase", f"{sample}_phase_and_ch1"):
            phase_figure(sample,records,output/"phase",True)
        if needs_plot("psd", f"{sample}_psd_stages"):
            psd_figure(sample,records,grid,output/"psd")
        base = mean_baseline(records)
        if base is not None and any(r.rec.hz for r in records) and needs_plot("psd", f"{sample}_delta_psd"):
            psd_figure(sample,records,grid,output/"psd",delta=True)
        bands = [row for r in records for row in band_powers(r,base,grid)]
        powers.extend(bands)
        if needs_plot("bands", f"{sample}_band_power"):
            band_figure(sample,bands,output/"bands")
        print(f"Графики: {sample}",flush=True)
    contrasts = band_contrasts(powers)
    write_csv(output/"band_power.csv",powers)
    write_csv(output/"band_steel_contrast.csv",contrasts)
    report(output,results,quality,features,repeats,powers,contrasts)


def load_saved_analysis(output):
    def read(name):
        with (output/name).open(encoding="utf-8-sig",newline="") as file:
            return list(csv.DictReader(file))
    phase_rows = defaultdict(list)
    for row in read("phase_profiles.csv"):
        phase_rows[row["file"]].append(row)
    stage_rows = read("stage_rms.csv")
    results = []
    with np.load(output/"spectra.npz") as saved:
        grid = saved["frequency_hz"]
        spectra = saved["psd_mv2_hz"]
        if list(saved["recording"]) != [r["file"] for r in stage_rows]:
            raise ValueError("Порядок CSV и спектрального архива отличается.")
    for row,psd in zip(stage_rows,spectra):
        name = row["file"]
        rec = Recording(Path(name),name,row["sample"],int(row["excitation_hz"]),int(row["repeat"]))
        profiles = phase_rows[name]
        profile = None
        if profiles:
            values = np.array([[float(r[key]) for r in profiles]
                               for key in ("rms_mv","cycle_sd_mv","ch1_normalized","count")])
            profile = Profile(int(profiles[0]["cycles"]),*values,np.empty((0,36)))
        results.append(Result(rec,np.array([float(row[s]) for s in STAGES]),
                              float(row["baseline_block_sd_mv"] or "nan"),psd,profile))
    quality = read("input_quality.csv")
    for q in quality:
        for ch in ("ch1","ch2"):
            key = f"{ch}_possible_clipping"
            q[key] = q.get(key) == "True"
    features, repeats = read("phase_peaks.csv"), read("phase_repeatability.csv")
    for r in features:
        r["excitation_hz"] = int(r["excitation_hz"])
        r["peak_to_trough_pct"] = float(r["peak_to_trough_pct"])
        r["peak2_deg"] = float(r["peak2_deg"]) if r["peak2_deg"] else None
    for r in repeats:
        r["correlation"] = float(r["correlation"] or "nan")
    return grid, results, quality, features, repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DATA_DIR)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--resume-plots",action="store_true",help="Достроить графики из сохранённых спектров и фазовых таблиц.")
    args = parser.parse_args()
    output, source = args.output_dir.resolve(), args.data_dir.resolve()
    if output == source or source in output.parents:
        parser.error("Папка результатов должна лежать отдельно от исходных CSV.")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    if args.resume_plots:
        render_results(output,*load_saved_analysis(output),resume=True)
        print(output,flush=True)
        return
    recs = input_recordings(source)
    hints, quality = {}, []
    for rec in recs:
        try:
            hints[rec.name] = 1/time_step_hint(rec.file)
        except (ValueError,OSError,StopIteration) as error:
            quality.append(dict(**rec.keys(),status="excluded",reason=str(error)))
    if not hints:
        raise ValueError("Не удалось определить частоту дискретизации ни в одном файле.")
    common_fs = min(hints.values())
    varying = not np.allclose(list(hints.values()),common_fs,rtol=1e-5,atol=0.)
    upper = .45 * common_fs if varying else None
    limit = upper or common_fs / 2
    if limit <= 300:
        raise ValueError("Общий частотный диапазон не позволяет применить ФВЧ 300 Гц.")
    grid = np.arange(int(np.floor(limit*2))+1) / 2
    for subdir in ("phase","psd","bands","signal_examples"):
        (output/subdir).mkdir(parents=True,exist_ok=True)
    results = []
    for i,rec in enumerate(recs,1):
        if rec.name not in hints:
            continue
        metadata = rec.keys()
        try:
            time,ch1,ch2,step,metadata = load_record(rec)
            if metadata["nonfinite_rows"] or not metadata["uniform_time"]:
                raise ValueError("Есть пропуски или временная сетка неравномерна.")
            if not np.isclose(1/step,hints[rec.name],rtol=1e-5,atol=0):
                raise ValueError("Шаг по всей записи отличается от первых отсчётов.")
            result = condition(rec,time,ch1,ch2,step,grid,upper,metadata,output/"signal_examples")
            results.append(result)
            metadata["status"] = "ok"
        except (OSError,ValueError) as error:
            metadata.update(status="excluded",reason=str(error))
            print(f"Пропущен {rec.name}: {error}",flush=True)
        quality.append(metadata)
        if i%7==0 or i==len(recs):
            print(f"Записи: {i}/{len(recs)} · обработано {len(results)}",flush=True)
    write_csv(output/"input_quality.csv",quality)
    if not results:
        raise ValueError("Ни одна запись не прошла проверку.")
    rows, cycles, features, repeats = phase_tables(results)
    for file,items in (("phase_profiles",rows),("phase_per_cycle",cycles),
                       ("phase_peaks",features),("phase_repeatability",repeats)):
        write_csv(output/f"{file}.csv",items)
    write_csv(output/"stage_rms.csv",(dict(**r.rec.keys(),**dict(zip(STAGES,r.stage_rms)),
                                          baseline_block_sd_mv=r.baseline_block_sd) for r in results))
    grouped = defaultdict(list)
    for result in results:
        grouped[result.rec.sample].append(result)
    stage_arrays = np.stack([r.psd for r in results])
    baselines = np.stack([mean_baseline(grouped[s]) if any(r.rec.hz==0 for r in grouped[s])
                          else np.full_like(stage_arrays[0],np.nan) for s in sorted(grouped)])
    np.savez_compressed(output/"spectra.npz", frequency_hz=grid, psd_mv2_hz=stage_arrays,
                        recording=[r.rec.name for r in results], stages=list(STAGES),
                        baseline_sample=sorted(grouped), baseline_psd_mv2_hz=baselines)
    render_results(output,grid,results,quality,features,repeats)
    print(output,flush=True)


if __name__ == "__main__":
    main()

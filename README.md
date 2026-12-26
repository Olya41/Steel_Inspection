# Barkhausen Probe

Capture waveforms from an AKIP-4129 oscilloscope and analyze the output of a detecting coil. The Barkhausen workflow uses CH1 as the drive reference and CH2 as the amplified coil signal. It compares recordings across specimens and excitation frequencies, including drive-off controls.

## Install

Use Python 3.11 or newer on Linux. Analysis runs on saved CSVs. Capture additionally requires access to the oscilloscope's `/dev/usbtmc*` device.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Capture

```bash
cp settings.example.toml settings.toml
barkhausen-record --csv-only
```

Enable CH1 and CH2, select YT mode, and turn off segmented acquisition on the instrument. The settings file defines capture duration, memory depth, USB timeout, and output paths. The oscilloscope determines the actual sampling rate, which the script prints after capture. Use `--config` for a different settings file or `--device` to select a USBTMC device explicitly. Capture without `--csv-only` also saves waveform plots when CH1 provides a periodic drive reference.

## Analyze Barkhausen measurements

The CSV header is `Time [s],CH1 [V],CH2 [V]`. Use a uniform time grid and group captures in subdirectories named for the specimens. Append the excitation frequency to the filename, for example `akip4129_20260101_120000_000001_10Hz.csv`. The analyzer accepts either `Hz` or `Гц`. A file ending in `_0Hz.csv` represents a drive-off control. The dedicated contrast calculation uses `сталь_новая` and `сталь_новая_с_прорезями` as the names of the steel pair.

```text
data/barkhausen/
└── specimen/
    ├── akip4129_20260101_120000_000001_0Hz.csv
    └── akip4129_20260101_120100_000001_10Hz.csv
```

```bash
barkhausen-pulses 10 --data-dir data/barkhausen
barkhausen-excitation --data-dir data/barkhausen
barkhausen-rms-psd --data-dir data/barkhausen
barkhausen-compare-filters --data-dir data/barkhausen
```

- `barkhausen-pulses` plots peak-amplitude distributions and exceedance rates after removing the drive fundamental. Exceedance rate at amplitude $A$ is the number of detected peaks at or above $A$ divided by the recorded time.
- `barkhausen-excitation` compares 0, 1, 3 and 10 Hz recordings and checks sensitivity to the filter cutoff and pulse detector settings.
- `barkhausen-rms-psd` calculates phase-resolved RMS, Welch PSD and band power.
- `barkhausen-compare-filters` compares voltage distributions before and after a 300 Hz high-pass filter. For excited recordings it subtracts the average drive cycle in both cases.

These commands write to dedicated folders under `results/`. Use `--output-dir` to choose a different location. These metrics characterize the measured pickup voltage. Drive-off controls and repeatability checks help assess the contribution of background interference.

## Water mass and probe distance

```bash
barkhausen-water-record 17.66 --output-dir data/water
barkhausen-water-heatmap --data-dir data/water --frequency-hz 7 --english
barkhausen-distance-record 2.5 --data-dir data/distance
```

The water recorder adds a `_17.66kg.csv` suffix. Use `--unit ml` for volume measurements. The heatmap uses kilogram recordings and pools repeats by their recorded time. With `--english` it exports the interpolated panel. Use `--max-mass-kg` to cap the plotted mass range. `barkhausen-water-distributions` plots the individual recordings for either unit.

The distance recorder adds a `_2.5cm.csv` suffix and writes all frames in a single CSV with a `Frame` column. Set `N_times` and `delta_t` in `settings.toml` to control the number of frames and the minimum pause after reading a frame. It updates the distance plots after capture. To regenerate them from existing files, use `barkhausen-distance-amplitude --data-dir data/distance` and `barkhausen-distance-rms --data-dir data/distance`.

## Project layout

```text
src/barkhausen/
├── acquisition/   AKIP-4129 capture, USBTMC transport, and settings
├── analysis/      Pulse detection, excitation controls, RMS and PSD
├── experiments/   Water mass and probe distance workflows
└── waveform.py    Signal fitting and waveform utilities
```

Place local recordings in `data/` and keep generated plots and reports in `results/`. Both folders and local settings are ignored by Git.

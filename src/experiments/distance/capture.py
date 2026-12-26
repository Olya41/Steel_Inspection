"""Записать серию измерений одной координаты в CSV и обновить графики."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep


import numpy as np

from barkhausen.acquisition.akip4129 import AkipError, USBTMCError, check_sampling, connected_scope, parse_args
from barkhausen.experiments.distance.amplitude import DATA_DIR, SERIES_HEADER, save_plot as save_amplitude_plot, summarize
from barkhausen.experiments.distance.rms import collect, save_rms_plots, save_rms_table


def distance_suffix(text):
    match = re.fullmatch(r"([+-]?[0-9]+(?:[.,][0-9]+)?)\s*(?:cm|см)?", text.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError("Укажите координату в сантиметрах, например 5 или 2.5.")
    return f"{match[1].removeprefix('+').replace(',', '.')}cm"


def record_series(settings, distance, data_dir, started):
    data_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = data_dir / f"akip4129_{stamp}_{distance}.csv"
    pending = None
    complete_offset = 0
    complete = False
    with connected_scope(settings) as (scope, identity, channels):
        generator_hz = scope.generator_frequency()
        scope.set_memory_depth(settings.depth)
        print(f"{identity}\n{settings.repeat_count} кадров по {settings.seconds:g} с"
              f" · пауза {settings.pause:g} с · глубина {settings.depth}", flush=True)
        next_start = monotonic()
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=data_dir,
                                    suffix=".csv.part", delete=False) as output:
                pending = Path(output.name)
                output.write(f"{SERIES_HEADER}\n")
                for frame in range(1, settings.repeat_count + 1):
                    with scope.capture_settings():
                        wait = next_start - monotonic()
                        if wait > 0:
                            sleep(wait)
                        print(f"{monotonic() - started:.3f} с · старт измерения {frame}/{settings.repeat_count}", flush=True)
                        (ch1, ch2), step = scope.record_frame(channels, settings.seconds, settings.depth)
                        ended = monotonic()
                        print(f"{ended - started:.3f} с · конец измерения {frame}/{settings.repeat_count}", flush=True)
                    next_start = ended + settings.pause
                    time = np.arange(len(ch1)) * step
                    columns = np.column_stack((np.full(len(ch1), frame), time, ch1, ch2))
                    np.savetxt(output, columns, delimiter=",", fmt=("%d", "%.12e", "%.9g", "%.9g"))
                    complete_offset = output.tell()
                    check_sampling(generator_hz, step)
            complete = True
        finally:
            if pending is not None:
                if complete_offset:
                    with pending.open("r+b") as saved:
                        saved.truncate(complete_offset)
                    destination = path if complete else path.with_suffix(".csv.partial")
                    pending.replace(destination)
                    print(destination, flush=True)
                else:
                    pending.unlink(missing_ok=True)

        rows = collect(data_dir)
        save_rms_plots(data_dir, rows, per_csv=True)
        save_rms_table(data_dir, rows)
        summary = summarize(data_dir, per_csv=True)
        save_amplitude_plot(data_dir / "amplitude_vs_distance.png", summary, per_csv=True)


def main(argv=None):
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distance", metavar="CM", type=distance_suffix, help="координата в сантиметрах")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка для серии и графиков")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    capture_args = ["--difference", "--output-dir", str(args.data_dir)]
    if args.config is not None:
        capture_args.extend(("--config", str(args.config)))
    settings = parse_args(capture_args)
    try:
        record_series(settings, args.distance, args.data_dir, started)
    except KeyboardInterrupt:
        return 130
    except (AkipError, USBTMCError, ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Ошибка записи серии: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

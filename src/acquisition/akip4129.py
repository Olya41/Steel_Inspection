"""Записать кадр с АКИП-4129 в CSV и построить графики трёх и половины периода CH1."""

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime
from fcntl import flock, ioctl, LOCK_EX, LOCK_NB
from math import ceil, isclose, isfinite
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

import numpy as np

from barkhausen.acquisition.settings import read_settings, read_table
from barkhausen.acquisition.usbtmc import USBTMC, USBTMCError, USBTMC_SET_TIMEOUT
from barkhausen.waveform import fit_sinusoid_frequency, save_difference_amplitude, save_overlay, select_periods


OUTPUT_DIR = Path("data/captures")
PLOT_DIR = Path("results/waveforms")
PLOT_PERIODS = 3
DEFAULT_SECONDS = 0.1
DEFAULT_DEPTH = "100k"
DEFAULT_USB_TIMEOUT_MS = 5000
DEPTHS = {"100k": "200k", "1M": "2M", "10M": "20M"}  # Два канала → один канал.
TIMEBASE_SCALES = tuple(
    factor * 10.0**exponent
    for exponent in range(-9, 4) for factor in (1, 2, 5)
    if factor * 10.0**exponent <= 1000
)
POINTS_PER_BLOCK = 16_000
# _IOWR(91, 14, struct usbtmc_message) из linux/usb/tmc.h.
USBTMC_MESSAGE_SIZE = 12 + struct.calcsize("@P")
USBTMC_READ = (3 << 30) | (USBTMC_MESSAGE_SIZE << 16) | 0x5B0E


class AkipError(RuntimeError):
    pass


class ShortFrameError(AkipError):
    pass


def find_device():
    devices = []
    for node in sorted(Path("/sys/class/usbmisc").glob("usbtmc*")):
        usb = (node / "device").resolve().parent
        try:
            usb_id = tuple((usb / name).read_text().strip() for name in ("idVendor", "idProduct"))
        except FileNotFoundError:
            continue
        if usb_id == ("f4ec", "1011"):
            devices.append(Path("/dev") / node.name)
    if len(devices) != 1:
        raise AkipError("Для АКИП-4129 нужен один USBTMC-прибор. Проверьте USB или укажите device в [akip4129].")
    return devices[0]


def positive_duration(text):
    try:
        seconds = float(text.replace(",", "."))
    except ValueError:
        seconds = 0.0
    if not isfinite(seconds) or not 0 < seconds <= 10_000:
        raise argparse.ArgumentTypeError("Укажите длительность больше нуля и не более 10 000 с.")
    return seconds


class Akip(USBTMC):
    def read_block(self, command, byte_count, terminator):
        self.send(command)
        try:
            result = bytearray(os.read(self.fd, byte_count + 32))
            if len(result) < 3 or result[0] != ord("#") or not result[1:2].isdigit():
                raise AkipError(f"Неверный заголовок блока {command}: {bytes(result[:20])!r}.")
            header_end = 2 + int(result[1:2])
            size = result[2:header_end]
            if len(result) < header_end or not size.isdigit() or int(size) != byte_count:
                raise AkipError(f"Неверный размер блока {command}: {bytes(size)!r}, ожидалось {byte_count} байт.")

            # Прибор разбивает длинный ответ на короткие USB-пакеты. Обычный read
            # прерывается после первого, а следующий read отправил бы новый запрос.
            payload_end = header_end + byte_count
            buffer = ctypes.create_string_buffer(4096)
            message = bytearray(struct.pack("=III", len(buffer), 0, 0) + struct.pack("@P", ctypes.addressof(buffer)))
            empty_packets = 0
            while len(result) < payload_end + len(terminator):
                ioctl(self.fd, USBTMC_READ, message)
                received = struct.unpack_from("=I", message, 4)[0]
                if received:
                    result.extend(buffer[:received])
                    empty_packets = 0
                else:
                    empty_packets += 1
                    if empty_packets > 3:
                        raise AkipError(f"Неполный ответ на {command}.")
            if result[payload_end:].rstrip(b"\0") != terminator:
                raise AkipError(f"Неверное окончание блока {command}.")
        except (AkipError, OSError, KeyboardInterrupt):
            self.drain_block()
            raise
        return result[header_end:payload_end]

    def drain_block(self):
        # Убрать остаток оборванного ответа перед восстановлением настроек.
        buffer = ctypes.create_string_buffer(4096)
        message = bytearray(struct.pack("=III", len(buffer), 0, 0) + struct.pack("@P", ctypes.addressof(buffer)))
        try:
            ioctl(self.fd, USBTMC_SET_TIMEOUT, struct.pack("=I", 200))
            for _ in range(1024):
                ioctl(self.fd, USBTMC_READ, message)
        except OSError:
            pass
        finally:
            try:
                ioctl(self.fd, USBTMC_SET_TIMEOUT, struct.pack("=I", self.usb_timeout_ms))
            except OSError as error:
                print(f"Не удалось восстановить таймаут USBTMC: {error}", file=sys.stderr)

    @contextmanager
    def capture_settings(self):
        waveform_keys = ("WAV:SOUR", "WAV:WIDT", "WAV:POIN", "WAV:STAR", "WAV:INT")
        acquisition_keys = ("TIM:SCAL", "TIM:DEL", "ACQ:MDEP", "TRIG:MODE")
        original = {key: self.query(f":{key}?") for key in (*waveform_keys, *acquisition_keys)}
        mode = self.query(":ACQ:MODE?").upper()
        if mode not in ("YT", "ROLL", "XY"):
            raise AkipError(f"Неизвестный режим осциллографа: {mode!r}.")
        was_running = self.query(":TRIG:STAT?").upper() != "STOP"
        try:
            if mode != "YT":
                self.send(":ACQ:MODE YT")
                if self.query(":ACQ:MODE?").upper() != "YT":
                    raise AkipError(f"Не удалось переключиться из {mode} в YT.")
            yield
        finally:
            try:
                self.send(":WAV:STAR 0")
                self.send(":WAV:INT 1")
                self.send(":TRIG:MODE AUTO")
                self.send(":TRIG:RUN")
                for key in (*waveform_keys, *acquisition_keys):
                    self.send(f":{key} {original[key]}")
                if mode != "YT":
                    self.send(f":ACQ:MODE {mode}")
                self.send(":TRIG:RUN" if was_running else ":TRIG:STOP")
                self.query(":TRIG:STAT?")
                if mode != "YT" and self.query(":ACQ:MODE?").upper() != mode:
                    raise AkipError(f"Прибор не вернулся в режим {mode}.")
            except (AkipError, OSError, USBTMCError) as error:
                print(f"Не удалось восстановить настройки прибора: {error}", file=sys.stderr)

    def set_memory_depth(self, depth):
        self.send(f":ACQ:MDEP {depth}")
        actual = self.query(":ACQ:MDEP?")
        if actual.upper() != depth.upper():
            raise AkipError(f"Прибор установил глубину памяти {actual} вместо {depth}.")

    def capture_frame(self, seconds, depth):
        scale = next(scale for scale in TIMEBASE_SCALES if 10 * scale >= seconds)
        self.send(":TRIG:MODE AUTO")
        self.send(":TRIG:RUN")
        self.send(f":TIM:SCAL {scale:.9g}")
        self.send(":TIM:DEL 0")
        self.set_memory_depth(depth)
        actual_scale = float(self.query(":TIM:SCAL?"))
        if actual_scale <= 0 or 10 * actual_scale < seconds * (1 - 1e-8):
            raise AkipError(f"Прибор установил развёртку {actual_scale:g} с/дел, окно слишком короткое.")
        self.send(":TRIG:MODE SING")
        deadline = monotonic() + 6 + 30 * actual_scale
        forced = False
        while monotonic() < deadline:
            status = self.query(":TRIG:STAT?").upper()
            if status == "STOP":
                return
            # В состоянии ARM прибор ещё набирает отсчёты до триггера.
            if status == "READY" and not forced:
                self.send(":TRIG:MODE FTRIG")
                forced = True
            sleep(0.05)
        raise AkipError("Истекло время ожидания одиночного кадра.")

    def waveform(self, channel, seconds):
        self.send(f":WAV:SOUR C{channel}")
        self.send(":WAV:WIDT WORD")
        self.send(":WAV:STAR 0")
        self.send(":WAV:INT 1")
        descriptor = self.read_block(":WAV:PRE?", 346, b"\n")
        if not descriptor.startswith(b"WAVEDESC"):
            raise AkipError("Прибор вернул неизвестный формат описания осциллограммы.")
        width, order = struct.unpack_from("<hh", descriptor, 32)
        available, = struct.unpack_from("<i", descriptor, 116)
        scale, offset, codes_per_div = struct.unpack_from("<fff", descriptor, 156)
        step, = struct.unpack_from("<f", descriptor, 176)
        probe, = struct.unpack_from("<f", descriptor, 328)
        source, = struct.unpack_from("<h", descriptor, 344)
        if (width, order) != (1, 0) or source != channel - 1:
            raise AkipError(f"Прибор не переключился на 16-битные данные CH{channel}.")
        if not all(isfinite(value) and value > 0 for value in (scale, codes_per_div, step, probe)) or not isfinite(offset):
            raise AkipError(f"Прибор вернул неверные параметры CH{channel}.")
        count = ceil(seconds / step)
        if count > available:
            if not isclose(available * step, seconds, rel_tol=1e-7):
                raise ShortFrameError(f"Кадр CH{channel} содержит только {available * step:.6g} с.")
            count = available
        codes = np.empty(count, dtype="<i2")
        for start in range(0, count, POINTS_PER_BLOCK):
            length = min(count - start, POINTS_PER_BLOCK)
            self.send(f":WAV:POIN {length}")
            self.send(f":WAV:STAR {start}")
            if int(self.query(":WAV:STAR?")) != start:
                raise AkipError(f"Прибор не установил начальный отсчёт {start} для CH{channel}.")
            block = self.read_block(":WAV:DATA?", 2 * length, b"\n\n")
            codes[start:start + length] = np.frombuffer(block, dtype="<i2")
        return codes * (scale * probe / codes_per_div) - offset * probe, step

    def record_frame(self, channels, seconds, depth):
        try:
            values, steps = self.read_frame(channels, seconds, depth)
        except ShortFrameError as error:
            print(f"{error} Повторяю захват кадра…", flush=True)
            values, steps = self.read_frame(channels, seconds, depth)
        if len(set(steps)) != 1 or len({len(samples) for samples in values}) != 1:
            raise AkipError("Прибор вернул разные временные сетки для CH1 и CH2.")
        return values, steps[0]

    def read_frame(self, channels, seconds, depth):
        self.capture_frame(seconds, depth)
        values, steps = zip(*(self.waveform(ch, seconds) for ch in channels))
        return values, steps

    def generator_frequency(self):
        answer = self.query("C1:PAVA? FREQ").partition(",")[2].strip().lower().removesuffix("hz")
        try:
            frequency = float(answer)
        except ValueError:
            frequency = 0
        if 0.0008 <= frequency <= 100e6:
            return frequency

        # Аппаратный счётчик может измерить частоту даже на коротком кадре.
        if self.query(":TRIG:TYPE?").upper() == "EDGE" and self.query(":TRIG:EDGE:SOUR?").upper() == "C1":
            try:
                frequency = float(self.query(":TRIG:FREQ?"))
            except ValueError:
                return None
            if 0.0008 <= frequency <= 100e6:
                return frequency
        return None


def save_csv(output_dir, channels, values, step, *, filename_suffix=""):
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = output_dir / f"akip4129_{stamp}{filename_suffix}.csv"
    labels = ("Time [s]", *(f"CH{channel} [V]" for channel in channels))
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, suffix=".csv.part", delete=False) as file:
            pending = Path(file.name)
            time = np.arange(len(values[0])) * step
            np.savetxt(file, np.column_stack((time, *values)), delimiter=",",
                       fmt=("%.12e", *("%.9g" for _ in channels)), header=",".join(labels), comments="")
        pending.replace(output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return output


def parse_args(argv, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("seconds", nargs="?", type=positive_duration,
                        help="переопределить длительность из [akip4129], в секундах")
    parser.add_argument("--depth", choices=DEPTHS, help="переопределить глубину памяти при двух каналах")
    parser.add_argument("--device", type=Path, help="переопределить путь к устройству USBTMC")
    parser.add_argument("--output-dir", type=Path, help="переопределить папку для CSV")
    parser.add_argument("--config", type=Path, help="файл TOML (по умолчанию settings.toml)")
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument("--csv-only", action="store_true", help="сохранить CSV без построения графиков")
    plots.add_argument("--difference", action="store_true",
                       help="сохранить график амплитуды синусоиды CH1 − CH2")
    args = parser.parse_args(argv)
    location, data = read_settings(parser, args.config.expanduser() if args.config is not None else None)
    settings = read_table(parser, location, data, "akip4129", {
        "seconds": (int, float), "depth": (str,), "usb_timeout_ms": (int,),
        "device": (str,), "output_dir": (str,), "plot_dir": (str,),
        "N_times": (int,), "delta_t": (int, float),
    }, nonnegative=("delta_t",))
    seconds = settings.get("seconds", DEFAULT_SECONDS)
    depth = settings.get("depth", DEFAULT_DEPTH)
    timeout = settings.get("usb_timeout_ms", DEFAULT_USB_TIMEOUT_MS)
    if seconds > 10_000:
        parser.error(f"{location}: akip4129.seconds должен быть не более 10 000 с.")
    if depth not in DEPTHS:
        choices = ", ".join(f'"{value}"' for value in DEPTHS)
        parser.error(f"{location}: akip4129.depth должен иметь одно из значений: {choices}.")
    if not 100 <= timeout <= 0xFFFFFFFF:
        parser.error(f"{location}: akip4129.usb_timeout_ms должен быть от 100 до 4294967295 мс (USBTMC).")

    args.seconds = args.seconds if args.seconds is not None else seconds
    args.depth = args.depth or depth
    args.repeat_count = settings.get("N_times", 1)
    args.pause = settings.get("delta_t", 0)
    args.usb_timeout_ms = timeout
    if args.device is None and "device" in settings:
        args.device = location.parent / Path(settings["device"]).expanduser()
    if args.output_dir is None:
        args.output_dir = (location.parent / Path(settings["output_dir"]).expanduser()
                           if "output_dir" in settings else OUTPUT_DIR)
    args.plot_dir = (location.parent / Path(settings["plot_dir"]).expanduser()
                     if "plot_dir" in settings else PLOT_DIR)
    return args


def save_recording(args, channels, values, step, filename_suffix):
    output = save_csv(args.output_dir.expanduser(), channels, values, step, filename_suffix=filename_suffix)
    print(f"Сохранено {len(values[0]):,} отсчётов на канал · {1 / step:.6g} выб/с.\n{output}", flush=True)
    return output


def check_sampling(generator_hz, step):
    if generator_hz is not None and generator_hz >= 0.5 / step:
        raise AkipError(f"CSV сохранён, но для оценки амплитуды синусоиды {generator_hz:.6g} Гц "
                        f"частоты дискретизации {1 / step:.6g} выб/с недостаточно. "
                        "Уменьшите длительность кадра или увеличьте глубину памяти.")


@contextmanager
def connected_scope(args):
    device = args.device.expanduser() if args.device is not None else find_device()
    with Akip(device, usb_timeout_ms=args.usb_timeout_ms) as scope:
        try:
            flock(scope.fd, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise AkipError("Этот прибор уже используется другим экземпляром программы.") from error
        identity = scope.query("*IDN?")
        model = identity.split(",")[1:2]
        if not model or (model[0] != "100M" and "4129" not in model[0]):
            raise AkipError(f"Ожидался АКИП-4129. Прибор ответил {identity!r}.")
        channels = [ch for ch in (1, 2) if scope.query(f":CHAN{ch}:SWIT?").upper() == "ON"]
        if not channels:
            raise AkipError("Включите CH1 или CH2 на осциллографе.")
        if args.difference and channels != [1, 2]:
            raise AkipError("Для записи разности включите оба канала, CH1 и CH2.")
        sequence = scope.query(":ACQ:SEQ?")
        if sequence.upper() != "OFF":
            raise AkipError(f"Выключите сегментированную запись Sequence на приборе (текущее значение: {sequence}).")
        yield scope, identity, channels


def main(argv=None, *, description=__doc__, filename_suffix="", save_amplitude_png=True):
    args = parse_args(argv, description)

    try:
        with connected_scope(args) as (scope, identity, channels):
            # Измерить частоту до смены развёртки, пока сигнал виден на приборе.
            generator_hz = scope.generator_frequency() if args.difference else None
            depth = args.depth if len(channels) == 2 else DEPTHS[args.depth]
            names = ", ".join(f"CH{ch}" for ch in channels)
            print(f"{identity}\nЗапись {args.seconds:g} с · {names}…", flush=True)
            with scope.capture_settings():
                values, step = scope.record_frame(channels, args.seconds, depth)
                output = save_recording(args, channels, values, step, filename_suffix)

                if args.csv_only:
                    return 0

                if not args.difference:
                    if channels != [1, 2]:
                        raise AkipError("Для графика включите оба канала. Генератор должен быть подключён к CH1.")
                    bounds = select_periods(values[0], PLOT_PERIODS)
                    separate = bounds is None
                    if separate:
                        frequency = scope.generator_frequency()
                        if frequency is not None:
                            print("Для графика снимаю отдельный кадр по частоте CH1…", flush=True)
                            values, step = scope.record_frame(channels, 8 / frequency, depth)
                            bounds = select_periods(values[0], PLOT_PERIODS)
                        if bounds is None:
                            raise AkipError("Не удалось выделить три полных периода. Проверьте сигнал на CH1.")

        if args.difference:
            check_sampling(generator_hz, step)
            if not save_amplitude_png:
                return 0
            difference = values[0] - values[1]
            time = np.arange(len(difference)) * step
            frequency = fit_sinusoid_frequency(time, values[0], step)
            path = output.with_name(f"{output.stem}_amplitude.png")
            print(save_difference_amplitude(path, difference, step, frequency))
            return 0

        args.plot_dir.mkdir(parents=True, exist_ok=True)
        first, last = bounds
        half_period = (last - first) / (2 * PLOT_PERIODS)
        plots = (
            ("3periods", PLOT_PERIODS, bounds),
            ("half_period", 0.5, (first, first + half_period)),
        )
        traces = np.asarray(values)
        for suffix, periods, window in plots:
            plot_path = args.plot_dir / f"{output.stem}_{suffix}_overlay.png"
            print(save_overlay(plot_path, traces, step, ("CH1", "CH2"), period_count=periods,
                               separate=separate, period_bounds=window, independent_y=True))
    except KeyboardInterrupt:
        return 130
    except (AkipError, USBTMCError, ImportError, OSError, ValueError) as error:
        print(f"Ошибка записи: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

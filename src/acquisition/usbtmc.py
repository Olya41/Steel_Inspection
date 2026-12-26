"""Текстовые команды SCPI через устройство Linux USBTMC."""

import errno
from fcntl import ioctl
import os
import struct
import sys


# _IOW(91, 10, __u32) для Linux x86/ARM (linux/usb/tmc.h).
USBTMC_SET_TIMEOUT = 0x40045B0A


class USBTMCError(RuntimeError):
    pass


class USBTMC:
    error_type = USBTMCError
    transport_error_type = USBTMCError

    def __init__(self, path, *, usb_timeout_ms=None):
        self.path = path
        self.usb_timeout_ms = usb_timeout_ms

    def __enter__(self):
        try:
            self.fd = os.open(self.path, os.O_RDWR)
        except PermissionError as error:
            raise self.error_type(
                f"Нет доступа к {self.path}. Для текущего подключения дайте своему пользователю права:\n"
                f'sudo setfacl -m "u:$(id -un):rw" {self.path}'
            ) from error
        if self.usb_timeout_ms is not None:
            try:
                ioctl(self.fd, USBTMC_SET_TIMEOUT, struct.pack("=I", self.usb_timeout_ms))
            except OSError as error:
                os.close(self.fd)
                raise self.error_type(f"{self.path}: не удалось задать таймаут USBTMC: {error}") from error
        return self

    def __exit__(self, _type, value, _traceback):
        try:
            os.close(self.fd)
        except OSError as error:
            if value is None:
                raise
            print(f"{self.path}: ошибка закрытия USBTMC: {error}", file=sys.stderr)

    def io_error(self, operation, command, error):
        reason = error.strerror or str(error)
        if error.errno in (errno.ENODEV, errno.ESHUTDOWN, errno.ENXIO):
            reason = "устройство USBTMC отключено"
        elif error.errno == errno.ETIMEDOUT:
            reason = "истёк таймаут USBTMC"
        return self.transport_error_type(f"{self.path}: {operation} {command!r}: {reason} (errno {error.errno}).")

    def send(self, command):
        data = (command + "\n").encode("ascii")
        try:
            sent = os.write(self.fd, data)
        except OSError as error:
            raise self.io_error("отправка", command, error) from error
        if sent != len(data):
            raise self.transport_error_type(f"{self.path}: команду {command!r} отправили частично ({sent}/{len(data)} байт).")

    def fetch(self, command):
        self.send(command)
        try:
            answer = os.read(self.fd, 65_536)
        except OSError as error:
            raise self.io_error("чтение ответа на", command, error) from error
        if not answer:
            raise self.transport_error_type(f"{self.path}: пустой ответ на {command!r}.")
        return answer

    def query(self, command):
        return self.fetch(command).decode("ascii").strip()

"""Подключение к файлам и сетевым источникам. Локальная сеть по умолчанию закрыта."""

import os
import socket
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2

EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi")
LIMIT = 512 * 1024 * 1024


def validate_url(value):
    if not value or len(value) > 2048 or any(c.isspace() for c in value) or "\\" in value:
        raise ValueError("Нужна прямая ссылка без пробелов.")
    try:
        url = urlsplit(value)
        port = url.port
        host = url.hostname
    except ValueError as exc:
        raise ValueError("Проверьте адрес и порт.") from exc
    if url.scheme not in ("http", "https", "rtsp", "rtsps") or not host or port == 0:
        raise ValueError("Укажите HTTP, HTTPS или RTSP и имя сервера.")
    if url.username is not None or url.password is not None:
        raise ValueError("Не передавайте в ссылке логин и пароль.")
    try:
        addresses = socket.getaddrinfo(host, port or 80, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("Сервер не найден. Проверьте имя и подключение.") from exc
    allowed = {a.strip().lower() for a in os.getenv("MONITOR_HOSTS", "").split(",") if a.strip()}
    if host.lower() not in allowed:
        for addr in addresses:
            ip = ip_address(addr[4][0])
            if not ip.is_global or ip.is_multicast:
                raise ValueError(
                    "Доступ к локальному адресу закрыт. Для своей камеры укажите MONITOR_HOSTS при запуске."
                )
    return url


class CheckedRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_video(value, path, stop):
    request = Request(value, headers={"User-Agent": "DisciplineMonitor/1.0"})
    try:
        with build_opener(CheckedRedirect()).open(request, timeout=12) as src, path.open("wb") as dest:
            if "text/" in src.headers.get("Content-Type", ""):
                raise ValueError("Ссылка ведёт на страницу. Нужна прямая ссылка на видео.")
            while not stop.is_set():
                block = src.read(256 * 1024)
                if not block:
                    break
                if dest.tell() + len(block) > LIMIT:
                    raise ValueError("Размер видео превышает 512 МБ.")
                dest.write(block)
    except OSError as exc:
        raise ValueError("Скачать видео не удалось. Проверьте ссылку и доступ к файлу.") from exc


def prepare(value, directory, stop):
    parsed = validate_url(value)
    suffix = Path(parsed.path).suffix.lower()
    if parsed.scheme in ("http", "https") and suffix in EXTENSIONS:
        target = directory / ("input" + suffix)
        download_video(value, target, stop)
        return target
    return value


def open_video(source):
    if isinstance(source, Path):
        # Ограничиваем вход загруженными видеоконтейнерами. Плейлисты здесь не нужны.
        with source.open("rb") as file:
            header = file.read(16)
        avi = header[:4] == b"RIFF" and header[8:12] == b"AVI "
        mov = header[4:8] in (b"ftyp", b"wide", b"moov", b"mdat", b"free")
        mkv = header[:4] == bytes.fromhex("1a45dfa3")
        if not (avi or mov or mkv):
            raise ValueError("Неизвестный формат. Выберите видео MP4, AVI, MOV или MKV.")
    args = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000]
    return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, args)

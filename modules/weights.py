"""Загрузка по запросу. Проверяем контрольные суммы до открытия моделей."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen
from zipfile import ZipFile

from .detector import ROOT

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
BUFFALO = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
CHECK = {
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_recognition_sface_2021dec.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "w600k_r50.onnx": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
}
LOCK = Lock()


def valid(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == CHECK[path.name]


def install(stream, target):
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as f:
        tmp = Path(f.name)
        try:
            copyfileobj(stream, f, 1024 * 1024)
            f.close()
            with tmp.open("rb") as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != CHECK[target.name]:
                    raise ValueError("Скачанный файл модели не прошёл проверку.")
            tmp.replace(target)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def face_paths(dim, folder=ROOT / "models"):
    folder.mkdir(exist_ok=True)
    targets = [folder / x for x in (list(CHECK)[:2] if dim == 128 else list(CHECK)[2:])]
    with LOCK:
        if all(map(valid, targets)):
            return targets
        if dim == 128:
            for target in targets:
                if not valid(target):
                    group = target.name.rsplit("_", 1)[0]
                    with urlopen(ZOO + group + "/" + target.name, timeout=60) as stream:
                        install(stream, target)
        else:
            with NamedTemporaryFile(suffix=".zip") as archive:
                with urlopen(BUFFALO, timeout=90) as stream:
                    copyfileobj(stream, archive, 1024 * 1024)
                with ZipFile(archive) as z:
                    for target in targets:
                        with z.open(target.name) as data:
                            install(data, target)
    return targets

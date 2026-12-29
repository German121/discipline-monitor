"""Кадры с камеры через канал Streamlit, если сеть блокирует WebRTC."""

from base64 import b64decode
from io import BytesIO
from time import monotonic

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from .detector import DISPLAY, ROOT


capture = st.components.v2.component(
    "lesson_camera",
    html="""
        <div class="viewer"><video playsinline autoplay muted></video><canvas></canvas></div>
        <div role="status"></div>
    """,
    css="""
        .viewer {position:relative; overflow:hidden; border-radius:4px; background:#182233}
        video {display:block;width:100%;height:auto;min-height:150px}
        canvas {position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
        [role=status] {font:14px/1.4 sans-serif;color:#993725}
    """,
    js=(ROOT / "modules" / "camera.js").read_text(encoding="utf-8"),
)


def decode_frame(data):
    if not isinstance(data, str) or len(data) > 1_400_000:
        raise ValueError("Неверный размер кадра")
    raw = b64decode(data, validate=True)
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if not (1 < image.width <= 960 and 1 < image.height <= 960):
            raise ValueError("Неверное разрешение камеры")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Кадр не читается")
    return frame


@st.fragment
def browser_camera(run, run_id):
    if not run.running:
        return
    marks = [
        {
            "box": list(map(int, det.box)),
            "person": det.kind == "person",
            "text": f"{'Глаза закрыты' if det.evidence == 'eyes' else DISPLAY[det.kind]} {det.score:.0%}",
        }
        for det in run.detections
    ]
    result = capture(
        key=f"capture_{run_id}",
        data={"marks": marks, "size": run.shape, "received": run.frames},
        on_packet_change=lambda: None,
    )
    if result.packet is None:
        return
    try:
        frame = decode_frame(result.packet)
        with run.processing:
            if run.running and not run.stop.is_set():
                run.process(frame, run._clock(monotonic()), camera=True)
    except (ValueError, OSError, RuntimeError, cv2.error, Image.DecompressionBombError):
        run.error = "Не удалось обработать кадр. Остановите камеру и попробуйте другой режим."
        run.finish()

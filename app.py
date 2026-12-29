"""Проектная работа № 6, часть 2. Запуск из корня проекта — streamlit run app.py."""

import json
import logging
import os
from pathlib import Path

import cv2
import streamlit as st
from modules.detector import LABELS, ROOT
from modules.fusion import ClassroomDetector
from modules.faces import face_model
from modules.interface import downloads, example, journal, registry
from modules.reports import clock
from modules.tracker import Settings
from modules.worker import Monitor
from streamlit_webrtc import WebRtcMode, webrtc_streamer

st.set_page_config(
    page_title="Мониторинг занятия",
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(
    "<style>" + (ROOT / "style.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True
)
ss = st.session_state
for key, value in {"students": {}, "form_id": 0, "run_id": 0, "monitor": None}.items():
    if key not in ss:
        ss[key] = value


@st.cache_resource(show_spinner=False, max_entries=1)
def load_detector(model_revision):
    cv2.setNumThreads(1)
    return ClassroomDetector()


@st.cache_resource(show_spinner=False)
def load_faces(dim):
    return face_model(dim)


def reset():
    if ss.monitor:
        ss.monitor.clear()
        ss.monitor = None
    ss.pop("files", None)
    ss.run_id += 1


def start(source, settings, upload, address):
    model = None
    if ss.students:
        dim = next(iter(ss.students.values())).vector.size
        with st.spinner("Подготовка модели лиц. При первом запуске загружаются веса…"):
            model = load_faces(dim)
    with st.spinner("Подготовка детектора…"):
        monitor = Monitor(load_detector("sleep-v4"), settings, model, ss.students, source)
    if source == "Файл":
        path = monitor.folder / ("input" + Path(upload.name).suffix.lower())
        with path.open("wb") as dest:
            dest.write(upload.getbuffer())
    reset()
    ss.monitor = monitor
    if source != "Камера":
        monitor.launch(path if source == "Файл" else address.strip())


def inputs(locked):
    with st.sidebar:
        st.markdown(
            '<div class="side-title"><svg width="22" height="22" viewBox="0 0 24 24" '
            'stroke="currentColor" fill="none" stroke-width="1.7" aria-hidden="true">'
            '<path d="M2 6h5m5 0h10M2 17h11m5 0h4"/>'
            '<circle cx="9.5" cy="6" r="2.5"/><circle cx="15.5" cy="17" r="2.5"/>'
            '</svg>Настройки</div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### Источник видео")
        source = st.radio(
            "Источник",
            ["Файл", "Ссылка", "Камера"],
            index=2 if st.query_params.get("camera", os.getenv("MONITOR_START_CAMERA")) == "1" else 0,
            horizontal=True,
            key="video_source",
            width="stretch",
            disabled=locked,
            label_visibility="collapsed",
        )
        direct = False
        if source == "Камера":
            direct = (
                st.radio(
                    "Передача видео",
                    ["Через Streamlit", "WebRTC"],
                    disabled=locked,
                    help="Для показа по ссылке начните с первого режима. WebRTC даёт более плавное видео в подходящей сети.",
                )
                == "Через Streamlit"
            )
        st.divider()
        st.markdown("##### Распознавание")
        conf = st.slider(
            "Порог уверенности",
            0.10,
            1.0,
            0.30,
            0.05,
            disabled=locked,
            help="Оценка учитывает детектор и проверку предмета. Увеличьте порог при ложных срабатываниях.",
        )
        minimum = st.slider(
            "Минимум для события, с",
            0.0,
            5.0,
            1.0 if direct else 2.0,
            0.25,
            key="minimum_cam" if direct else "minimum",
            disabled=locked,
        )
        buffer = st.slider("Запись после события, с", 1, 30, 2, disabled=locked)
        stride = st.slider(
            "Проверять каждый N-й кадр",
            1,
            5,
            1 if direct else 4,
            key="interval_cam" if direct else "interval",
            disabled=locked,
            help="Промежуточные кадры сохраняются в роликах с исходной скоростью.",
        )
        threshold = st.slider(
            "Сходство лиц",
            0.0,
            1.0,
            0.363,
            0.001,
            format="%.3f",
            disabled=locked,
            help="Косинусное сходство. При слабом совпадении имя остаётся неизвестным.",
        )
        eye_seconds = st.slider(
            "Закрытые глаза, с", 1.0, 5.0, 2.0, 0.25,
            disabled=locked,
            help="После заданного времени закрытых глаз появится «Сон». Можно наклонить голову или положить её набок. Открытие глаз сбрасывает отсчёт. Оба глаза должны быть видны. Короткий сбой распознавания до половины секунды допускается.",
        )
        st.divider()
        st.markdown("##### События")
        cs = st.container(key="class_filter").columns(2, gap="small")
        enabled = tuple(
            k for i, (k, v) in enumerate(LABELS.items()) if cs[i % 2].checkbox(v, True, disabled=locked)
        )
        st.divider()
        hide = st.toggle(
            "Скрыть изображение",
            disabled=source == "Камера",
            help="На экране остаются рамки без исходного видео. Выгрузки содержат кадры.",
        )
        if st.button(
            "Очистить журнал",
            icon=":material/delete_outline:",
            width="stretch",
            disabled=locked or ss.monitor is None,
        ):
            reset()
            st.rerun()
        st.caption("Для записи нужно согласие участников.")
    return (
        source,
        Settings(conf, buffer, stride, minimum, threshold, enabled, eye_seconds),
        hide and source != "Камера",
        direct,
    )


def camera(run):
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    if os.getenv("MONITOR_ICE"):
        servers = json.loads(os.environ["MONITOR_ICE"])
    return webrtc_streamer(
        key=f"lesson_camera_{ss.run_id}",
        mode=WebRtcMode.SENDRECV,
        desired_playing_state=True,
        video_frame_callback=run.callback,
        on_video_ended=run.finish,
        rtc_configuration={"iceServers": servers},
        media_stream_constraints={
            "video": {
                "width": {"ideal": 960},
                "height": {"ideal": 540},
                "frameRate": {"ideal": 18, "max": 25},
            },
            "audio": False,
        },
        async_processing=True,
        translations={
            "start": "Включить камеру",
            "stop": "Остановить",
            "select_device": "Выбрать камеру",
            "device_ask_permission": "Разрешите доступ к камере в браузере.",
            "device_access_denied": "Браузер не разрешил доступ к камере.",
            "device_not_available": "Камера недоступна.",
        },
    )


def preview(state, hidden, source, ready):
    if state and state["image"]:
        st.empty().image(state["hidden"] if hidden else state["image"], width="stretch")
        if state["total"]:
            st.progress(min(1.0, state["frames"] / state["total"]))
        info = f"{clock(state['t'])}   ·   {state['frames']:,} кадров".replace(",", " ")
        if state["total"]:
            info += f"   ·   {min(100, 100 * state['frames'] / state['total']):.0f}%"
        st.caption(info + "   ·   " + state["status"])
    elif state and state["running"]:
        st.info(state["status"] + "…")
    else:
        label = {
            "Камера": "Камера выключена",
            "Ссылка": "Нет подключения",
            "Файл": "Видео не выбрано",
        }[source]
        hint = {
            "Камера": "Нажмите «Запустить» и разрешите доступ к камере",
            "Ссылка": "Укажите адрес видео под окном просмотра",
            "Файл": "Выберите видео под окном просмотра",
        }[source]
        if ready and source != "Камера":
            label, hint = "Источник выбран", "Нажмите «Запустить» для просмотра"
        drawing = {
            "Камера": (
                '<rect x="5" y="12" width="35" height="28" rx="4"/>'
                '<path d="M40 21 53 14V38L40 31Z"/><circle cx="14" cy="20" r="2"/>'
            ),
            "Ссылка": (
                '<path d="m24 20 7-7a11 11 0 0 1 16 16l-7 7M34 32l-7 7a11 11 0 0 1-16-16l7-7M21 34l16-16"/>'
            ),
            "Файл": (
                '<rect x="6" y="8" width="46" height="36" rx="2"/>'
                '<path d="M13 8v36M45 8v36M6 17h7M6 26h7M6 35h7M45 17h7M45 26h7M45 35h7M24 18l12 8-12 8Z"/>'
            ),
        }[source]
        st.markdown(
            f"""<div class="screen">
            <svg width="58" height="52" viewBox="0 0 58 52" fill="none" stroke="currentColor"
            stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">{drawing}</svg>
            <strong>{label}</strong><span>{hint}</span>
            <div class="timecode">00:00.0</div></div>""",
            unsafe_allow_html=True,
        )


def panel(source, cfg, hidden, locked, direct):
    run = ss.monitor
    refresh_live = locked
    a, b = st.columns([1.82, 1], gap="large")
    with a:
        st.markdown("#### Область просмотра")
        viewer = st.container() if source == "Камера" and locked else None
        left_slot = st.empty()
        upload, address = None, ""
        if source == "Файл":
            upload = st.file_uploader(
                "Видео занятия",
                type=["mp4", "avi", "mov", "mkv"],
                key="lesson_file",
                max_upload_size=500,
                disabled=locked,
                label_visibility="collapsed",
            )
        elif source == "Ссылка":
            address = st.text_input(
                "Ссылка на файл или трансляцию",
                placeholder="https://…/lesson.mp4  или  rtsp://…",
                disabled=locked,
                max_chars=2048,
            )
        ready = (
            upload is not None
            if source == "Файл"
            else bool(address.strip())
            if source == "Ссылка"
            else True
        )
        if not cfg.classes:
            st.warning("Отметьте хотя бы один тип события.")
        x, y = st.container(key="transport").columns(2, gap="small")
        if x.button(
            "Начать заново" if run and not locked else "Запустить",
            type="primary",
            width="stretch",
            icon=":material/play_arrow:",
            disabled=locked or not ready or not cfg.classes,
            help="При новом запуске текущий журнал будет очищен." if run and not locked else None,
        ):
            try:
                start(source, cfg, upload, address)
                st.rerun()
            except Exception as exc:
                logging.getLogger(__name__).error("Ошибка обработки (%s)", type(exc).__name__)
                st.error(
                    f"Не удалось подготовить модели ({type(exc).__name__}). "
                    "Проверьте папку models и доступ к сети для первой загрузки."
                )
        # Завершаем обработку до перерисовки страницы, даже если в этот момент
        # пришёл ещё один кадр и Streamlit поставил в очередь обновление камеры.
        y.button(
            "Остановить",
            key="stop_monitor",
            icon=":material/stop:",
            width="stretch",
            disabled=not locked,
            on_click=run.cancel if locked else None,
        )
        if viewer is not None:
            # Кнопки должны быть готовы до перезапуска страницы при подключении WebRTC.
            with viewer:
                if direct:
                    from modules.browser_camera import browser_camera

                    browser_camera(run, ss.run_id)
                else:
                    refresh_live = camera(run).state.playing or not run.running
        if source == "Камера":
            st.caption(
                "Покажите предмет на уровне груди на 3–5 секунд. "
                "На сервер передаётся только видео без звука."
            )

    right_slot = b.empty()

    @st.fragment(run_every=0.45 if refresh_live else None)
    def refresh():
        state = run.snapshot() if run else None
        if locked and not state["running"]:
            st.rerun()
        with left_slot.container():
            if source == "Камера" and locked:
                if state["frames"]:
                    st.caption(
                        f"Камера включена · {clock(state['t'])} · Кадров — {state['frames']} "
                        f"· Людей в кадре — {state['people']}"
                    )
                else:
                    if direct:
                        st.caption("Ожидание камеры. Проверьте разрешение на видео в браузере.")
                    else:
                        st.caption(
                            "Если видео не появляется, нажмите «Остановить» и выберите «Через Streamlit»."
                        )
            else:
                preview(state, hidden, source, ready)
            if state and state["error"]:
                st.error(state["error"])
        with right_slot.container():
            journal(state["events"] if state else [], run.settings.classes if run else cfg.classes)

    refresh()
    if not locked and run and run.frames:
        downloads(run, run.events, hidden)


active = ss.monitor is not None and ss.monitor.running
source, cfg, hidden, direct = inputs(active)
st.markdown(
    '<div class="mast" data-model-revision="sleep-v4"><div class="main-title" role="heading" aria-level="1">Мониторинг дисциплины</div>'
    '<span>Проектная работа № 6, часть 2</span></div>',
    unsafe_allow_html=True,
)
main, faces, sample = st.tabs(["Мониторинг", "База лиц", "Пример результата"])
with main:
    panel(source, cfg, hidden, active, direct)
with faces:
    registry(active, load_faces)
with sample:
    example()

st.markdown(
    '<div class="details"><span>YOLO26s, YOLO26n, MobileNetV3</span>'
    f'<span>Участников в базе — {len(ss.students)}</span></div>',
    unsafe_allow_html=True,
)

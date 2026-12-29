"""Представление журнала и управление базой текущего сеанса."""

import logging
from collections import Counter

import pandas as pd
import streamlit as st

from .detector import LABELS, ROOT
from .faces import UNKNOWN, check_name, dump_db, read_db, register
from .reports import clock, csv_report, package, word_report
from .timeline import COLORS, timeline


def registry(locked, load_faces):
    ss = st.session_state
    db = ss.students
    dim = next(iter(db.values())).vector.size if db else 128
    if locked:
        st.info("Чтобы изменить базу, остановите мониторинг.")
    if ss.get("notice"):
        st.success(ss.pop("notice"))
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Регистрация")
        st.caption(
            "Добавьте от 1 до 10 снимков с согласия участника. На каждом снимке должно быть одно лицо."
        )
        seq = ss.form_id
        name = st.text_input(
            "Имя или код студента",
            placeholder="Например, P1",
            max_chars=60,
            disabled=locked,
            key=f"student_{seq}",
        )
        photos = st.file_uploader(
            "Фотографии",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            disabled=locked,
            key=f"photos_{seq}",
            max_upload_size=12,
        )
        take = st.toggle(
            "Сделать снимок камерой", value=False, key=f"photo_mode_{seq}", disabled=locked
        )
        shot = st.camera_input("Снимок", key=f"shot_{seq}", disabled=locked) if take else None
        if st.button("Зарегистрировать", type="primary", icon=":material/person_add:", disabled=locked):
            try:
                key = check_name(name)
                if key in db:
                    raise ValueError("Такое имя уже есть. Выберите другое или удалите старую запись.")
                images = [f.getvalue() for f in photos] + ([shot.getvalue()] if shot else [])
                if not 1 <= len(images) <= 10:
                    raise ValueError("Добавьте от 1 до 10 снимков.")
                with st.spinner("Проверяю фотографии…"):
                    student = register(load_faces(dim), images)
                db[key] = student
                ss.form_id += 1
                ss.notice = f"Запись добавлена. Снимков — {student.count}."
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                logging.getLogger(__name__).error("Ошибка обработки (%s)", type(exc).__name__)
                st.error(
                    "Не удалось прочитать фото или загрузить модель. Проверьте файлы и соединение."
                )
        st.divider()
        st.markdown("#### Импорт из первой части")
        saved = st.file_uploader(
            "База faces_db.pkl", type=["pkl"], disabled=locked, max_upload_size=2, key=f"db_{seq}"
        )
        if st.button("Загрузить базу", icon=":material/upload:", disabled=locked or saved is None):
            try:
                incoming = read_db(saved.getvalue())
                if db and next(iter(incoming.values())).vector.size != dim:
                    raise ValueError(
                        "В базе другая модель. Перед импортом удалите записи прежнего формата."
                    )
                if set(db) & set(incoming):
                    raise ValueError("Имена в базе повторяются. Удалите дубликаты перед загрузкой.")
                db.update(incoming)
                ss.form_id += 1
                ss.notice = f"Добавлено записей — {len(incoming)}."
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
    with right:
        st.subheader(f"Участники ({len(db)})")
        st.caption("YuNet / SFace · 128 признаков" if dim == 128 else "SCRFD / ArcFace · 512 признаков")
        if not db:
            st.markdown(
                '<div class="empty"><b>Нет зарегистрированных участников</b>'
                '<span>Добавьте фотографии или загрузите готовую базу.</span></div>',
                unsafe_allow_html=True,
            )
        for name, student in list(db.items()):
            a, b, c = st.columns([1, 3, 1.1], vertical_alignment="center")
            if student.preview:
                a.image(student.preview, width=65)
            else:
                a.markdown("### :material/account_circle:")
            b.text(name)
            b.caption(f"Снимков — {student.count}" if student.count else "Из базы первой части")
            if c.button("Удалить", key="del_" + name, disabled=locked):
                del db[name]
                st.rerun()
        if db:
            st.download_button(
                "Сохранить базу",
                dump_db(db),
                "faces_db.pkl",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )
        st.caption(
            "База доступна до закрытия вкладки. Для показа используйте условные имена."
        )


def journal(events, selected):
    counts = Counter(e.kind for e in events)
    active = sum(e.state != "Готово" for e in events)
    known = sum(e.person != UNKNOWN for e in events)
    st.markdown("#### Журнал нарушений")
    st.markdown(
        '<div class="counters">'
        + "".join(
            f"<div><span>{caption}</span><strong>{num}</strong></div>"
            for caption, num in [("Всего", len(events)), ("Сейчас", active), ("С именем", known)]
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    if events:
        data = pd.DataFrame(
            [
                {
                    "№": e.id,
                    "Начало": clock(e.start),
                    "Тип": LABELS[e.kind],
                    "Сек.": round(e.duration, 1),
                    "Участник": e.person if e.state == "Готово" else e.state,
                    "Видео": e.clip.name if e.state == "Готово" else "Запись",
                }
                for e in reversed(events)
            ]
        )
        st.dataframe(
            data,
            hide_index=True,
            width="stretch",
            height=min(250, 36 + 35 * len(events) + 3),
            column_config={
                "№": st.column_config.NumberColumn(width=40),
                "Сек.": st.column_config.NumberColumn(format="%.1f", width=55),
            },
        )
    else:
        st.markdown(
            '<div class="journal-head"><span>Начало</span><span>Событие</span><span>Участник</span></div>'
            '<div class="empty"><b>Записей пока нет</b>'
            '<span>Здесь появятся события, которые продлились дольше заданного минимума.</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("##### События по типам")
    high = max(1, max(counts.values(), default=0))
    parts = []
    for k in selected:
        parts.append(
            f'<div class="bar" style="--type-color:{COLORS[k]}">'
            f'<span>{LABELS[k]}</span><div><i style="width:{counts[k] * 100 / high:.2f}%"></i></div>'
            f'<b>{counts[k]}</b></div>'
        )
    st.markdown('<div class="breakdown">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def example():
    """Обезличенные результаты завершённого прогона, отдельно от журнала текущего сеанса."""
    st.markdown("#### Проверка по сценарию")
    st.caption(
        "Постановочная запись с одним участником. Обработан каждый 15-й кадр, всего 646 кадров. База лиц не использовалась."
    )
    path = ROOT / "screenshots"
    st.image((path / "timeline.svg").read_text(encoding="utf-8"), width="stretch")
    rows = [
        ("Еда", 0.0, 19.4, 0.0, 14.064),
        ("Телефон", 45.75, 55.0, 46.224, 54.768),
        ("Напиток", 89.9, 98.8, 90.448, 97.984),
        ("Сон", 131.25, 150.25, 131.152, 150.240),
        ("Еда", 197.5, 239.75, 200.0, 239.695),
    ]
    table = []
    for label, a, b, c, d in rows:
        intersection = max(0, min(b, d) - max(a, c))
        union = (b - a) + (d - c) - intersection
        table.append(
            {
                "Тип": label,
                "Сценарий": f"{clock(a)} – {clock(b)}",
                "Журнал": f"{clock(c)} – {clock(d)}",
                "tIoU": round(intersection / union, 3),
            }
        )
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown("#### Сравнение со сценарием")
        st.dataframe(
            pd.DataFrame(table),
            hide_index=True,
            width="stretch",
            column_config={"tIoU": st.column_config.NumberColumn(format="%.3f")},
        )
        st.caption(
            "Чем ближе tIoU к единице, тем точнее совпали интервалы. "
            "Самое большое расхождение у первого эпизода с едой. В журнал попали 14,06 из 19,40 секунды."
        )
    with right:
        st.markdown("#### Кадр с отметкой модели")
        st.image(str(path / "detection.jpg"), width="stretch")
        st.caption(
            "На отметке 00:51,2 обнаружены человек и телефон. Изображение участника скрыто."
        )


def downloads(run, events, hidden):
    ss = st.session_state
    if "files" not in ss:
        ss.files = (word_report(run, events), csv_report(events))
    document, journal_data = ss.files
    st.divider()
    if events:
        st.image(timeline(events, run.t, run.settings.classes), width="stretch")
    st.markdown("#### Отчёт и фрагменты")
    a, b, c = st.columns([1, 1, 1.35])
    a.download_button(
        "Отчёт Word",
        document,
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        icon=":material/description:",
        on_click="ignore",
        width="stretch",
    )
    b.download_button(
        "Журнал CSV",
        journal_data,
        "journal.csv",
        "text/csv",
        icon=":material/table_view:",
        on_click="ignore",
        width="stretch",
    )
    if events and sum(e.clip.stat().st_size for e in events) >= 120_000_000:
        c.caption("Комплект больше 120 МБ. Скачивайте фрагменты по отдельности.")
    elif events:
        c.download_button(
            "Весь комплект ZIP",
            lambda: package(document, journal_data, events),
            "lesson.zip",
            "application/zip",
            icon=":material/folder_zip:",
            width="stretch",
            on_click="ignore",
        )
    if events:
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        chosen = a.selectbox(
            "Фрагмент для проверки",
            range(len(events)),
            format_func=lambda i: (
                f"№ {events[i].id}  ·  {clock(events[i].start)}  ·  {LABELS[events[i].kind]}  ·  {events[i].person}"
            ),
            key=f"chosen_{ss.run_id}",
        )
        e = events[chosen]
        b.download_button(
            "Скачать MP4",
            e.clip.read_bytes(),
            e.clip.name,
            "video/mp4",
            on_click="ignore",
            width="stretch",
            icon=":material/download:",
        )
        if hidden:
            st.caption(
                "Кадры скрыты только на экране. В отчёте и роликах сохраняются исходные изображения."
            )
        else:
            with st.expander("Проверить событие по кадру и видео"):
                x, y = st.columns([3, 2])
                x.image(e.snapshot, width="stretch", caption="Кадр с наибольшей уверенностью")
                y.video(e.clip.read_bytes())
                y.caption(
                    "Сходство с базой — "
                    + (f"{e.similarity:.3f}" if e.similarity is not None else "нет оценки")
                )

"""Выгрузка журнала и отчёта с кадрами. Ролики лежат рядом с документом."""

import csv
from collections import Counter
from io import BytesIO, StringIO
from zipfile import ZIP_STORED, ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

from .detector import LABELS
from .faces import UNKNOWN


def clock(seconds):
    minutes, rest = divmod(round(seconds * 10), 600)
    return f"{minutes:02d}:{rest // 10:02d}.{rest % 10}"


def csv_report(events):
    f = StringIO(newline="")
    out = csv.writer(f, delimiter=";")
    out.writerow(
        [
            "№",
            "Начало",
            "Конец",
            "Тип",
            "Длительность, с",
            "Участник",
            "Сходство",
            "Уверенность, макс.",
            "Видеозапись",
            "Начало, с",
            "Конец, с",
        ]
    )
    for e in events:
        out.writerow(
            [
                e.id,
                clock(e.start),
                clock(e.end),
                LABELS[e.kind],
                round(e.duration, 3),
                e.person,
                e.similarity if e.similarity is not None else "",
                round(e.score, 4),
                e.clip.name,
                round(e.start, 3),
                round(e.end, 3),
            ]
        )
    return f.getvalue().encode("utf-8-sig")


def add_link(p, filename):
    rel = p.part.relate_to(filename, RT.HYPERLINK, is_external=True)
    tag = OxmlElement("w:hyperlink")
    tag.set(qn("r:id"), rel)
    run = p.add_run(filename)
    run.font.underline = True
    tag.append(run._r)
    p._p.append(tag)


def picture(p, data, max_width, max_height):
    with Image.open(BytesIO(data)) as img:
        w, h = img.size
    p.add_run().add_picture(BytesIO(data), width=Cm(min(max_width, max_height * w / h)))


def word_report(run, events):
    doc = Document()
    doc.core_properties.author = "Герман Сташевич"
    doc.core_properties.title = "Мониторинг занятия"
    doc.core_properties.comments = ""
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2)
    section.top_margin = section.bottom_margin = Cm(2)
    for style, size in [("Normal", 12), ("Heading 1", 17), ("Heading 2", 14)]:
        s = doc.styles[style]
        s.font.name, s.font.size, s.font.color.rgb = "Times New Roman", Pt(size), RGBColor(0, 0, 0)
        s.paragraph_format.space_before = Pt(0)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.line_spacing = 1.08
    foot = section.footer.paragraphs[0]
    foot.alignment = Align.RIGHT
    foot.add_run("Мониторинг занятия     /     ").font.size = Pt(10)
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    foot._p.append(page)

    doc.add_heading("Журнал наблюдения за занятием", 1)
    doc.add_paragraph(
        f"{run.source}   ·   {clock(run.t)}   ·   Кадров — {run.frames}   ·   Проверок YOLO26n — {run.inferences}"
    )
    s = run.settings
    doc.add_paragraph(
        f"Порог уверенности {s.confidence:.2f}. Шаг по кадрам — {s.stride}. "
        f"Минимальная длительность — {s.minimum:g} с. Буфер в конце — {s.buffer} с. "
        f"Порог сходства лиц — {s.similarity:.3f}."
    )
    if run.error or run.stop.is_set():
        doc.add_paragraph("Обработка завершилась досрочно. В отчёт вошло только просмотренное время.")
    identified = sum(e.person != UNKNOWN for e in events)
    counts = Counter(e.kind for e in events)
    doc.add_heading(f"Всего эпизодов — {len(events)}, с распознанным лицом — {identified}", 2)
    doc.add_paragraph("   ·   ".join(f"{LABELS[k]} — {counts[k]}" for k in s.classes))
    rows = [["№", "Начало", "Конец", "Тип", "Секунды", "Участник"]]
    for e in events:
        rows.append(
            [str(e.id), clock(e.start), clock(e.end), LABELS[e.kind], f"{e.duration:.1f}", e.person]
        )
    tab = doc.add_table(rows=0, cols=6)
    tab.style, tab.autofit = "Table Grid", False
    for col, w in zip(tab.columns, [1.0, 2.4, 2.4, 2.8, 2.3, 6.1]):
        col.width = Cm(w)
    for i, data in enumerate(rows):
        row = tab.add_row()
        props = row._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if i == 0:
            props.append(OxmlElement("w:tblHeader"))
        for cell, value in zip(row.cells, data):
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
            r = p.add_run(value)
            r.bold = i == 0
            r.font.size = Pt(11)
            if i == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E6EFEC")
                cell._tc.get_or_add_tcPr().append(shading)
    doc.add_paragraph()
    doc.add_paragraph(
        "Длительность учитывает только время события. Видеофрагмент может начаться "
        "раньше и закончиться позже, чтобы был виден контекст."
    )
    doc.add_paragraph(
        "Рамка указывает, что именно нашла модель. По одному положению головы нельзя "
        "установить, что человек спал. Перед выводом нужно посмотреть фрагмент."
    )
    if events:
        doc.add_paragraph("Чтобы открыть ссылки, извлеките документ и видео в одну папку.")
    for i, e in enumerate(events):
        if i % 2 == 0:
            doc.add_page_break()
            doc.add_heading("Кадры для проверки", 1)
        doc.add_heading(
            f"{e.id}. {LABELS[e.kind]}     {clock(e.start)} – {clock(e.end)}     ({e.duration:.1f} с)",
            2,
        )
        p = doc.add_paragraph()
        p.add_run(e.person).bold = True
        if e.similarity is not None:
            p.add_run(f"   ·   Сходство {e.similarity:.3f}")
        p.add_run(f"   ·   Уверенность детектора {e.score:.0%}")
        p = doc.add_paragraph()
        picture(p, e.snapshot, 11.5, 6.45)
        if e.portrait:
            p.add_run("     ")
            picture(p, e.portrait, 3.6, 4)
        p = doc.add_paragraph("Видео   ")
        add_link(p, e.clip.name)
        p.paragraph_format.space_after = Pt(16)
    f = BytesIO()
    doc.save(f)
    return f.getvalue()


def package(doc, journal, events):
    f = BytesIO()
    with ZipFile(f, "w", ZIP_STORED) as archive:
        archive.writestr("report.docx", doc)
        archive.writestr("journal.csv", journal)
        for e in events:
            archive.write(e.clip, e.clip.name)
    return f.getvalue()

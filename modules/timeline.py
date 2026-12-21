"""Временная шкала журнала. На ней нет имён и изображений участников."""

from .detector import LABELS
from .reports import clock

COLORS = {"phone_usage": "#137865", "sleeping": "#8967AF", "drink": "#C27B21", "food": "#447885"}


def timeline(events, total, classes):
    duration = max(0.1, total)
    height = 96 + 44 * len(classes)
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {height}" '
            f'width="980" height="{height}" font-family="Arial, sans-serif" font-size="15" fill="#203837">'
        ),
        f'<rect width="980" height="{height}" rx="16" fill="#F5F8F7"/>',
        '<text x="24" y="32" font-size="18" font-weight="bold">Эпизоды по времени</text>',
        f'<text x="954" y="32" text-anchor="end">Время записи · {clock(total)}</text>',
    ]
    for j in range(6):
        x = 130 + 160 * j
        parts.append(f'<path d="M{x} 53V{height - 42}" stroke="#CFDAD6" stroke-dasharray="4 4"/>')
        parts.append(
            f'<text x="{x}" y="{height - 18}" text-anchor="middle" fill="#516762" '
            f'font-size="14">{clock(total * j / 5)}</text>'
        )
    for index, key in enumerate(classes):
        y = 74 + index * 44
        parts.append(f'<text x="24" y="{y + 5}">{LABELS[key]}</text>')
        parts.append(f'<rect x="130" y="{y - 8}" width="800" height="16" rx="5" fill="#E4EDE9"/>')
        for e in events:
            if e.kind == key:
                x = 130 + 800 * e.start / duration
                w = max(2.0, 800 * e.duration / duration)
                parts.append(
                    f'<rect x="{x:.2f}" y="{y - 10}" width="{w:.2f}" height="20" rx="3" '
                    f'fill="{COLORS[key]}"><title>№ {e.id} · {clock(e.start)} – '
                    f"{clock(e.end)}</title></rect>"
                )
    return "".join(parts) + "</svg>"

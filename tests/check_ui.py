"""Тест интерфейса для GitHub Actions. Флаг --cloud проверяет публичное демо."""

import re
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

out = Path("ui-test")
out.mkdir(exist_ok=True)


def check_cloud(browser):
    # Новый контекст Chromium без входа в Streamlit. В кадре только тестовый узор.
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    try:
        page.goto("https://german121-discipline-monitor.streamlit.app/?camera=1", wait_until="domcontentloaded", timeout=60000)
        app = page.frame_locator('iframe[title="streamlitApp"]')
        expect(app.get_by_text("Через Streamlit", exact=True)).to_be_visible(timeout=90000)
        expect(app.get_by_text("MobileNetV3", exact=False)).to_be_visible(timeout=30000)
        expect(app.get_by_text("Камера выключена", exact=True)).to_be_visible(timeout=30000)
        expect(app.get_by_text("С именем", exact=True)).to_be_visible(timeout=30000)
        expect(app.get_by_test_id("stSlider").filter(has_text="Закрытые глаза, с").get_by_role("slider")).to_have_value("2", timeout=30000)
        expect(app.locator(".mast .main-title")).to_be_visible(timeout=15000)
        expect(app.locator(".mast")).to_have_attribute("data-model-revision", "food-drink-sleep-v3")
        app.get_by_role("button", name="Запустить").click(timeout=15000)
        expect(
            app.get_by_text(re.compile(r"Камера включена.*Кадров — (?:[6-9]|[1-9][0-9]+)"))
        ).to_be_visible(timeout=45000)
        page.screenshot(path=out / "cloud.png")
        app.get_by_role("button", name="Остановить").first.click(timeout=15000)
        expect(app.get_by_text("Отчёт и фрагменты", exact=True)).to_be_visible(timeout=30000)
        expect(app.locator(".viewer video")).to_have_count(0)
        expect(app.get_by_test_id("stException")).to_have_count(0)
        print("Streamlit Cloud принял не менее 6 кадров. Камера остановлена, отчёт готов.")
    except Exception:
        print("Состояние страницы", page.title(), page.locator("body").inner_text()[:300])
        print("Сообщение приложения", app.get_by_test_id("stAlert").all_text_contents()[:2])
        page.screenshot(path=out / "cloud-error.png")
        raise
    finally:
        page.close()


with sync_playwright() as p:
    flags = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
    if "--cloud" not in sys.argv:
        # В локальном тесте Chromium и сервер работают на одном runner без mDNS.
        flags.append("--disable-features=WebRtcHideLocalIpsWithMdns")
    browser = p.chromium.launch(args=flags)
    if "--cloud" in sys.argv:
        try:
            check_cloud(browser)
        finally:
            browser.close()
        sys.exit(0)
    page = browser.new_page(viewport={"width": 1540, "height": 1080}, locale="ru-RU")
    page.on("pageerror", lambda error: print("Ошибка страницы", str(error)[:200]))
    page.on("console", lambda msg: print(msg.text[:250]) if msg.type == "error" else None)
    page.goto("http://127.0.0.1:8501")
    try:
        expect(page.get_by_text("Журнал нарушений", exact=True)).to_be_visible(timeout=45000)
        expect(page.get_by_role("button", name="Запустить")).to_be_disabled()
        expect(page.get_by_text("Область просмотра")).to_be_visible()
        expect(page.get_by_test_id("stException")).to_have_count(0)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=out / "monitor.png", animations="disabled")
        page.get_by_role("tab", name="База лиц").click()
        expect(page.get_by_text("Регистрация", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Загрузить базу")).to_be_disabled()
        expect(page.get_by_test_id("stException")).to_have_count(0)
        page.evaluate(
            "Promise.all(document.getAnimations().filter(x => x.effect.getTiming().iterations < Infinity).map(x => x.finished.catch(() => {})))"
        )
        page.screenshot(path=out / "database.png", animations="disabled")
        page.get_by_role("tab", name="Пример результата").click()
        expect(page.get_by_text("Проверка по сценарию", exact=True)).to_be_visible()
        expect(page.get_by_test_id("stDataFrame").first).to_be_visible()
        expect(page.get_by_test_id("stException")).to_have_count(0)
        page.evaluate("Promise.all([...document.images].map(im => im.decode()))")
        page.wait_for_function(
            """() => {
            const table = document.querySelector('[data-testid="stDataFrame"]');
            return table && table.getBoundingClientRect().width > 400;
        }""",
            timeout=15000,
        )
        page.screenshot(path=out / "example.png", animations="disabled")
        page.get_by_role("tab", name="Мониторинг").click()

        # Чтение тестового видео от загрузки в браузере до получения журнала.
        sample = out / "empty.avi"
        writer = cv2.VideoWriter(str(sample), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (320, 180))
        for _ in range(36):
            writer.write(np.full((180, 320, 3), 90, np.uint8))
        writer.release()
        page.locator('input[type="file"]').first.set_input_files(sample)
        page.get_by_role("button", name="Запустить").click(timeout=20000)
        expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_be_visible(timeout=45000)
        expect(page.get_by_test_id("stException")).to_have_count(0)
        with page.expect_download(timeout=15000) as export:
            page.get_by_text("Журнал CSV", exact=True).click()
        assert export.value.suggested_filename == "journal.csv"
        assert "Длительность" in export.value.path().read_text(encoding="utf-8-sig")
        page.get_by_role("button", name="Очистить журнал").click()
        expect(page.get_by_role("button", name="Очистить журнал")).to_be_disabled(timeout=15000)
        expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_have_count(0)
        page.get_by_text("Ссылка", exact=True).first.click()
        link = page.get_by_placeholder("https://", exact=False)
        expect(link).to_be_visible()
        # Отдаём этот же файл с временного HTTP-сервера внутри тестового окружения.
        handler = partial(SimpleHTTPRequestHandler, directory=str(out))
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
            Thread(target=http.serve_forever, daemon=True).start()
            try:
                link.fill(f"http://127.0.0.1:{http.server_port}/empty.avi")
                link.press("Enter")
                page.get_by_role("button", name="Запустить").click(timeout=15000)
                expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_be_visible(timeout=30000)
                expect(page.get_by_text("36 кадров", exact=False)).to_be_visible()
            finally:
                http.shutdown()
        page.get_by_role("button", name="Очистить журнал").click()
        expect(page.get_by_role("button", name="Очистить журнал")).to_be_disabled(timeout=15000)
        expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_have_count(0)
        page.get_by_text("Камера", exact=True).first.click()
        expect(page.get_by_text("Камера выключена", exact=True)).to_be_visible(timeout=15000)
        page.set_viewport_size({"width": 1366, "height": 768})
        page.screenshot(path=out / "camera.png", animations="disabled")
        selector = page.locator(".st-key-video_source")
        expect(selector.get_by_text("Источник", exact=True)).to_be_hidden()
        for name in ("Файл", "Ссылка", "Камера"):
            option = selector.get_by_text(name, exact=True)
            expect(option).to_be_visible()
            assert option.bounding_box()["height"] < 30, name
        page.set_viewport_size({"width": 1540, "height": 1080})
        # Камера из тестовой сборки Chromium, без доступа к физическим устройствам.
        expect(page.get_by_text("Через Streamlit", exact=True)).to_be_visible()
        page.get_by_role("button", name="Запустить").click(timeout=15000)
        expect(
            page.get_by_text(re.compile(r"Камера включена.*Кадров — (?:[6-9]|[1-9][0-9]+)"))
        ).to_be_visible(timeout=30000)
        page.get_by_role("button", name="Остановить").first.click()
        expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_be_visible(timeout=20000)
        expect(page.locator(".viewer video")).to_have_count(0)
        page.get_by_role("button", name="Очистить журнал").click()
        expect(page.get_by_role("button", name="Очистить журнал")).to_be_disabled(timeout=15000)
        expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_have_count(0)
        expect(page.get_by_text("Камера выключена", exact=True)).to_be_visible()
        # Оба режима проверяются в отдельных сеансах, чтобы Chromium
        # завершил захват предыдущим компонентом перед новым соединением.
        page.goto("http://127.0.0.1:8501/?camera=1")
        expect(page.get_by_text("Камера выключена", exact=True)).to_be_visible(timeout=20000)
        page.get_by_text("WebRTC", exact=True).click()
        expect(page.get_by_role("slider").nth(3)).to_have_value("4", timeout=10000)
        page.get_by_role("button", name="Запустить").click(timeout=15000)
        expect(page.get_by_text(re.compile(r"Камера включена.*Кадров — [1-9]"))).to_be_visible(
            timeout=40000
        )
        page.get_by_role("button", name="Остановить").first.click()
        expect(page.get_by_text("Отчёт и фрагменты", exact=True)).to_be_visible(timeout=20000)
        expect(page.get_by_test_id("stException")).to_have_count(0)
        page.goto("http://127.0.0.1:8501/?camera=1")
        expect(page.get_by_text("Через Streamlit", exact=True)).to_be_visible(timeout=15000)
        expect(page.get_by_role("button", name="Запустить")).to_be_enabled()
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, locale="ru-RU")
        mobile.goto("http://127.0.0.1:8501/?camera=1")
        expect(mobile.get_by_text("Камера выключена", exact=True)).to_be_visible(timeout=20000)
        expect(mobile.get_by_role("button", name="Запустить")).to_be_in_viewport()
        mobile.screenshot(path=out / "phone.png", animations="disabled")
        mobile.get_by_role("button", name="Запустить").click(trial=True, timeout=5000)
        for title in ("Запустить", "Остановить"):
            rect = mobile.get_by_role("button", name=title).bounding_box()
            assert rect and rect["x"] >= 0 and rect["x"] + rect["width"] <= 391, (title, rect)
        mobile.close()
    except Exception:
        for frame in page.frames[1:]:
            if "webrtc" in frame.url and not frame.is_detached():
                print("WebRTC", frame.locator("body").inner_text(timeout=3000)[:400])
        page.screenshot(path=out / "error.png")
        raise
    finally:
        browser.close()

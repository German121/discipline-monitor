"""Тест интерфейса для GitHub Actions. Запускается на пустом сеансе локального приложения."""

from pathlib import Path

from playwright.sync_api import expect, sync_playwright

out = Path("ui-test")
out.mkdir(exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1540, "height": 1080}, locale="ru-RU")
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
        page.screenshot(path=out / "database.png", animations="disabled")
        page.get_by_role("tab", name="Мониторинг").click()
        page.get_by_text("Ссылка", exact=True).first.click()
        expect(page.get_by_placeholder("https://", exact=False)).to_be_visible()
        page.get_by_text("Камера", exact=True).first.click()
        expect(page.get_by_role("button", name="Запустить")).to_be_enabled()
        expect(page.get_by_test_id("stException")).to_have_count(0)
    except Exception:
        page.screenshot(path=out / "error.png")
        raise
    finally:
        browser.close()

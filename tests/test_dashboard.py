"""Test du studio sur un serveur local démarré avec le frontend compilé."""
import base64
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("PACTE_URL"), reason="Définir PACTE_URL pour tester le dashboard.")
def test_dashboard_desktop_and_mobile():
    from playwright.sync_api import sync_playwright, expect

    expect.set_options(timeout=60000)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("PACTE_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width":1440, "height":1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(os.environ["PACTE_URL"])
        button = lambda name: page.get_by_role("button", name=name, exact=True)
        expect(page.get_by_text("Modèles chargés", exact=True)).to_be_visible()
        expect(button("Choisir une photo")).to_be_visible()
        expect(page.locator(".studio img")).to_have_count(0)
        button("Exemples du jeu de test").click()
        page.get_by_label("Classe réelle").select_option("no_obstacle")
        with page.expect_response(lambda r: "/analyze?mode=vision" in r.url) as request:
            page.locator(".sample").first.click()
        expect(page.locator(".generated-summary")).to_have_text(request.value.json()["results"][0]["summary"])

        scene = ROOT / "dataset/demo_scenes/scene_01.jpg"
        page.locator('input[type=file]').set_input_files(str(scene))
        expect(page.locator(".generated-summary")).to_contain_text("Obstacle")
        with page.expect_response(lambda r: "/analyze?mode=focus" in r.url) as request:
            button("Objet principal").click()
        expect(page.locator(".generated-summary")).to_have_text(request.value.json()["results"][0]["summary"])
        button("Voir l’original").click()
        expect(page.locator(".canvas img")).to_have_attribute("alt", scene.name)
        button("Agrandir la photo").click()
        expect(page.get_by_role("dialog")).to_be_visible()
        page.keyboard.press("Escape")
        button("Tous les objets").click()
        expect(page.locator(".generated-summary")).to_contain_text("Obstacle")
        expect(page.get_by_role("link", name="Télécharger l’image annotée")).to_be_visible()
        button("Comparer les modèles").click()
        expect(page.locator(".selected-row")).to_be_visible()
        button("Les 7 types d’obstacles").click()
        expect(page.locator(".matrix tbody tr")).to_have_count(7)
        button("Données & méthode").click()
        expect(page.get_by_role("heading",name="Répartition effective des images")).to_be_visible()
        button("Tester une image").click()
        for width, height in [(375,812),(812,375)]:
            page.set_viewport_size({"width":width, "height":height})
            expect(page.locator(".canvas img")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        button("Fermer les photos").click()
        fixture = ROOT / "tests/fixtures/road734.png"
        transfer = page.evaluate_handle("""data => {
            const dt = new DataTransfer();
            dt.items.add(new File([Uint8Array.from(atob(data), c => c.charCodeAt(0))], 'route.png', {type:'image/png'}));
            return dt;
        }""", base64.b64encode(fixture.read_bytes()).decode())
        page.locator("body").dispatch_event("dragenter", {"dataTransfer":transfer})
        expect(page.locator(".drag-overlay")).to_be_visible()
        page.locator("body").dispatch_event("drop", {"dataTransfer":transfer})
        expect(page.locator(".generated-summary")).to_contain_text("panneau routier")
        page.locator('input[type=file]').set_input_files([
            {"name":"illisible.png","mimeType":"image/png","buffer":b"invalid"},
            {"name":"panneaux.png","mimeType":"image/png","buffer":fixture.read_bytes()},
        ])
        expect(page.locator(".photo [role=alert]")).to_be_visible()
        button("panneaux.png").click()
        expect(page.locator(".generated-summary")).to_contain_text("panneau routier")
        assert not errors, errors
        browser.close()

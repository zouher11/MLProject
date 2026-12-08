"""Test navigateur facultatif : démarrer le serveur, puis définir PACTE_URL.

Installer playwright si nécessaire : pip install playwright ; playwright install chromium.
"""
import os
import base64
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("PACTE_URL"),reason="Définir PACTE_URL pour tester un serveur local démarré.")
def test_dashboard_desktop_and_mobile():
    from playwright.sync_api import sync_playwright, expect
    expect.set_options(timeout=30000)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=os.environ.get("PACTE_BROWSER_EXECUTABLE"))
        page=browser.new_page(viewport={"width":1440,"height":1000})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.goto(os.environ["PACTE_URL"])
        metrics=page.request.get(os.environ["PACTE_URL"]+"/api/metrics").json()
        expect(page.get_by_text("Modèles chargés",exact=True)).to_be_visible()
        expect(page.locator(".empty-preview")).to_be_visible()
        expect(page.locator(".analysis-page img")).to_have_count(0)
        page.get_by_role("button",name="Essayer une image du jeu de test").click()
        page.get_by_role("button",name="Analyser cet exemple").first.click()
        expect(page.locator(".result-card")).to_have_count(1)
        expect(page.locator(".result-card .annotated-image")).to_be_visible()
        expect(page.locator(".result-card")).not_to_contain_text("Décision binaire")
        page.get_by_role("button",name="Essayer une image du jeu de test").click()
        page.locator(".examples select").select_option("no_obstacle")
        negatives=[e for e in page.request.get(os.environ["PACTE_URL"]+"/api/examples").json()
                   if e["class_name"]=="no_obstacle"][:6]
        expected=[page.request.post(os.environ["PACTE_URL"]+f"/api/examples/{e['id']}/analyze?mode=vision").json()["results"][0]
                  for e in negatives]
        page.get_by_role("button",name="Analyser cet exemple").first.click()
        # L'interface restitue le résultat réel, y compris une non-localisation.
        expect(page.locator(".generated-summary")).to_have_text(expected[0]["summary"])
        expect(page.locator(".result-card")).not_to_contain_text("Interprétation illustrative")
        # Import de deux images : le même chemin que l'utilisateur.
        paths=[str(next((ROOT/"dataset/test"/c).glob("*.png"))) for c in ("traffic_light","traffic_sign")]
        page.locator('input[type="file"]').set_input_files(paths)
        page.get_by_role("button",name="Analyser",exact=True).click()
        expect(page.locator(".result-card")).to_have_count(2)
        page.get_by_role("button",name="Comparer les modèles",exact=True).click()
        expect(page.locator(".selected-row")).to_contain_text(metrics["tasks"]["binary"]["selected"])
        page.get_by_role("button",name="Les 7 types d’obstacles",exact=True).click()
        expect(page.locator(".selected-row")).to_contain_text(metrics["tasks"]["obstacle_type"]["selected"])
        expect(page.locator(".matrix tbody tr")).to_have_count(7)
        page.get_by_role("button",name="Données & méthode",exact=True).click()
        expect(page.get_by_role("heading",name="Répartition effective des images")).to_be_visible()
        page.set_viewport_size({"width":390,"height":844})
        page.get_by_role("button",name="Tester une image",exact=True).click()
        expect(page.locator(".turn .result-card")).to_have_count(2)
        page.locator(".past-turn summary").first.click()
        expect(page.locator(".past-turn[open] .result-card")).to_be_visible()
        page.get_by_role("button",name="Nouvelle analyse").click()
        expect(page.get_by_role("heading",level=1)).to_contain_text("analysons-nous")
        # Déposer un vrai PNG, retirer la pièce jointe, puis déposer et analyser.
        image_path=Path(paths[0])
        transfer=page.evaluate_handle("""({name,data}) => {
            const dt = new DataTransfer();
            const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
            dt.items.add(new File([bytes], name, {type:'image/png'}));
            return dt;
        }""", {"name":image_path.name,"data":base64.b64encode(image_path.read_bytes()).decode()})
        workspace=page.locator(".analysis-workspace")
        workspace.dispatch_event("dragenter",{"dataTransfer":transfer})
        expect(page.get_by_text("Déposez vos images ici",exact=True)).to_be_visible()
        workspace.dispatch_event("drop",{"dataTransfer":transfer})
        expect(page.locator(".drag-overlay")).to_have_count(0)
        expect(page.locator(".previews figure")).to_have_count(1)
        page.get_by_role("button",name=f"Retirer {image_path.name}").click()
        expect(page.get_by_role("button",name="Analyser",exact=True)).to_be_disabled()
        workspace.dispatch_event("drop",{"dataTransfer":transfer})
        page.get_by_role("button",name="Analyser",exact=True).click()
        expect(page.locator(".result-card")).to_have_count(1)
        page.get_by_role("button",name="Nouvelle analyse").click()
        expect(page.locator(".result-card")).to_have_count(0)
        expect(page.locator(".previews figure")).to_have_count(0)
        # Même photo complète : un cadre en Focus, plusieurs en Vision.
        scene=ROOT/"dataset/demo_scenes/scene_01.jpg"
        page.get_by_role("radio",name="Focus · un objet",exact=True).check()
        page.locator('input[type="file"]').set_input_files(str(scene))
        page.get_by_role("button",name="Analyser",exact=True).click()
        expect(page.locator(".result-card .tag")).to_have_text("Road ai Focus")
        expect(page.locator(".annotated-image")).to_be_visible()
        page.get_by_role("button",name="Agrandir l’image annotée").click()
        expect(page.get_by_role("dialog",name="Image annotée agrandie")).to_be_visible()
        page.get_by_role("button",name="Fermer",exact=True).click()
        expect(page.get_by_role("dialog",name="Image annotée agrandie")).not_to_be_visible()
        page.get_by_role("radio",name="Vision · plusieurs objets",exact=True).check()
        # Changer de mode conserve l'image, pour comparer sans la réimporter.
        expect(page.locator(".previews figure")).to_have_count(1)
        page.get_by_role("button",name="Analyser",exact=True).click()
        expect(page.locator(".result-card .tag")).to_have_text("Road ai Vision")
        expect(page.locator(".object-list li").first).to_be_visible()
        expect(page.locator(".generated-summary")).to_contain_text("Obstacle : oui")
        # Un fichier illisible dans un nouvel envoi ne bloque pas la photo suivante.
        page.locator('input[type="file"]').set_input_files([
            {"name":"illisible.png", "mimeType":"image/png", "buffer":b"invalid"},
            {"name":"panneaux.png", "mimeType":"image/png", "buffer":(ROOT/"tests/fixtures/road734.png").read_bytes()},
        ])
        page.get_by_role("button",name="Analyser",exact=True).click()
        expect(page.locator(".turn [role=alert]")).to_contain_text("illisible.png")
        expect(page.locator(".turn .generated-summary")).to_contain_text("panneau routier")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors,errors
        browser.close()

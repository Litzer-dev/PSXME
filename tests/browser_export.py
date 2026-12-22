"""Optional browser integration check. Requires Playwright with Chromium installed."""
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import socket
import struct
import threading
import time
import zipfile

import uvicorn
from backend.server import app
from backend.texture_ai import available
from PIL import Image
from playwright.sync_api import sync_playwright


def check_godot(archive):
    engine = os.environ.get("GODOT_BIN")
    if not engine:
        return
    with tempfile.TemporaryDirectory() as folder:
        archive.extractall(folder)
        Path(folder, "project.godot").write_text('config_version=5\n[application]\nconfig/name="ExportCheck"\n')
        Path(folder, "verify.gd").write_text(Path("tests/verify.gd").read_text())
        for args in [["--import"], ["--script", "verify.gd"]]:
            result = subprocess.run([engine, "--headless", "--path", folder, *args],
                                    capture_output=True, timeout=60, text=True, errors="replace")
            output = result.stdout + result.stderr
            if result.returncode or "ERROR:" in output or ("--script" in args and "PASS" not in output):
                raise RuntimeError(output[-2200:])
        print("Godot import and runtime check passed")


def verify(page, url):
    page.on("pageerror", lambda err: print(str(err)[:300]))
    page.on("console", lambda msg: print(msg.text[:400]) if msg.type == "error" else None)
    page.goto(url)
    status = page.locator("#statusText")
    try:
        page.wait_for_function("document.querySelector('#statusText').textContent.includes('ready')")
        for width in (320, 390, 768, 981, 1280, 1440):
            page.set_viewport_size({"width": width, "height": 860})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            if width <= 980:
                page.click('[data-panel="right"]')
            page.click('[data-tool="render"]')
            assert page.locator('#selRenderRes').is_visible()
            page.click('[data-tool="texture"]')
            page.click('[data-era="hero"]')
            assert page.locator('#selTexRes').input_value() == '256'
            page.click('[data-era="classic"]')
            if width <= 980:
                page.click('[data-panel="left"]')
            page.click('#focusView')
            assert not page.locator('.panel-left').is_visible()
            page.click('#focusView')
        page.click('#btnOpenGallery')
        page.wait_for_selector('#galleryModal')
        page.click('#btnCloseGallery')
        page.click('[data-cam="face"]')
        page.click('[data-cam="front"]')
        page.click('[data-anim="walk"]')
        page.click('[data-anim="idle"]')
        page.click('#openExport')
        page.keyboard.press('Escape')
        assert not page.locator('#exportDialog').is_visible()
        print("Layout and control checks passed")
        page.locator('[data-tool="hair"]').click()
        page.select_option("#selHairStyle", "Hair_13_Bob_Cut")
        page.wait_for_function("document.querySelector('#statusText').textContent.includes('Applied hairstyle')")
        if all(available().values()):
            # Synthetic RGBA capture with a bounded gap in the shirt.
            image = Image.new("RGBA", (400, 800), (158, 135, 120, 255))
            image.paste((0, 0, 0, 0), (170, 300, 215, 335))
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            page.locator('[data-tool="texture"]').click()
            page.uncheck("#chkRemoveBg")
            page.locator("#rngRestore").fill("0.45")
            page.check("#chkRepair")
            page.set_input_files("#inputFront", {"name": "fixture.png", "mimeType": "image/png",
                                                "buffer": stream.getvalue()})
            page.wait_for_function("document.querySelector('#textureAiStatus').textContent.includes('GFPGAN')",
                                   timeout=90000)
            note = page.locator("#textureAiStatus").inner_text()
            print("Bake status", note)
            assert "LaMa" in note and "unavailable" not in note
        page.click("#openExport")
        for button in ("#btnExportGodot", "#btnExportGlb"):
            with page.expect_download(timeout=12000) as download:
                page.locator(button).click()
            data = download.value.path().read_bytes()
            if button == "#btnExportGodot":
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    check_godot(archive)
                    data = archive.read("PSXME/character.glb")
            size = struct.unpack_from("<I", data, 12)[0]
            gltf = json.loads(data[20:20+size])
            assert not gltf.get("animations")
            assert len(gltf["skins"]) == 1
            assert len(gltf["images"]) == 2
            assert all("bufferView" in image for image in gltf["images"])
            assert any(n.get("name") == "PSXME_Modular_Hair" for n in gltf["nodes"])
            print(button, "verified body and hair textures, skeleton, no clips")
    finally:
        print(status.inner_text())


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(300):
                if server.started:
                    break
                time.sleep(.1)
            assert server.started
            with sync_playwright() as pw:
                browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
                verify(browser.new_page(), "http://127.0.0.1:%d/" % sock.getsockname()[1])
                browser.close()
        finally:
            server.should_exit = True
            thread.join(5)

"""Exercise the actual server processes and browser against disposable media."""
import contextlib
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo/gaming-clip-demo.mp4"


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def launch(env, number):
    proc = subprocess.Popen([sys.executable, "-u", "webapp/server.py", "--no-browser", "--port", str(number)],
                            env=env, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            if "Press Ctrl+C" in line:
                break
        else:
            raise RuntimeError("server failed to start")
        yield f"http://127.0.0.1:{number}"
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def main():
    password = secrets.token_urlsafe()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as browser_api:
        env = dict(os.environ, CLIP_WORK_ROOT=tmp, CLIP_PASSWORD=password, CLIP_MAX_SECONDS="120",
                   CLIP_PREVIEW_MB="12", CLIP_MAX_JOBS="3")
        number = port()
        with launch(env, number) as url:
            client = browser_api.request.new_context(base_url=url)
            assert client.get("/healthz").json() == {"ok": True}
            assert client.get("/api/health").status == 401
            assert client.post("/api/demo").status == 401
            browser = browser_api.chromium.launch(channel=os.getenv("CHROME_CHANNEL") or None)
            context = browser.new_context(http_credentials={"username": "clip", "password": password}, base_url=url)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto("/")
            expect(page.locator("#engineNote")).to_contain_text("Ready")
            page.locator("#fileInput").set_input_files({"name":"bad.wav","mimeType":"audio/wav","buffer":b"broken"})
            expect(page.locator("#errorSection")).to_be_visible(timeout=15000)
            page.locator("#errorRetry").click()
            page.locator("#fileInput").set_input_files(DEMO)
            expect(page.locator("#resultSection")).to_be_visible(timeout=90000)
            assert page.locator(".w").count() > 60
            assert page.locator(".legend-chip").count() == 3
            media = page.locator("#player").get_attribute("src")
            second = subprocess.run([sys.executable, "webapp/server.py", "--no-browser", "--port", str(number)],
                                    cwd=ROOT, env=env, capture_output=True, timeout=10)
            assert second.returncode != 0 and b"Could not listen" in second.stderr
            with launch(env, port()):
                assert context.request.get(media, headers={"Range":"bytes=0-5"}).status == 206
            page.locator(".w").nth(5).click()
            page.wait_for_function("document.querySelector('#player').currentTime > 1")
            page.locator("#player").evaluate("player => player.pause()")
            page.locator("input.spk-name").first.fill("Test Pilot")
            page.locator(".edit-turn").first.click()
            page.locator("#wordFields input").first.fill("Corrected")
            page.locator('#editForm [type="submit"]').click()
            expect(page.locator(".w").first).to_have_text("Corrected")
            with page.expect_download() as dl:
                page.locator('[data-export="json"]').click()
            text = dl.value.path().read_text()
            assert "Test Pilot" in text and "Corrected" in text
            with page.expect_response(lambda r: r.request.method=="DELETE") as gone:
                page.locator("#newClipBtn").click()
            assert gone.value.ok and context.request.get(media).status == 404
            assert not errors, errors
            browser.close()
            print("PASS: auth, failed upload, demo, duplicate bind, second instance, seek, rename, edit, download and delete")


if __name__ == "__main__":
    main()

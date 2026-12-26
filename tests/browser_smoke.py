"""Optional end-to-end browser smoke test.
Install playwright then its Chromium browser, or set CHROMIUM_PATH.
Run: python -m tests.browser_smoke
"""
import os,sys,tempfile,subprocess,time
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright

def main():
    with tempfile.TemporaryDirectory() as td:
        env={**os.environ,"SIGNALLEDGER_DB":str(Path(td)/"browser.sqlite")}
        server=subprocess.Popen([sys.executable,"-m","uvicorn","backend.app.main:app","--host","127.0.0.1","--port","18765"],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    if httpx.get("http://127.0.0.1:18765/api/health",trust_env=False).status_code==200: break
                except httpx.HTTPError: time.sleep(.1)
            else: raise RuntimeError("Local server did not start")
            with sync_playwright() as p:
                kw={"args":["--no-sandbox","--disable-dev-shm-usage","--single-process"]}
                if os.getenv("CHROMIUM_PATH"): kw["executable_path"]=os.environ["CHROMIUM_PATH"]
                b=p.chromium.launch(**kw)
                page=b.new_page(viewport={"width":1440,"height":960},device_scale_factor=1)
                problems=[]
                page.on("pageerror",lambda e:problems.append(str(e)))
                page.goto("http://127.0.0.1:18765")
                page.get_by_text("Payment review queue",exact=True).wait_for()
                if os.getenv("CAPTURE_SCREENSHOTS"):
                    dest=Path(os.environ["CAPTURE_SCREENSHOTS"]);dest.mkdir(exist_ok=True,parents=True)
                    page.screenshot(path=dest/"dashboard.png",full_page=True)
                page.get_by_role("button",name="View entity relationships").click()
                page.get_by_text("Related transactions",exact=True).wait_for()
                page.get_by_role("button",name="Assistant",exact=True).click()
                page.get_by_role("button",name="What evidence is needed for a dispute?").click()
                page.get_by_role("button",name="Generate review guidance").click()
                page.get_by_text("Retrieved references",exact=True).wait_for()
                if os.getenv("CAPTURE_SCREENSHOTS"):
                    page.evaluate("window.scrollTo(0,0)")
                    page.screenshot(path=dest/"assistant.png",full_page=True)
                page.get_by_role("button",name="Review",exact=True).click()
                page.locator("#review-status").select_option("Reviewed")
                page.locator("#review-note").fill("Verified order reference in dashboard.")
                page.get_by_role("button",name="Save review").click()
                page.get_by_text("Review saved to audit history.",exact=True).wait_for()
                page.get_by_role("button",name="Model evaluation").click()
                page.get_by_text("Confusion matrix",exact=True).wait_for()
                if os.getenv("CAPTURE_SCREENSHOTS"):
                    page.evaluate("window.scrollTo(0,0); document.querySelector('#toast').hidden=true")
                    page.screenshot(path=dest/"evaluation.png",full_page=True)
                page.get_by_role("button",name="Import transactions").click()
                page.locator("#file").set_input_files("data/import_example.csv")
                page.get_by_role("button",name="Validate and import").click()
                page.get_by_text("4 transactions imported.",exact=True).wait_for()
                page.get_by_text("IMP-01",exact=True).first.wait_for()
                page.get_by_role("button",name="Review playbook").click()
                page.get_by_text("Suspicious payment triage",exact=True).wait_for()
                page.get_by_role("button",name="Review queue",exact=False).first.click()
                page.get_by_text("Payment review queue",exact=True).wait_for()
                page.set_viewport_size({"width":390,"height":844})
                if os.getenv("CAPTURE_SCREENSHOTS"):
                    page.evaluate("window.scrollTo(0,0); document.querySelector('#toast').hidden=true")
                    page.screenshot(path=dest/"mobile.png",full_page=True)
                assert not problems,problems
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                b.close()
                print("PASS: queue, links, assistant, review, evaluation, CSV import, playbook, mobile viewport")
        finally:
            server.terminate();server.wait(timeout=10)
if __name__=="__main__": main()

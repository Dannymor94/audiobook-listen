import base64, hashlib,json, pathlib, sys, re, time
from playwright.sync_api import sync_playwright
ROOT=pathlib.Path(__file__).resolve().parents[1]
MEDIA=ROOT/"tests/v08-stress-review/48397834646"
m=json.loads((MEDIA/"manifest.json").read_text())
for item in m["samples"]:
    assert hashlib.sha256((MEDIA/item["audio"]).read_bytes()).hexdigest()==item["sha256"]
assert hashlib.sha256((MEDIA/"preview.wav").read_bytes()).hexdigest()==m["preview_sha256"]
page_bytes=(ROOT/"stress-v08.html").read_text()
embedded=re.findall(r'src="data:audio/wav;base64,([^"]+)"',page_bytes)
assert len(embedded)==10
for b,item in zip(embedded,m["samples"]):
    assert hashlib.sha256(base64.b64decode(b,validate=True)).hexdigest()==item["sha256"]
url=sys.argv[1]
with sync_playwright() as p:
    browser=p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
    page=browser.new_page(viewport={"width":390,"height":844})
    errors=[]
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto(url,wait_until="domcontentloaded")
    assert page.locator("audio").count()==11
    for i in range(11):
        audio=page.locator("audio").nth(i)
        assert audio.is_visible()
        page.locator(".play-now").nth(i).click()
        page.wait_for_function("(i)=>{const a=document.querySelectorAll('audio')[i];return !a.error && a.currentTime>0 && a.readyState>=2}",arg=i,timeout=10000)
        audio.evaluate("(a)=>a.pause()")
    page.locator('[data-sample="1"] [data-rating="wrong"]').click()
    page.locator('[data-sample="1"] textarea').fill("test")
    page.reload(wait_until="domcontentloaded")
    assert page.locator('[data-sample="1"] [data-rating="wrong"]').get_attribute("aria-pressed")=="true"
    assert page.locator('[data-sample="1"] textarea').input_value()=="test"
    assert not errors,errors
    browser.close()
    # Static native controls still play when JS is completely disabled.
    browser=p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
    page=browser.new_page(java_script_enabled=False)
    page.goto(url,wait_until="domcontentloaded")
    assert page.locator("audio").count()==11
    page.locator("audio").first.evaluate("(a)=>a.play()")
    # wait_for_function's injected script may not run with JS disabled.
    # Poll through the automation protocol instead.
    for _ in range(50):
        if page.locator("audio").first.evaluate("(a)=>a.currentTime>0 && !a.error"):
            break
        time.sleep(0.1)
    else:
        raise AssertionError("Native player did not advance with JS disabled")
    browser.close()
print("V08_AUDIO_BROWSER_PASS 11 players, hashes and persistent ratings")

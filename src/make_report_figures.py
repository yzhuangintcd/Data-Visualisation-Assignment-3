"""Report figures from the built page: the default screenshot, and a detail with the week of 8 Dec 2025 selected.
Run after build_vis.py:  python src/make_report_figures.py   (writes report/viz_screenshot.png and report/viz_window.png)"""
import os
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"; OUT.mkdir(exist_ok=True)
S = 3                                                   # device scale factor (print resolution)

with sync_playwright() as pw:
    br = pw.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None, headless=True)
    pg = br.new_page(viewport={"width": 1300, "height": 1000}, device_scale_factor=S)
    pg.goto((ROOT / "web" / "index.html").as_uri()); pg.wait_for_selector("svg .mark-symbol"); pg.wait_for_timeout(800)
    pg.locator("#page").screenshot(path=str(OUT / "viz_screenshot.png"))
    pg.click("#controls .chip >> nth=2"); pg.wait_for_timeout(500)
    box = lambda q: pg.evaluate("q => { const r = document.querySelector(q).getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; }", q)
    page, dek, ctl, low, high = box("#page"), box("#dek"), box("#controls"), box(".strip_low_group path.background"), box(".strip_high_group path.background")
    chip = pg.locator("#controls .chip").last.bounding_box()
    grab = lambda x0, y0, x1, y1: Image.open(BytesIO(pg.screenshot(clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}))).convert("RGB")
    right = chip["x"] + chip["width"] + 10
    parts = [grab(page[0] + 14, dek[1] - 2, right, dek[3]), grab(page[0] + 14, ctl[1] - 2, right, ctl[3] + 4),
             grab(page[0] + 14, low[1] - 262, right, low[3] + 22)]
    # keep only the three panels in the lower part (the seller chart is unchanged by the selection)
    cut = int((high[2] + 8 - page[0] - 14) * S)
    parts[2].paste(parts[2].getpixel((3, 3)), (cut, 0, parts[2].width, parts[2].height))
    br.close()

canvas = Image.new("RGB", (parts[0].width, sum(p.height for p in parts)), parts[0].getpixel((3, 3)))
y = 0
for p in parts:
    canvas.paste(p, (0, y)); y += p.height
canvas.save(OUT / "viz_window.png")
print("wrote", OUT, canvas.size)

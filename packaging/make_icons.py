"""Render the Veltr app icon (packaging/icons/veltr.svg) to the files the installers use.

    python packaging/make_icons.py

Writes icon.png (1024 px, macOS grid with margin), icon.icns (macOS) and icon.ico (Windows,
full-bleed so the mark stays legible at 16 px). Needs Playwright with Chromium and Pillow; the
outputs are committed, so a normal build never runs this.
"""
from __future__ import annotations

import io
import os
import re

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")


def render(svg: str, size: int, page) -> Image.Image:
    page.set_viewport_size({"width": size, "height": size})
    page.set_content(f'<html><body style="margin:0;background:transparent">{svg}</body></html>')
    png = page.screenshot(omit_background=True, clip={"x": 0, "y": 0, "width": size, "height": size})
    return Image.open(io.BytesIO(png)).convert("RGBA")


def main() -> None:
    svg = open(os.path.join(HERE, "veltr.svg"), encoding="utf-8").read()
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    # Windows: no margin, the rounded square fills the tile
    bleed = svg.replace('viewBox="0 0 1024 1024"', 'viewBox="100 100 824 824"')
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        mac = render(svg.replace('width="1024" height="1024"', 'width="1024" height="1024"'), 1024, page)
        win = render(bleed.replace('width="1024" height="1024"', 'width="256" height="256"'), 256, page)
        b.close()
    mac.save(os.path.join(HERE, "icon.png"))
    mac.save(os.path.join(HERE, "icon.icns"))
    win.save(os.path.join(HERE, "icon.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    for f in ("icon.png", "icon.icns", "icon.ico"):
        print(f, os.path.getsize(os.path.join(HERE, f)))


if __name__ == "__main__":
    main()

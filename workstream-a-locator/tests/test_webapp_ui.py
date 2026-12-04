"""End-to-end browser test of the web app (needs a running server and Chromium).

    .venv/bin/python webapp/app.py &
    .venv/bin/python tests/test_webapp_ui.py [--shots DIR]

Drives the real UI with Playwright: loads examples, clicks landmark pairs, detects,
draws a map line, checks the results table, and fails on any JavaScript error.
"""
import os
import re
import sys

from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "http://127.0.0.1:7860/")
SHOTS = sys.argv[sys.argv.index("--shots") + 1] if "--shots" in sys.argv else None
CHROMIUM = os.environ.get("CHROMIUM", "/usr/bin/chromium")


def shot(page, name):
    if SHOTS:
        os.makedirs(SHOTS, exist_ok=True)
        page.screenshot(path=os.path.join(SHOTS, name + ".png"))


def click_img(page, view, xy, **kw):
    """click at an image/map pixel coordinate of a canvas view (vCam / vMap)"""
    x, y = page.evaluate(f"(() => {{ const r = {view}.c.getBoundingClientRect(); const p = {view}.scr({list(xy)});"
                         f" return [r.left + p[0], r.top + p[1]]; }})()")
    page.mouse.click(x, y, **kw)
    return x, y


def main():
    errors, dialogs = [], []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROMIUM, args=["--no-sandbox"])
        page = b.new_page(viewport={"width": 1600, "height": 950})
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        answers = []
        page.on("dialog", lambda d: (dialogs.append(d.message), d.accept(answers.pop(0) if answers else "")))
        page.goto(URL)
        page.wait_for_selector("#exampleSel option[value=tabletop]", state="attached")

        # --- 1. tabletop: pre-filled pairs -> live fit --------------------------------------------
        page.select_option("#exampleSel", "tabletop")
        page.click("#loadExample")
        page.wait_for_function("document.querySelector('#calibOut').textContent.includes('camera height')")
        txt = page.inner_text("#calibOut")
        h_cm = float(re.search(r"camera height\s+([\d.]+) cm", txt).group(1))
        assert 15 < h_cm < 40, txt
        print(f"[ok] tabletop calibrated from pre-filled pairs: camera height {h_cm} cm")

        # re-click the 4 pairs by hand through the UI (pair tool), check the fit is identical
        pairs = page.evaluate("S.pairs")
        answers.append("")                      # confirm() for 'clear pairs'
        page.click("#clearPairs")
        assert page.evaluate("S.pairs.length") == 0
        page.click("button[data-tool=pair]")
        for pr in pairs:
            click_img(page, "vCam", pr["cam"])
            click_img(page, "vMap", pr["map"])
        page.wait_for_timeout(1200)
        txt2 = page.inner_text("#calibOut")
        h2 = float(re.search(r"camera height\s+([\d.]+) cm", txt2).group(1))
        assert abs(h2 - h_cm) < 1.0, (h_cm, h2)
        print(f"[ok] 4 pairs clicked through the UI -> camera height {h2} cm (pre-filled: {h_cm} cm)")
        shot(page, "1_tabletop_calibrated")

        page.click("#detectBtn")
        page.wait_for_function("S.dets.length > 0", timeout=120000)
        rows = page.inner_text("#detTable tbody")
        print("[ok] tabletop detection:", rows.splitlines()[0])
        shot(page, "2_tabletop_detected")

        # hover probe: camera -> map
        page.click("button[data-tool=pan]")
        r = page.evaluate("(() => { const r = vCam.c.getBoundingClientRect(); const p = vCam.scr([1000, 1100]);"
                          " return [r.left + p[0], r.top + p[1]]; })()")
        page.mouse.move(*r)
        st = page.inner_text("#status")
        assert "→ map" in st and "from camera" in st, st
        print("[ok] hover probe:", st)

        # --- 2. moose: saved calibration, detect with keypoints, road line, headed-for ------------
        page.select_option("#exampleSel", "moose")
        page.click("#loadExample")
        page.wait_for_function("S.calib && S.calib.has_pose")
        page.click("#detectBtn")
        page.wait_for_function("S.dets.length > 0", timeout=180000)
        d = page.evaluate("S.dets[0]")
        assert d["foot_source"] == "keypoints" and d["facing_deg"] is not None, d
        print(f"[ok] moose: {d['cls']} {d['distance_m']:.1f} m, facing {d['facing_deg']:.0f} deg from paw keypoints")
        # species cross-check: YOLO-World says "deer", CLIP corrects it to moose
        if page.evaluate("$('useSpecies').checked"):
            sc = d["species_check"]
            assert d["cls"] == "moose" and sc["status"] in ("corrected", "confirmed"), d
            print(f"[ok] species check: detector {sc['detector']} -> {d['cls']} (CLIP {sc['p']:.2f}, {sc['status']})")

        # replace the example's road edge with one drawn through the UI (Map line tool)
        page.evaluate("S.landmarks = S.landmarks.filter(l => l.type !== 'line'); renderLandmarks()")
        page.click("button[data-tool=lmline]")
        road_edge = [(150, 601), (200, 569), (250, 527), (300, 469), (350, 390), (400, 337), (450, 318)]
        for q in road_edge[:-1]:
            click_img(page, "vMap", q)
        answers.append("road edge")
        x, y = click_img(page, "vMap", road_edge[-1])
        page.mouse.dblclick(x, y)
        page.wait_for_function("S.landmarks.some(l => l.type === 'line')")
        assert page.evaluate("S.landmarks.find(l => l.type === 'line').pts.length") == len(road_edge)
        page.click("#detTable tbody tr")         # toggles selection; make sure one row is selected
        if page.evaluate("S.sel") is None:
            page.click("#detTable tbody tr")
        row = page.inner_text("#detTable tbody tr")
        assert "road edge" in row and "reaches it in" in row, row
        print("[ok] results row:", re.sub(r"\s+", " ", row))
        shot(page, "3_moose_road")

        # height tool on the moose (foot -> top of antlers)
        page.click("button[data-tool=height]")
        click_img(page, "vCam", (300, 606))
        click_img(page, "vCam", (300, 360))
        page.wait_for_function("S.heightRes !== null")
        print(f"[ok] height tool: {page.evaluate('S.heightRes.height_m'):.2f} m")

        # --- 3. elephant ------------------------------------------------------------------------
        page.select_option("#exampleSel", "elephant")
        page.click("#loadExample")
        page.wait_for_function("S.calib && S.calib.has_pose")
        page.click("#detectBtn")
        page.wait_for_function("S.dets.length > 0", timeout=120000)
        page.wait_for_timeout(300)
        row = page.inner_text("#detTable tbody tr")
        print("[ok] elephant row:", re.sub(r"\s+", " ", row))
        assert "waterhole shore" in row and "reaches it in" in row, row
        shot(page, "4_elephant")

        # --- 4. video: synthetic two-elephant clip with known truth ------------------------------
        if page.locator("#exampleSel option[value=elephant_video]").count():
            page.select_option("#exampleSel", "elephant_video")
            page.click("#loadExample")
            page.wait_for_function("S.video && S.calib && S.calib.has_pose")
            assert page.is_visible("#videoSec")
            print("[ok] video loaded:", page.inner_text("#vidInfo"))
            page.fill("#vidSlider", "30")
            page.dispatch_event("#vidSlider", "input")
            page.wait_for_function("S.frame === 30")
            page.click("#vidPlay")
            page.wait_for_timeout(1200)
            page.click("#vidPlay")
            f_after = page.evaluate("S.frame")
            assert f_after > 30, f_after
            print(f"[ok] scrub to 30, play -> frame {f_after}")
            page.click("#detectBtn")               # single-frame detect on the frame shown
            page.wait_for_function("S.dets.length > 0", timeout=120000)
            print(f"[ok] detect on frame {f_after}: {page.evaluate('S.dets.length')} animals")
            page.uncheck("#useKp")
            page.fill("#vidStride", "2")
            page.click("#vidProcess")
            page.wait_for_function("S.vres !== null", timeout=600000)
            tracks = page.evaluate("S.vres.tracks")
            print("[ok] tracks:", [(t["track_id"], round(t["speed_mps"] or 0, 2), round(t["heading_deg"] or -1)) for t in tracks])
            assert len(tracks) == 2, tracks
            hd = sorted(round(t["heading_deg"]) for t in tracks)
            assert abs(hd[0] - 71) < 10 and abs(hd[1] - 265) < 10, hd       # truth: 71 and 265 deg
            rows = page.inner_text("#trackTable tbody")
            assert "waterhole shore" in rows, rows
            print("[ok] track table:\n   " + "\n   ".join(re.sub(r"[ \t]+", " ", r) for r in rows.splitlines()))
            page.click("#trackTable tbody tr")
            page.wait_for_function("S.selTrack !== null")
            shot(page, "5_video_tracks")
            page.click("#vidPlay")
            page.wait_for_timeout(1000)
            page.click("#vidPlay")
            assert page.evaluate("S.dets.every(d => d.track_id || d.occluded)"), page.evaluate("S.dets")
            print("[ok] playback shows tracked detections at frame", page.evaluate("S.frame"))

            # upload path: same clip through the file inputs
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            page.click("summary:has-text('Upload your own')")
            page.set_input_files("#fCamera", os.path.join(root, "output", "video_test", "elephants.mp4"))
            page.set_input_files("#fMap", os.path.join(root, "examples", "Elephant-Satellite.jpeg"))
            page.set_input_files("#fCalib", os.path.join(root, "examples", "elephant_calib.json"))
            page.evaluate("S.calib = null")     # so the wait below sees the uploaded calibration, not the old one
            page.click("#uploadBtn")
            page.wait_for_function("document.querySelector('#toast').textContent === 'Uploaded'", timeout=60000)
            assert page.evaluate("S.video && S.calib && S.calib.has_pose")
            print("[ok] uploaded video + map + calib.json:", page.inner_text("#vidInfo"))

        # error path: detect without calibration is refused politely
        page.evaluate("S.calib = null")
        page.click("#detectBtn")
        page.wait_for_function("document.querySelector('#toast').textContent.includes('Calibrate first')")
        print("[ok] guard:", page.inner_text("#toast"))
        b.close()
    if errors:
        print("\nJS ERRORS:\n" + "\n".join(errors))
        sys.exit(1)
    print("\nall UI checks passed, no JavaScript errors")


if __name__ == "__main__":
    main()

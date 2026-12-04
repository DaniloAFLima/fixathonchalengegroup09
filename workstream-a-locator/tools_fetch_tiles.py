"""Fetch and stitch Esri World Imagery tiles (Web Mercator).
usage: python tools_fetch_tiles.py LAT LON ZOOM HALF_TILES OUT.png"""
import math, sys, urllib.request, io
import numpy as np, cv2

URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

def deg2tile(lat, lon, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y

def main():
    lat, lon, z, half, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    fx, fy = deg2tile(lat, lon, z)
    x0, y0 = int(fx) - half, int(fy) - half
    rows = []
    for ty in range(y0, y0 + 2 * half + 1):
        row = []
        for tx in range(x0, x0 + 2 * half + 1):
            req = urllib.request.Request(URL.format(z=z, y=ty, x=tx), headers={"User-Agent": "map-research-client"})
            data = urllib.request.urlopen(req, timeout=30).read()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            row.append(img if img is not None else np.zeros((256, 256, 3), np.uint8))
        rows.append(np.hstack(row))
    mosaic = np.vstack(rows)
    cv2.imwrite(out, mosaic)
    m_per_px = 156543.03392 * math.cos(math.radians(lat)) / 2 ** z
    print(f"{out}: {mosaic.shape[1]}x{mosaic.shape[0]} px, {m_per_px:.4f} m/px, top-left tile ({x0},{y0}) z{z}")

main()

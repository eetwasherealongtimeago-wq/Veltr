"""Survey steps of tools/build_nordschleife.py: the road's edges, kerbs, banking and height along the Nordschleife,
measured from the official open survey data of Rhineland-Palatinate (Landesamt für Vermessung und Geobasisinformation,
LVermGeo RLP), read over HTTPS from geobasis-rlp.de:

* DOP20: digital orthophotos, 0.2 m pixels, RGB, flown in 2023 (2 km tiles, JPEG 2000).
* DGM1: digital terrain model from airborne lidar, 1 m grid, bare earth (1 km tiles, GeoTIFF, heights in DHHN2016).

Both are under the Data licence Germany - attribution - 2.0 (dl-de/by-2-0): "©GeoBasis-DE / LVermGeoRP <year>".
Every tile is checked against the SHA-256 in the state's published download list (Metalink) before it is used.

The measurements, all along a closed centreline sampled every metre:

* Road edges. A cross-section of the photo every metre, 40 m wide at 0.2 m, and the two edges found together by
  dynamic programming over the lap: each edge sits on a painted edge line (a narrow bright stripe, neutral in sun,
  blue-grey in shade), the road between them is not vegetation, soil or foliage and holds no red kerb paint, and the
  centre and width change only gradually. An edge counts as measured where its line is seen over at least 5 m;
  elsewhere (deep tree shade, overpasses) it is interpolated between the measured stretches and listed as estimated.
* Kerbs. A 6 m band across each edge every 0.2 m along the track. Kerbs here are painted in red and white blocks
  repeating every 4 m: a kerb is where that repeat shows in the brightness, with the colour swinging the opposite way
  (red blocks darker and redder), over at least 9 m and starting at the edge. In sunlight a kerb must also show red.
  The width is where the red blocks are; under trees, where the red cannot be told, it is the typical measured width.
* Height and banking. The lidar terrain model across the road: the median within 2 m of the centreline for the
  height, and a straight-line fit across the road for the crossfall. Bridges are not in a bare-earth model (it shows
  the ground under them), so the profile is interpolated over the spans that OpenStreetMap maps as bridges.
"""
from __future__ import annotations

import hashlib
import os
import re
import urllib.request

import numpy as np

DT = 0.2  # across-track sampling of the photos (m): their pixel size
T = np.arange(-20.0, 20.0 + DT / 2, DT)  # cross-section offsets, positive to the left
K = np.arange(-15, 16) * DT  # band offsets across an edge, positive outwards
LISTS = {"dgm1": "https://geobasis-rlp.de/data/dgm1/current/meta4/dgm1_tif_07.meta4",
         "dop20rgb": "https://geobasis-rlp.de/data/dop20rgb/current/meta4/dop20rgb_jp2_07.meta4"}
TILE_KM = {"dgm1": 1, "dop20rgb": 2}


# ------------------------------------------------------------------ downloads
def _get(url: str, path: str, sha256: str | None = None) -> str:
    if os.path.exists(path) and (sha256 is None or _sha256(path) == sha256):
        return path
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, path + ".part")
            break
        except OSError:
            if attempt == 4:
                raise
            import time
            time.sleep(2 ** attempt)
    if sha256 is not None and _sha256(path + ".part") != sha256:
        os.remove(path + ".part")
        raise RuntimeError(f"{os.path.basename(path)}: the download does not match the SHA-256 in the state's list")
    os.replace(path + ".part", path)
    return path


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tile_list(work: str, prod: str) -> dict:
    """The state's download list of a product: file name -> (URL, SHA-256)."""
    p = _get(LISTS[prod], os.path.join(work, os.path.basename(LISTS[prod])))
    with open(p, encoding="utf-8") as f:
        text = f.read()
    out = {}
    for m in re.finditer(r'<file name="([^"]+)">(.*?)</file>', text, re.S):
        h = re.search(r'<hash type="sha-256">([0-9a-f]{64})</hash>', m.group(2))
        u = re.search(r"<url>([^<]+)</url>", m.group(2))
        if h and u:
            out[m.group(1)] = (u.group(1).strip(), h.group(1))
    return out


def fetch_tiles(work: str, x: np.ndarray, y: np.ndarray, margin: float = 80.0) -> dict:
    """Download (and check) the DGM1 and DOP20 tiles within ``margin`` metres of the line (x, y in EPSG:25832)."""
    rl = os.path.join(work, "rlp")
    os.makedirs(rl, exist_ok=True)
    off = np.array([[dx, dy] for dx in (-margin, 0, margin) for dy in (-margin, 0, margin)])
    out = {}
    for prod, km in TILE_KM.items():
        lst = tile_list(rl, prod)
        by_tile = {}
        for name in lst:
            m = re.match(rf"{prod}_32_(\d{{3}})_(\d{{4}})_\d_rp_\d{{4}}\.(tif|jp2)$", name)
            if m:
                by_tile[(int(m.group(1)), int(m.group(2)))] = name
        size = 1000 * km
        need = sorted({(int((e + dx) // size) * km, int((n + dy) // size) * km)
                       for e, n in zip(x[::5], y[::5]) for dx, dy in off})
        missing = [t for t in need if t not in by_tile]
        if missing:
            raise RuntimeError(f"{prod}: no tile in the state's list for {missing}")
        paths = []
        for t in need:
            name = by_tile[t]
            paths.append(_get(lst[name][0], os.path.join(rl, name), lst[name][1]))
            if name.endswith(".jp2"):
                wn = name[:-4] + ".j2w"
                if wn in lst:
                    _get(lst[wn][0], os.path.join(rl, wn), lst[wn][1])
        out[prod] = paths
        years = sorted({re.search(r"_(\d{4})\.\w+$", p).group(1) for p in paths})
        out[prod + "_years"] = years
    return out


# ------------------------------------------------------------------ sampling
def left_normals(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals pointing to the left of the direction of travel, on a closed line."""
    tx = np.gradient(np.r_[x[-5:], x, x[:5]])[5:-5]
    ty = np.gradient(np.r_[y[-5:], y, y[:5]])[5:-5]
    h = np.hypot(tx, ty)
    return -ty / h, tx / h


def sample_rasters(paths: list, px: np.ndarray, py: np.ndarray, bands: int, chunk: int = 400, nodata=None) -> np.ndarray:
    """Bilinear samples of a tiled raster at points (rows of ``px``/``py`` go along the track, done ``chunk`` rows at a
    time so only that stretch of the mosaic is in memory). Returns (rows, cols, bands) float32; NaN where no data."""
    import rasterio
    from rasterio.merge import merge
    from scipy.ndimage import map_coordinates
    srcs = [rasterio.open(p) for p in paths]
    out = np.full(px.shape + (bands,), np.nan, np.float32)
    try:
        for a in range(0, len(px), chunk):
            qx, qy = px[a:a + chunk], py[a:a + chunk]
            b = (float(qx.min()) - 4, float(qy.min()) - 4, float(qx.max()) + 4, float(qy.max()) + 4)
            arr, aff = merge(srcs, bounds=b, nodata=nodata)
            arr = arr.astype(np.float32)
            valid = np.ones(arr.shape[1:], np.float32)
            if nodata is not None:
                valid = (arr[0] != nodata).astype(np.float32)
                arr[:, valid == 0] = 0.0
            col, row = ~aff * (qx, qy)
            coords = [np.asarray(row) - 0.5, np.asarray(col) - 0.5]
            ok = map_coordinates(valid, coords, order=1, cval=0.0) > 0.999
            for c in range(bands):
                v = map_coordinates(arr[c], coords, order=1, cval=np.nan)
                out[a:a + chunk, :, c] = np.where(ok, v, np.nan)
    finally:
        for s in srcs:
            s.close()
    return out


def cross_sections(dop: list, x, y, nx, ny) -> np.ndarray:
    """The photo across the road every metre: (n, len(T), 3) uint8, offsets T (positive left)."""
    px = x[:, None] + T[None, :] * nx[:, None]
    py = y[:, None] + T[None, :] * ny[:, None]
    P = sample_rasters(dop, px, py, 3)
    return np.clip(np.nan_to_num(P, nan=0.0), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ edges
def _features(P):
    from scipy.ndimage import uniform_filter, uniform_filter1d
    P = P.astype(np.float32)
    R, G, B = P[..., 0], P[..., 1], P[..., 2]
    s = R + G + B + 1.0
    I = s / 3
    L = np.log(I + 3.0)
    side = lambda sgn: np.stack([np.roll(L, sgn * k, axis=1) for k in (2, 3, 4, 5)]).mean(0)
    peak = np.maximum(L - np.maximum(side(1), side(-1)), 0)  # brighter than both sides 0.4-1.0 m away
    # paint: neutral in sun, blue-grey in shade (lit by the sky)
    neutral = (np.abs(R - G) / s < 0.05) & ((B - G) / s > -0.045) & ((B - G) / s < 0.12)
    line = uniform_filter1d(peak * neutral, 3, axis=0)
    green = (G - B) / s * 100 + (G - R) / s * 50
    soil = (R - B) / s * 100
    lit_off = ((green > 3.0) | (soil > 6.0)) & (I > 35)
    # foliage is speckled also in shade; asphalt is smooth
    m1 = uniform_filter(L, (3, 7))
    m2 = uniform_filter(L * L, (3, 7))
    rough = np.sqrt(np.maximum(m2 - m1 * m1, 0)) > 0.13
    pink = (((R - np.maximum(G, B)) / s > 0.03) & (I > 45)) | (((R - G) / s > 0.045) & (R > G + 6) & (I > 35) & (I < 100))
    return line.astype(np.float32), (lit_off | rough).astype(np.float32), pink.astype(np.float32)


def _dp_edges(line, offc, pinkc, cgrid, wgrid, dt, t0, A, Bp, Bk, lam_c, lam_w, w_pref, k_w):
    import numba

    @numba.njit(cache=False)
    def run(line, offc, pinkc, cgrid, wgrid):
        n, m = line.shape
        nc, nw = len(cgrid), len(wgrid)
        cost = np.zeros((nc, nw))
        new = np.zeros((nc, nw))
        back = np.zeros((n, nc, nw, 2), np.int8)
        for i in range(n):
            for a in range(nc):
                for b in range(nw):
                    c, w = cgrid[a], wgrid[b]
                    jl = int(round((c + 0.5 * w - t0) / dt))
                    jr = int(round((c - 0.5 * w - t0) / dt))
                    if 0 <= jl < m and 0 <= jr < m:
                        e = -A * (line[i, jl] + line[i, jr])
                        lo, hi = jr + 5, jl - 5
                        if hi > lo:
                            e += Bp * (offc[i, hi] - offc[i, lo]) / (hi - lo)
                        e += Bk * dt * (pinkc[i, jl] - pinkc[i, jr])
                    else:
                        e = 1e3
                    e += k_w * (w - w_pref) ** 2
                    if i == 0:
                        new[a, b] = e
                        continue
                    best = 1e18
                    ba = 0
                    bb = 0
                    for da in range(-2, 3):
                        aa = a + da
                        if aa < 0 or aa >= nc:
                            continue
                        for db in range(-1, 2):
                            b2 = b + db
                            if b2 < 0 or b2 >= nw:
                                continue
                            v = cost[aa, b2] + lam_c * abs(da) + lam_w * abs(db)
                            if v < best:
                                best = v
                                ba = da
                                bb = db
                    new[a, b] = best + e
                    back[i, a, b, 0] = ba
                    back[i, a, b, 1] = bb
            for a in range(nc):
                for b in range(nw):
                    cost[a, b] = new[a, b]
        ca = np.zeros(n, np.int64)
        cb = np.zeros(n, np.int64)
        best = 1e18
        for a in range(nc):
            for b in range(nw):
                if cost[a, b] < best:
                    best = cost[a, b]
                    ca[n - 1] = a
                    cb[n - 1] = b
        for i in range(n - 1, 0, -1):
            da = back[i, ca[i], cb[i], 0]
            db = back[i, ca[i], cb[i], 1]
            ca[i - 1] = ca[i] + da
            cb[i - 1] = cb[i] + db
        return ca, cb

    return run(line, offc, pinkc, cgrid, wgrid)


def _wrap_mean(a, k):
    p = np.r_[a[-k:], a, a[:k]]
    return np.convolve(p, np.ones(k) / k, "same")[k:-k]


def _fill(a, ok):
    """Linear interpolation over the gaps of a closed loop."""
    n = len(a)
    g = np.flatnonzero(ok)
    if len(g) == 0:
        return a
    return np.interp(np.arange(n), np.r_[g - n, g, g + n], np.r_[a[ok], a[ok], a[ok]])


def find_edges(P: np.ndarray, min_half: float = 2.5) -> dict:
    """Left and right road edges (m from the line, left positive, right negative) at every cross-section, and where
    each was seen in the photo (True) or interpolated (False). An edge closer to the line than ``min_half`` on its own
    side is not taken as seen: under an overpass or at a junction the tracker can take the far edge's line for the
    near one, putting the whole road off to one side."""
    from scipy.ndimage import binary_opening, gaussian_filter1d, median_filter
    line, off, pink = _features(P)
    offc = np.concatenate([np.zeros((len(off), 1), np.float32), np.cumsum(off, axis=1)], axis=1)[:, 1:]
    pinkc = np.cumsum(pink, axis=1).astype(np.float32)
    cgrid, wgrid = np.arange(-8.0, 8.0 + DT / 2, DT), np.arange(6.0, 15.0 + DT / 2, DT)
    ca, cb = _dp_edges(line, offc, pinkc, cgrid, wgrid, DT, float(T[0]), 4.0, 3.0, 3.0, 0.08, 0.15, 9.5, 0.002)
    c, w = cgrid[ca], wgrid[cb]
    eL, eR = c + w / 2, c - w / 2
    rows = np.arange(len(c))
    ev_l = line[rows, np.round((eL - T[0]) / DT).astype(int)]
    ev_r = line[rows, np.round((eR - T[0]) / DT).astype(int)]
    med, ok = {}, {}
    for k, e, ev in (("L", eL, ev_l), ("R", eR, ev_r)):
        seen = _wrap_mean((ev > 0.04).astype(float), 9) > 0.4
        med[k] = median_filter(e, size=9, mode="wrap")
        own_side = (e if k == "L" else -e) > min_half
        ok[k] = binary_opening(seen & own_side & (np.abs(e - med[k]) < 0.5), np.ones(5))  # seen over at least 5 m
        # a short seen stretch more than 1.5 m off the edge either side of it is another line (a gutter, a kerb's
        # outer side, a junction's edge): a road edge does not jump that far and back within 20 m
        for a0, a1 in segments(ok[k], closed=True):
            run = np.arange(a0, a1 + 1) % len(e)
            if len(run) < 20 and ok[k].sum() > len(run):
                rest = ok[k].copy()
                rest[run] = False
                if np.abs(med[k][run] - _fill(med[k], rest)[run]).max() > 1.5:
                    ok[k][run] = False
    # a hidden edge: where the other one is seen, that edge and the width measured either side (the width varies
    # less than the line's offset); where both are hidden, each edge's offset interpolated
    both = ok["L"] & ok["R"]
    wf = _fill(med["L"] - med["R"], both)
    fl, fr = _fill(med["L"], ok["L"]), _fill(med["R"], ok["R"])
    left = np.where(ok["L"], med["L"], np.where(ok["R"], med["R"] + wf, fl))
    right = np.where(ok["R"], med["R"], np.where(ok["L"], med["L"] - wf, fr))
    # smoothed over about 10 m (Gaussian, 4 m): painted edge lines curve gently, and the tracker can hop between
    # neighbouring lines (a kerb's inner and outer side) for a few metres; no kinks where a measured stretch meets a
    # placed one
    return {"eL": gaussian_filter1d(left, 4.0, mode="wrap"), "eR": gaussian_filter1d(right, 4.0, mode="wrap"),
            "okL": ok["L"], "okR": ok["R"]}


# ------------------------------------------------------------------ kerbs
def edge_bands(dop: list, x, y, nx, ny, eL, eR, step: float = DT) -> dict:
    """The photo in a band across each edge (offsets K, positive outwards) every ``step`` metres along the track."""
    n = len(x)
    ss = np.arange(0.0, n, step)
    i0 = np.floor(ss).astype(int) % n
    i1 = (i0 + 1) % n
    f = ss - np.floor(ss)
    lerp = lambda a: a[i0] * (1 - f) + a[i1] * f
    X, Y, NX, NY = lerp(x), lerp(y), lerp(nx), lerp(ny)
    out = {}
    for side, e, sgn in (("L", eL, 1.0), ("R", eR, -1.0)):
        t = lerp(e)[:, None] + sgn * K[None, :]
        b = sample_rasters(dop, X[:, None] + t * NX[:, None], Y[:, None] + t * NY[:, None], 3, chunk=2000)
        out[side] = np.clip(np.nan_to_num(b, nan=0.0), 0, 255).astype(np.uint8)
    return out


def _gabor(x, period, sigma=3.0, ds=DT):
    from scipy.signal import fftconvolve
    t = np.arange(-3 * sigma, 3 * sigma + ds / 2, ds)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    w /= w.sum()
    k = (w * np.exp(-2j * np.pi * t / period))[:, None]
    xm = x - fftconvolve(x, w[:, None], mode="same")
    return 2 * fftconvolve(xm, k, mode="same"), fftconvolve(xm * xm, w[:, None], mode="same")


def find_kerbs(band: np.ndarray, per: int = 5) -> dict:
    """Kerbs along one edge from its band (rows every 1/``per`` m). Returns per-metre arrays: ``width`` (m beyond the
    edge, 0 where there is no kerb) and ``measured`` (the width was measured, not the typical one)."""
    from scipy.ndimage import binary_closing, binary_opening, label
    X = band.astype(np.float32)
    R, G, B = X[..., 0], X[..., 1], X[..., 2]
    s = R + G + B + 1
    I = s / 3
    L, C = np.log(I + 3.0), (R - G) / s
    rep = np.zeros(L.shape, bool)
    for period in (3.4, 3.8, 4.2, 4.6):
        rL, vL = _gabor(L, period)
        rC, _ = _gabor(C, period)
        coh = np.abs(rL) ** 2 / np.maximum(2 * vL, 1e-6)
        anti = np.cos(np.angle(rL) - np.angle(rC)) < -0.5  # red blocks darker than white ones
        rep |= (np.abs(rL) > 0.10) & (coh > 0.35) & (np.abs(rC) > 0.008) & anti
    rep &= (np.abs(K) <= 1.8)[None, :]
    on = rep.sum(1) >= 2
    on = binary_closing(on, np.ones(31))
    on = binary_opening(on, np.ones(21))
    pink = (((R - np.maximum(G, B)) / s > 0.03) & (I > 45)) | (((R - G) / s > 0.045) & (R > G + 6) & (I > 35) & (I < 100))
    outer = np.full(len(on), np.nan)
    lab, nk = label(on)
    for q in range(1, nk + 1):
        m = lab == q
        cols = [np.flatnonzero(r) for r in rep[m]]
        pos = float(np.nanmedian([K[c.min()] if len(c) else np.nan for c in cols]))
        fr = pink[m].mean(0)
        fr[np.abs(K) > 2.4] = 0
        lit = I[m][:, np.abs(K) <= 1.4].mean() > 65
        # at least 9 m long, starting at the edge; in sunlight a kerb shows red (a repeat without it is posts or a fence)
        if m.sum() / per < 9.0 or not (-0.6 <= pos <= 0.9) or (lit and fr.max() < 0.10):
            on[m] = False
            continue
        jp = int(np.argmax(fr))
        if fr[jp] >= 0.15:  # red blocks visible: the kerb reaches as far out as they do
            j1 = jp
            while j1 < len(K) - 1 and fr[j1 + 1] >= 0.35 * fr[jp]:
                j1 += 1
            outer[m] = K[j1] + DT
    n = len(on) // per
    on1 = on[:n * per].reshape(n, per).mean(1) >= 0.5
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out1 = np.nanmedian(outer[:n * per].reshape(n, per), 1)
    measured = on1 & np.isfinite(out1)
    typical = float(np.median(out1[measured])) if measured.any() else 1.2
    width = np.where(on1, np.clip(np.where(measured, out1, typical), 0.4, 2.4), 0.0)
    return {"width": width, "measured": measured, "typical": typical}


def segments(mask: np.ndarray, closed: bool = True) -> list:
    """[start, end] station pairs (inclusive) of the True runs of a per-metre mask."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(int), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    runs = [[int(a), int(b)] for a, b in zip(st, en)]
    if closed and len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == len(m) - 1:
        runs[0][0] = runs[-1][0] - len(m)
        runs.pop()
    return runs


# ------------------------------------------------------------------ height and banking
def lidar_profile(dgm: list, x, y, nx, ny, eL, eR, bridges: list) -> dict:
    """Height of the road (median within 2 m of the line) and its crossfall (straight-line fit between the edges,
    0.5 m in from each), from the 1 m terrain model; bridge spans (station pairs) interpolated."""
    tq = np.arange(-8.0, 8.0 + 0.25, 0.5)
    px = x[:, None] + tq[None, :] * nx[:, None]
    py = y[:, None] + tq[None, :] * ny[:, None]
    Z = sample_rasters(dgm, px, py, 1, chunk=1000, nodata=-9999.0)[..., 0]
    zc = np.nanmedian(np.where(np.abs(tq) <= 2.0, Z, np.nan), axis=1)
    slope = np.full(len(zc), np.nan)
    for i in range(len(zc)):
        m = (tq <= eL[i] - 0.5) & (tq >= eR[i] + 0.5) & np.isfinite(Z[i])
        if m.sum() >= 5:
            slope[i] = np.polyfit(tq[m], Z[i, m], 1)[0]
    return _bridged({"z": zc, "slope": slope, "Z": Z, "tq": tq}, bridges)


def _bridged(raw: dict, bridges: list, reach: int = 25, depth: float = 0.3) -> dict:
    """The profile with the bridge decks put back. A bare-earth model shows the ground under a bridge, so within each
    span OpenStreetMap maps as a bridge, the samples more than ``depth`` below a quadratic through the ``reach``
    metres of road either side (plus 3 m) are replaced by a cubic spline through the road around them. The rest of a
    mapped span is the embankment or deck the lidar did see, and is kept."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import binary_dilation
    zc, slope = raw["z"].copy(), raw["slope"].copy()
    n = len(zc)
    good = np.isfinite(zc)
    deck = np.zeros(n, bool)
    for a, b in bridges:
        span = np.arange(a, b + 1)
        side = np.r_[np.arange(a - reach, a), np.arange(b + 1, b + 1 + reach)]
        ok = good[side % n]
        if ok.sum() < 10:
            deck[span % n] = True
            continue
        q = np.polyfit(side[ok], zc[side % n][ok], 2)
        low = np.zeros(n, bool)
        inside = good[span % n]
        low[span[inside] % n] = zc[span[inside] % n] < np.polyval(q, span[inside]) - depth
        low[span[~inside] % n] = True
        deck |= binary_dilation(low, np.ones(7))
    keep = good & ~deck
    from scipy.ndimage import label
    r0 = int(next(i for i in range(n) if not deck[i] and not deck[i - 1]))  # a start outside every deck
    lab, k = label(np.roll(deck, -r0))
    out_z = zc.copy()
    for q in range(1, k + 1):
        idx = np.flatnonzero(lab == q) + r0
        around = np.r_[np.arange(idx[0] - reach, idx[0]), np.arange(idx[-1] + 1, idx[-1] + 1 + reach)]
        use = around[keep[around % n]]
        out_z[idx % n] = CubicSpline(use, zc[use % n])(idx)
    out_z = _fill(out_z, np.isfinite(out_z))
    sl_ok = np.isfinite(slope) & ~deck
    return {"z": out_z, "slope": _fill(np.nan_to_num(slope), sl_ok), "bridge": deck, "missing": int((~good).sum())}

"""Build veltr/vehicle/tracks/nordschleife.json from open data: the OpenStreetMap centreline, and the road's edges,
kerbs, height and banking measured from the official survey data of Rhineland-Palatinate.

Run it from the repository root with a Python that has pyarrow, pyproj, rasterio (with JPEG 2000 support), scipy,
numba and numpy:

    python tools/build_nordschleife.py [work-folder]

Sources:

* Centreline and section names: OpenStreetMap, the Daylight distribution v1.58 (November 2024),
  s3://daylight-openstreetmap/parquet/osm_features/release=v1.58/type=way/. © OpenStreetMap contributors, ODbL 1.0.
  The OSM ways tagged highway=raceway + toll=yes form the Nordschleife; their order and direction come from the ways
  themselves (oneway=yes, shared end nodes). Ways tagged bridge=yes mark the bridges.
* Road edges, kerbs, height and banking: GeoBasis-DE / LVermGeo RLP, https://geobasis-rlp.de: the DOP20 orthophotos
  (0.2 m, 2023) and the DGM1 lidar terrain model (1 m, 2024-2025), Data licence Germany - attribution - 2.0. See
  tools/nordschleife_survey.py for how they are measured.
* Ground around the track for the 3D view where the DGM1 tiles do not reach: Copernicus DEM GLO-30 (tiles N50 E006
  and N50 E007), s3://copernicus-dem-30m/ ("Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus
  Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved"),
  less the share of the tree height it includes (Meta and World Resources Institute, High Resolution Canopy Height
  Maps, tile 120203201, s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/, CC BY 4.0).

Steps: find the ways (a scan of the location and tag columns of the 155 GB way table, about 10 minutes), fetch their
geometry, chain them into the loop starting at the end of the T13 way, project to ETRS89 / UTM 32N, fit a periodic
smoothing spline (sigma 0.3 m) and resample every metre; download the survey tiles along it (checked against the
state's SHA-256 list); find the road edges in the photos, move the centreline onto the middle of the road and fit
and resample it again; find the edges again from the new line, then the kerbs; take the height and crossfall from
the lidar model and smooth them (Gaussian, sigma 4 m and 5 m). The output is written every 2 m with the named
sections, the kerbs, the stretches that are estimated rather than measured, and the checks; a ground grid for the
3D view goes to nordschleife_terrain.json.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nordschleife_survey as SV  # noqa: E402
WORK = sys.argv[1] if len(sys.argv) > 1 else "nordschleife-build"
OUT = os.path.join(os.path.dirname(__file__), "..", "veltr", "vehicle", "tracks", "nordschleife.json")
DAYLIGHT = "daylight-openstreetmap/parquet/osm_features/release=v1.58/type=way/"
DEM = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N50_00_E00{e}_00_DEM/Copernicus_DSM_COG_10_N50_00_E00{e}_00_DEM.tif"
CHM = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/120203201.tif"
AREA = (6.85, 7.05, 50.28, 50.42)  # lon, lon, lat, lat: where a way's bounding box must start
OFFICIAL_LENGTH_M = 20832.0  # the circuit's published lap length
PUBLISHED_RANGE_M = 300.0  # published elevation difference ("about 300 m")
PUBLISHED_MAX_CLIMB, PUBLISHED_MAX_DESCENT = 17.0, 11.0  # published maximum gradients, %


def cached(name, make):
    path = os.path.join(WORK, name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    val = make()
    with open(path, "wb") as f:
        pickle.dump(val, f)
    return val


def s3():
    import pyarrow.fs as pfs
    return pfs.S3FileSystem(anonymous=True, region="us-west-2")


def scan_ways():
    """Every OSM way whose bounding box starts inside AREA, with its tags and position in the files."""
    import pyarrow.compute as pc
    import pyarrow.fs as pfs
    import pyarrow.parquet as pq
    fs = s3()
    files = sorted(i.path for i in fs.get_file_info(pfs.FileSelector(DAYLIGHT)) if i.type == pfs.FileType.File)
    with ThreadPoolExecutor(16) as ex:
        groups = list(ex.map(lambda f: (f, pq.ParquetFile(f, filesystem=fs).metadata.num_row_groups), files))
    jobs = [(f, g) for f, n in groups for g in range(n)]
    x0, x1, y0, y1 = AREA

    def scan(job):
        f, g = job
        for attempt in range(5):
            try:
                tb = pq.ParquetFile(f, filesystem=fs, pre_buffer=True).read_row_group(g, columns=["id", "min_lon", "min_lat", "tags"])
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        m = pc.and_(pc.and_(pc.greater_equal(tb["min_lon"], x0), pc.less_equal(tb["min_lon"], x1)),
                    pc.and_(pc.greater_equal(tb["min_lat"], y0), pc.less_equal(tb["min_lat"], y1)))
        idx = pc.indices_nonzero(m)
        rows = tb.take(idx).to_pylist()
        for r, i in zip(rows, idx.to_pylist()):
            r["tags"] = dict(r["tags"] or {})
            r["file"], r["rg"], r["row"] = f, g, i
        return rows

    out, t0 = [], time.time()
    with ThreadPoolExecutor(12) as ex:
        futs = [ex.submit(scan, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs)):
            out += fu.result()
            if k % 100 == 0:
                print(f"  scanned {k}/{len(jobs)} row groups, {len(out)} ways, {time.time() - t0:.0f} s", flush=True)
    return out


def fetch_geometry(ways):
    import pyarrow.parquet as pq
    fs = s3()
    want = [w for w in ways if w["tags"].get("highway") == "raceway"]
    by = defaultdict(list)
    for w in want:
        by[(w["file"], w["rg"])].append(w)

    def get(key):
        col = pq.ParquetFile(key[0], filesystem=fs, pre_buffer=True).read_row_group(key[1], columns=["wkt"])["wkt"]
        return [dict(w, wkt=col[w["row"]].as_py()) for w in by[key]]

    with ThreadPoolExecutor(12) as ex:
        return [w for part in ex.map(get, list(by)) for w in part]


def chain_loop(raceways):
    """The Nordschleife's toll-road ways in driving order, starting after the T13 way."""
    for w in raceways:
        body = w["wkt"][w["wkt"].index("(") + 1:-1]
        w["pts"] = [tuple(map(float, p.split())) for p in body.split(",")]
    key = lambda p: (round(p[0], 7), round(p[1], 7))  # noqa: E731
    starts = defaultdict(list)
    for w in raceways:
        starts[key(w["pts"][0])].append(w)
    first = next(w for w in raceways if w["tags"].get("name") == "Hatzenbach" and w["tags"].get("toll") == "yes")
    chain, cur = [first], first
    while True:
        nxt = [w for w in starts[key(cur["pts"][-1])] if w["tags"].get("toll") == "yes"]
        if len(nxt) != 1:
            raise RuntimeError(f"the loop does not continue uniquely after way {cur['id']} ({cur['tags'].get('name')})")
        if nxt[0]["id"] == first["id"]:
            break
        if any(w["id"] == nxt[0]["id"] for w in chain):
            raise RuntimeError("the ways run into a loop that does not include the start")
        chain.append(nxt[0])
        cur = nxt[0]
    toll = {w["id"] for w in raceways if w["tags"].get("toll") == "yes"}
    if toll - {w["id"] for w in chain}:
        raise RuntimeError(f"toll ways left out of the loop: {sorted(toll - {w['id'] for w in chain})}")
    i13 = next(i for i, w in enumerate(chain) if w["tags"].get("name") == "T13")
    return chain[i13 + 1:] + chain[:i13 + 1]


def centreline(order):
    from pyproj import Transformer
    pts, sec = [], []
    for w in order:
        p = w["pts"] if not pts else w["pts"][1:]
        pts += p
        sec += [w["tags"].get("name") or ""] * len(p)
    pts, sec = pts[:-1], sec[:-1]
    lon, lat = np.array(pts).T
    x, y = (np.asarray(a) for a in Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(lon, lat))
    X0, Y0 = float(x[0]), float(y[0])
    xc, yc = np.append(x, x[0]) - X0, np.append(y, y[0]) - Y0
    s0 = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xc), np.diff(yc)))])
    poly_len = float(s0[-1])
    su = np.arange(0.0, poly_len, 2.0)
    sec_u = [sec[min(int(np.searchsorted(s0, s, "right")) - 1, len(sec) - 1)] for s in su]
    ex, ey, L = loop_spline(np.interp(su, s0, xc), np.interp(su, s0, yc))
    n = len(ex)
    from scipy.spatial import cKDTree
    dev = cKDTree(np.c_[ex, ey]).query(np.c_[x - X0, y - Y0])[0]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    s1 = np.arange(n) * L / n
    names = [sec_u[min(int(s * su[-1] / s1[-1] / 2.0), len(sec_u) - 1)] for s in s1]
    return {"x": ex, "y": ey, "L": L, "poly_len": poly_len, "X0": X0, "Y0": Y0, "names": names, "s": s1,
            "dev_mean": float(dev.mean()), "dev_max": float(dev.max()), "clockwise": bool(area < 0), "nodes": len(x)}


def loop_spline(px, py, sigma: float = 0.3):
    """A periodic smoothing spline through a closed line (points about 2 m apart, ``sigma`` metres of scatter allowed),
    resampled every metre. Returns x, y and the length."""
    from scipy.interpolate import splev, splprep
    tck, _ = splprep([px, py], s=len(px) * sigma ** 2, per=1)
    uu = np.linspace(0.0, 1.0, 40000, endpoint=False)
    qx, qy = splev(uu, tck)
    sx = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(np.append(qx, qx[0])), np.diff(np.append(qy, qy[0]))))])
    L = float(sx[-1])
    n = int(round(L))
    ue = np.interp(np.arange(n) * L / n, sx, np.append(uu, 1.0))
    ex, ey = (np.asarray(a) for a in splev(ue, tck))
    return ex, ey, L


def recentre(cl, ed):
    """The centreline moved onto the middle of the road between the measured edges (the offset smoothed over about
    10 m: a Gaussian, as a running mean turns each step in the offset into a ramp with a kink at either end), fitted
    and resampled again; section names carried over from the nearest old station."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    X, Y = cl["x"], cl["y"]
    nx, ny = SV.left_normals(X, Y)
    c = gaussian_filter1d(0.5 * (ed["eL"] + ed["eR"]), 10.0, mode="wrap")
    px, py = X + c * nx, Y + c * ny
    ex, ey, L = loop_spline(px[::2], py[::2])
    j = cKDTree(np.c_[px, py]).query(np.c_[ex, ey])[1]
    out = dict(cl, x=ex, y=ey, L=L, s=np.arange(len(ex)) * L / len(ex), names=[cl["names"][k] for k in j])
    out["shift"] = 0.5 * (ed["eL"] + ed["eR"])
    return out


def bridge_spans(order, cl, pad: float = 8.0):
    """Station spans (on the line ``cl``) of the ways OpenStreetMap tags bridge=yes, ``pad`` metres longer each end."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    tr = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    tree = cKDTree(np.c_[cl["x"], cl["y"]])
    n = len(cl["x"])
    spans = []
    for w in order:
        if w["tags"].get("bridge") not in ("yes", "viaduct"):
            continue
        lon, lat = np.array(w["pts"]).T
        x, y = tr.transform(lon, lat)
        j = tree.query(np.c_[np.asarray(x) - cl["X0"], np.asarray(y) - cl["Y0"]])[1]
        a, b = int(j[0]), int(j[-1])
        if (b - a) % n > n // 2:
            a, b = b, a
        length = (b - a) % n
        spans.append((a - int(pad), a + length + int(pad)))
    return spans


def download(url, path):
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def elevation(cl):
    import rasterio
    from pyproj import Transformer
    from rasterio.merge import merge
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds
    from scipy.ndimage import map_coordinates, median_filter
    tiles = [rasterio.open(download(DEM.format(e=e), os.path.join(WORK, f"cop30_N50_E00{e}.tif"))) for e in (6, 7)]
    B = (6.90, 50.32, 7.03, 50.40)
    dsm, aff = merge(tiles, bounds=B)
    dsm = dsm[0].astype("float32")
    chm_src = rasterio.open(download(CHM, os.path.join(WORK, "chm_120203201.tif")))
    to3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    (x0, y0), (x1, y1) = to3857.transform(B[0], B[1]), to3857.transform(B[2], B[3])
    win = from_bounds(x0, y0, x1, y1, chm_src.transform)
    chm = chm_src.read(1, window=win).astype("float32")
    chm_dsm = np.zeros_like(dsm)
    reproject(chm, chm_dsm, src_transform=chm_src.window_transform(win), src_crs="EPSG:3857", dst_transform=aff,
              dst_crs="EPSG:4326", resampling=Resampling.average)
    inv = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lo, la = inv.transform(cl["x"] + cl["X0"], cl["y"] + cl["Y0"])
    col, row = ~aff * (np.asarray(lo), np.asarray(la))
    zc = map_coordinates(dsm, [np.asarray(row) - 0.5, np.asarray(col) - 0.5], order=1)
    cc = map_coordinates(chm_dsm, [np.asarray(row) - 0.5, np.asarray(col) - 0.5], order=1)

    def run_mean(a, w):
        p = np.concatenate([a[-w:], a, a[:w]])
        return np.convolve(p, np.ones(w) / w, "same")[w:-w]

    hz, hc = zc - run_mean(zc, 300), cc - run_mean(cc, 300)
    alpha = float(np.dot(hz, hc) / np.dot(hc, hc))  # the share of the canopy height that the radar surface includes
    z_raw = zc - alpha * cc
    z = run_mean(run_mean(median_filter(z_raw, size=61, mode="wrap"), 101), 51)
    return {"z": z, "z_raw": z_raw, "alpha": alpha, "canopy_mean": float(cc.mean()), "dsm": dsm, "aff": aff, "chm": chm_dsm}


def terrain(cl, el, z, dgm, margin=600.0, dx=25.0, flat=16.0, slope=0.7):
    """Ground around the track for the 3D view only (the physics uses the road profile): the lidar terrain model where
    its tiles reach, else the satellite surface model less its share of the tree height, held at the road's level
    near the track (within ``flat`` metres of the centreline the ground is 0.35 m below
    the road, and beyond that it may rise or fall at most ``slope`` metres per metre). The view draws the grid as
    flat triangles, so a grid point may rise above the road only once none of its cells can reach the road (one cell
    diagonal beyond ``flat``), or the ground would show through the asphalt."""
    from pyproj import Transformer
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    x, y = cl["x"], cl["y"]
    x0, y0 = float(np.floor((x.min() - margin) / dx) * dx), float(np.floor((y.min() - margin) / dx) * dx)
    nx, ny = int(np.ceil((x.max() + margin - x0) / dx)) + 1, int(np.ceil((y.max() + margin - y0) / dx)) + 1
    gx, gy = np.meshgrid(x0 + dx * np.arange(nx), y0 + dx * np.arange(ny))
    inv = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lo, la = inv.transform(gx.ravel() + cl["X0"], gy.ravel() + cl["Y0"])
    col, row = ~el["aff"] * (np.asarray(lo), np.asarray(la))
    rc = [np.asarray(row) - 0.5, np.asarray(col) - 0.5]
    zd = map_coordinates(el["dsm"], rc, order=1, mode="nearest") - el["alpha"] * map_coordinates(el["chm"], rc, order=1, mode="nearest")
    zl = SV.sample_rasters(dgm, gx + cl["X0"], gy + cl["Y0"], 1, chunk=20, nodata=-9999.0)[..., 0].ravel()
    zd = np.where(np.isfinite(zl), zl, zd)
    d, i = cKDTree(np.c_[x, y]).query(np.c_[gx.ravel(), gy.ravel()])
    zt = z[i] - 0.35
    room = slope * np.maximum(d - flat, 0.0)
    zg = np.clip(zd, zt - room, zt + room)
    # no higher than any stretch of road within reach (every 2 m of centreline, all passes of the road nearby)
    reach = flat + dx * math.sqrt(2.0)
    sub = slice(None, None, 2)
    dk, ik = cKDTree(np.c_[x[sub], y[sub]]).query(np.c_[gx.ravel(), gy.ravel()], k=160, distance_upper_bound=reach + 120.0)
    zs = np.append(z[sub], np.inf)
    ub = np.min(zs[ik] - 0.35 + slope * np.maximum(dk - reach, 0.0), axis=1)
    zg = np.minimum(zg, ub)
    return {"x0": x0, "y0": y0, "dx": dx, "nx": nx, "ny": ny,
            "z_dm": np.round((zg - z.min()) * 10).astype(int).tolist(),
            "lidar_share": round(float(np.isfinite(zl).mean()), 3),
            "note": "Display only: the DGM1 lidar terrain model (bare earth) where its tiles reach, else the Copernicus "
                    "GLO-30 surface less its share of the tree height; held to the road's level near the track. The "
                    "physics uses the road profile, not this ground."}


def main():
    from scipy.ndimage import gaussian_filter1d
    os.makedirs(WORK, exist_ok=True)
    print("1/7 finding the ways (Daylight OSM)")
    ways = cached("ways.pkl", scan_ways)
    raceways = cached("raceways.pkl", lambda: fetch_geometry(ways))
    print(f"2/7 chaining the loop from {len(raceways)} raceway ways")
    order = chain_loop(raceways)
    osm = centreline(order)
    print(f"    {len(order)} ways, {osm['nodes']} nodes, polyline {osm['poly_len']:.1f} m, smoothed {osm['L']:.1f} m, "
          f"{'clockwise' if osm['clockwise'] else 'anticlockwise'}, node deviation mean {osm['dev_mean']:.2f} m, max {osm['dev_max']:.2f} m")
    print("3/7 survey tiles (GeoBasis-DE / LVermGeoRP: DOP20 photos, DGM1 lidar terrain), checked against SHA-256")
    tiles = SV.fetch_tiles(WORK, osm["x"] + osm["X0"], osm["y"] + osm["Y0"])
    print(f"    {len(tiles['dop20rgb'])} photo tiles ({', '.join(tiles['dop20rgb_years'])}), "
          f"{len(tiles['dgm1'])} terrain tiles ({', '.join(tiles['dgm1_years'])})")

    def measure(c, tag, min_half):
        X, Y = c["x"] + c["X0"], c["y"] + c["Y0"]
        nx, ny = SV.left_normals(X, Y)
        return X, Y, nx, ny, cached(f"edges_{tag}.pkl",
                                    lambda: SV.find_edges(SV.cross_sections(tiles["dop20rgb"], X, Y, nx, ny), min_half))

    print("4/7 road edges from the photos; the centreline moved onto the middle of the road")
    ed0 = measure(osm, "osm", 0.5)[4]  # the mapped line can be a few metres off the middle of the road
    cl = recentre(osm, ed0)
    shift = np.abs(cl["shift"])
    X, Y, nx, ny, ed = measure(cl, "final", 2.5)
    n = len(X)
    eL, eR = ed["eL"], -ed["eR"]  # distances to the left and right edges
    width = eL + eR
    both = ed["okL"] & ed["okR"]
    print(f"    the mapped line was {shift.mean():.2f} m off the middle on average (95 % within {np.percentile(shift, 95):.2f} m, "
          f"at most {shift.max():.2f} m); length now {cl['L']:.1f} m")
    print(f"    width 5/50/95 %: {np.round(np.percentile(width, [5, 50, 95]), 2)} m; both edges seen on {100 * both.mean():.0f} %, "
          f"at least one on {100 * (ed['okL'] | ed['okR']).mean():.0f} %")
    print("5/7 kerbs")
    bands = cached("bands.pkl", lambda: SV.edge_bands(tiles["dop20rgb"], X, Y, nx, ny, ed["eL"], ed["eR"]))
    kb = {side: SV.find_kerbs(bands[side]) for side in ("L", "R")}
    kerbs = []
    for side, nm in (("L", "left"), ("R", "right")):
        kw = kb[side]["width"][:n]
        for a, b in SV.segments(kw > 0):
            idx = np.arange(a, b + 1) % n
            kerbs.append({"side": nm, "s_start": round(float(a) * cl["L"] / n, 1), "s_end": round(float(b) * cl["L"] / n, 1),
                          "width_m": round(float(np.median(kw[idx])), 2),
                          "width_measured": bool(kb[side]["measured"][:n][idx].mean() >= 0.5)})
        print(f"    {nm}: {len(SV.segments(kw > 0))} kerbs, {int((kw > 0).sum())} m, typical width {kb[side]['typical']:.2f} m")
    kerbs.sort(key=lambda k: k["s_start"] % cl["L"])
    print("6/7 height and banking (DGM1 lidar); ground for the view")
    bridges = bridge_spans(order, cl)
    lp = cached("lidar.pkl", lambda: SV.lidar_profile(tiles["dgm1"], X, Y, nx, ny, ed["eL"], ed["eR"], bridges))
    z = gaussian_filter1d(lp["z"], 4.0, mode="wrap")
    bank = -np.degrees(np.arctan(gaussian_filter1d(lp["slope"], 5.0, mode="wrap")))  # + raises the right edge
    el = elevation(osm)  # the satellite model: the ground beyond the lidar tiles, and a cross-check of the profile
    ds = cl["L"] / n

    def name_near(i):  # the nearest named section (a few stretches between the mapped ways have no name)
        for d in range(n // 2):
            for j in ((i + d) % n, (i - d) % n):
                if cl["names"][j]:
                    return cl["names"][j]
        return ""

    g = np.gradient(z, ds) * 100
    g50 = (np.roll(z, -25) - np.roll(z, 25)) / (50 * ds) * 100
    kv = np.gradient(np.gradient(z, ds), ds)
    crest = []
    for i in np.argsort(kv):
        if kv[i] >= 0 or len(crest) >= 6:
            break
        if all(min(abs(i - j), n - abs(i - j)) > 150 for j, _ in crest):
            crest.append((int(i), name_near(int(i))))
    from scipy.spatial import cKDTree
    jo = cKDTree(np.c_[osm["x"], osm["y"]]).query(np.c_[cl["x"], cl["y"]])[1]
    sections = []
    for i, nm in enumerate(cl["names"]):
        if not nm:
            continue
        s = round(float(cl["s"][i]), 1)
        if sections and sections[-1]["name"] == nm and i - sections[-1]["_i"] <= 60:
            sections[-1]["s_end"], sections[-1]["_i"] = s, i
        else:
            sections.append({"name": nm, "s_start": s, "s_end": s, "_i": i})
    for sct in sections:
        sct.pop("_i")
    ib = int(np.argmax(np.abs(bank)))
    checks = {
        "length_m": round(cl["L"], 1), "length_official_m": OFFICIAL_LENGTH_M,
        "length_difference_pct": round(100 * (cl["L"] - OFFICIAL_LENGTH_M) / OFFICIAL_LENGTH_M, 2),
        "osm_polyline_length_m": round(osm["poly_len"], 1),
        "centreline_to_osm_nodes_mean_m": round(osm["dev_mean"], 2), "centreline_to_osm_nodes_max_m": round(osm["dev_max"], 2),
        "osm_line_off_road_middle_mean_m": round(float(shift.mean()), 2),
        "osm_line_off_road_middle_p95_m": round(float(np.percentile(shift, 95)), 2),
        "osm_line_off_road_middle_max_m": round(float(shift.max()), 2),
        "direction": "clockwise" if osm["clockwise"] else "anticlockwise",
        "width_p5_m": round(float(np.percentile(width, 5)), 2), "width_median_m": round(float(np.median(width)), 2),
        "width_p95_m": round(float(np.percentile(width, 95)), 2),
        "width_measured_both_edges_pct": round(100 * float(both.mean()), 1),
        "width_measured_one_edge_pct": round(100 * float((ed["okL"] ^ ed["okR"]).mean()), 1),
        "kerbs": len(kerbs), "kerbs_left_m": int((kb["L"]["width"] > 0).sum()), "kerbs_right_m": int((kb["R"]["width"] > 0).sum()),
        "kerb_width_typical_m": round(float(np.median([k["width_m"] for k in kerbs])), 2) if kerbs else None,
        "elevation_range_m": round(float(z.max() - z.min()), 1), "elevation_range_published_m": PUBLISHED_RANGE_M,
        "lowest_m": round(float(z.min()), 1), "highest_m": round(float(z.max()), 1),
        "lowest_at": name_near(int(np.argmin(z))), "highest_at": name_near(int(np.argmax(z))),
        "max_climb_50m_pct": round(float(g50.max()), 1), "max_descent_50m_pct": round(float(-g50.min()), 1),
        "max_climb_local_pct": round(float(g.max()), 1), "max_descent_local_pct": round(float(-g.min()), 1),
        "max_climb_published_pct": PUBLISHED_MAX_CLIMB, "max_descent_published_pct": PUBLISHED_MAX_DESCENT,
        # a crest within 15 m of an interpolated bridge deck is partly interpolated: flagged
        "sharpest_crests": [{"at": nm, "s": round(float(i * ds), 0), "radius_m": round(float(-1 / kv[i]), 0),
                             **({"next_to_interpolated_bridge": True} if any(
                                 min((i - a) % n, (a - i) % n) <= 15 or min((i - b) % n, (b - i) % n) <= 15 or a <= i <= b
                                 for a, b in bridges) else {})} for i, nm in crest],
        "max_banking_deg": round(float(bank[ib]), 1), "max_banking_at": name_near(ib),
        "bridges_interpolated": len(bridges),
        "lidar_vs_satellite_profile_rms_m": round(float(np.sqrt(np.mean((z - z.mean() - (el["z"][jo] - el["z"][jo].mean())) ** 2))), 1),
    }
    print("7/7 writing", os.path.normpath(OUT))
    for k, v in checks.items():
        print(f"    {k}: {v}")
    step = 2
    sl = slice(None, None, step)
    est = lambda m: [[round(a * ds, 0), round(b * ds, 0)] for a, b in SV.segments(m)]  # noqa: E731
    yrs = lambda k: "/".join(tiles[k + "_years"])  # noqa: E731
    data = {
        "name": "Nordschleife",
        "description": "The Nürburgring Nordschleife, driven clockwise from the T13 start line: the OpenStreetMap layout on "
                       "the middle of the road as surveyed, with the measured width, kerbs, height and banking.",
        "closed": True, "width_m": round(float(np.median(width)), 2), "vertical_curve_m": 6.0,
        "x": np.round(cl["x"][sl], 2).tolist(), "y": np.round(cl["y"][sl], 2).tolist(),
        "z": np.round(z[sl] - z.min(), 3).tolist(), "z_base_m": round(float(z.min()), 1),
        "edge_left": np.round(eL[sl], 2).tolist(), "edge_right": np.round(eR[sl], 2).tolist(),
        "kerb_left": np.round(kb["L"]["width"][:n][sl], 2).tolist(), "kerb_right": np.round(kb["R"]["width"][:n][sl], 2).tolist(),
        "bank_deg": np.round(bank[sl], 2).tolist(),
        "origin": {"crs": "EPSG:25832 (ETRS89 / UTM zone 32N), heights DHHN2016", "easting": round(cl["X0"], 2),
                   "northing": round(cl["Y0"], 2)},
        "sections": sections, "kerbs": kerbs, "checks": checks,
        "estimated": {"edge_left": est(~ed["okL"]), "edge_right": est(~ed["okR"]),
                      "kerb_width": [[k["side"], k["s_start"], k["s_end"]] for k in kerbs if not k["width_measured"]],
                      "height_bridges": est(lp["bridge"])},
        "source": f"OpenStreetMap (Daylight v1.58); GeoBasis-DE / LVermGeoRP DOP20 {yrs('dop20rgb')} and DGM1 {yrs('dgm1')}",
        "accuracy": {
            "layout": "Measured: the OpenStreetMap centreline moved onto the middle of the road between the edges seen in the "
                      f"2023 aerial photos (the mapped line was {checks['osm_line_off_road_middle_mean_m']:.1f} m off on average, "
                      f"at most {checks['osm_line_off_road_middle_max_m']:.1f} m). The lap is "
                      f"{abs(checks['length_difference_pct']):.1f} % {'longer' if checks['length_difference_pct'] > 0 else 'shorter'} "
                      f"than the published {OFFICIAL_LENGTH_M / 1000:.3f} km.",
            "width": "Measured every metre in the 0.2 m aerial photos, between the painted edge lines: "
                     f"{checks['width_median_m']:.1f} m typically, {checks['width_p5_m']:.1f} to {checks['width_p95_m']:.1f} m "
                     f"(5-95 %). Both edges are seen on {checks['width_measured_both_edges_pct']:.0f} % of the lap and one on "
                     f"{checks['width_measured_one_edge_pct']:.0f} %; where an edge is hidden (deep tree shade, overpasses) it is "
                     "placed from the other edge and the width measured either side, or interpolated where both are "
                     "hidden; those stretches are listed under 'estimated'.",
            "kerbs": f"Measured: {checks['kerbs']} red-and-white kerbs found in the photos by their 4 m block pattern, "
                     f"{checks['kerbs_left_m']} m on the left and {checks['kerbs_right_m']} m on the right, typically "
                     f"{checks['kerb_width_typical_m']} m wide beyond the edge line (hand-checked on random samples: "
                     "docs/VALIDATION.md). A kerb deep in tree shade can be missed, and where its red cannot be seen its "
                     "width is the typical one. The kerb's height profile (25 mm, ribbed) is Veltr's, not surveyed.",
            "elevation": "Measured: the 1 m lidar terrain model on the road (median within 2 m of the centreline), smoothed "
                         f"over 4 m. Range {checks['elevation_range_m']:.0f} m against the published {PUBLISHED_RANGE_M:.0f} m; "
                         f"steepest over 50 m {checks['max_climb_50m_pct']:.0f} % up and {checks['max_descent_50m_pct']:.0f} % "
                         f"down (published {PUBLISHED_MAX_CLIMB:.0f} % and {PUBLISHED_MAX_DESCENT:.0f} %). Crests and "
                         "compressions longer than about 10 m are in the profile (the Flugplatz crest as reprofiled in 2015). "
                         f"Over the {len(bridges)} bridges the profile is interpolated (a bare-earth model has no decks).",
            "banking": "Measured: the crossfall of the lidar terrain across the road, smoothed over about 10 m; the most is "
                       f"{abs(checks['max_banking_deg']):.0f}° at {checks['max_banking_at']}. The Karussell's concrete banking "
                       "is in the average across the road, not as a separate steep lane.",
            "surface": "Uniform asphalt; the surface roughness is Veltr's ISO 8608 class, not a survey.",
        },
        "attribution": [
            "Map data © OpenStreetMap contributors, available under the Open Database License (ODbL) 1.0. This track file is "
            "a derived database of OpenStreetMap and is made available under the ODbL.",
            f"©GeoBasis-DE / LVermGeoRP {yrs('dop20rgb')} (DOP20 orthophotos) and {yrs('dgm1')} (DGM1 terrain model), "
            "Data licence Germany - attribution - Version 2.0 (www.govdata.de/dl-de/by-2-0). Changed: the road edges, "
            "kerbs, heights and banking were measured from them.",
            "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided "
            "under COPERNICUS by the European Union and ESA; all rights reserved (ground beyond the survey tiles, 3D view only).",
            "Canopy height: Meta and World Resources Institute, High Resolution Canopy Height Maps, CC BY 4.0 (3D view only).",
            "Nürburgring and Nordschleife are names of a real circuit, used here to identify it. Veltr is not affiliated with "
            "or endorsed by the circuit's owner.",
        ],
        "built_with": "tools/build_nordschleife.py",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"    {os.path.getsize(OUT) / 1e3:.0f} kB")
    ter = terrain(cl, el, z, tiles["dgm1"])
    tout = OUT.replace(".json", "_terrain.json")
    with open(tout, "w", encoding="utf-8") as f:
        json.dump({**ter, "attribution": " ".join(data["attribution"][1:3])}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"    terrain {ter['nx']} x {ter['ny']} every {ter['dx']:.0f} m ({100 * ter['lidar_share']:.0f} % lidar): "
          f"{os.path.getsize(tout) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

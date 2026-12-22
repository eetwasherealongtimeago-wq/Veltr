"""Build veltr/vehicle/tracks/nordschleife.json from open data: the OpenStreetMap centreline and a satellite elevation model.

Run it from the repository root with a Python that has pyarrow, pyproj, rasterio, scipy and numpy (they are not
Veltr's own dependencies):

    python tools/build_nordschleife.py [work-folder]

Sources (all read anonymously over HTTPS from their public AWS buckets):

* Centreline and section names: OpenStreetMap, the Daylight distribution v1.58 (November 2024),
  s3://daylight-openstreetmap/parquet/osm_features/release=v1.58/type=way/. © OpenStreetMap contributors, ODbL 1.0.
  The OSM ways tagged highway=raceway + toll=yes form the Nordschleife; their order and direction come from the ways
  themselves (oneway=yes, shared end nodes).
* Elevation: Copernicus DEM GLO-30 (tiles N50 E006 and N50 E007), s3://copernicus-dem-30m/. "Produced using
  Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS
  by the European Union and ESA; all rights reserved."
* Canopy height, to take the trees out of the surface model: Meta and World Resources Institute, High Resolution
  Canopy Height Maps (tile 120203201), s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/. CC BY 4.0.

Steps: find the ways (a scan of the location and tag columns of the 155 GB way table, about 10 minutes), fetch their
geometry, chain them into the loop starting at the end of the T13 way, project to ETRS89 / UTM 32N, fit a periodic
smoothing spline (sigma 0.3 m) and resample every metre, sample the elevation model on the centreline, subtract the
fitted share of the canopy height, and smooth the profile over the elevation model's real resolution (61 m median,
then 101 m and 51 m running means). The output is written every 2 m with the named sections and the checks, and
a ground grid for the 3D view goes to nordschleife_terrain.json.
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
    from scipy.interpolate import splev, splprep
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
    tck, _ = splprep([np.interp(su, s0, xc), np.interp(su, s0, yc)], s=len(su) * 0.3 ** 2, per=1)
    uu = np.linspace(0.0, 1.0, 40000, endpoint=False)
    px, py = splev(uu, tck)
    sx = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(np.append(px, px[0])), np.diff(np.append(py, py[0]))))])
    L = float(sx[-1])
    n = int(round(L))
    ue = np.interp(np.arange(n) * L / n, sx, np.append(uu, 1.0))
    ex, ey = (np.asarray(a) for a in splev(ue, tck))
    from scipy.spatial import cKDTree
    dev = cKDTree(np.c_[ex, ey]).query(np.c_[x - X0, y - Y0])[0]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    s1 = np.arange(n) * L / n
    names = [sec_u[min(int(s * su[-1] / s1[-1] / 2.0), len(sec_u) - 1)] for s in s1]
    return {"x": ex, "y": ey, "L": L, "poly_len": poly_len, "X0": X0, "Y0": Y0, "names": names, "s": s1,
            "dev_mean": float(dev.mean()), "dev_max": float(dev.max()), "clockwise": bool(area < 0), "nodes": len(x)}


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
    return {"z": z, "z_raw": z_raw, "alpha": alpha, "canopy_mean": float(cc.mean()), "dsm": dsm, "aff": aff}


def terrain(cl, el, margin=600.0, dx=25.0, flat=16.0, slope=0.7):
    """Ground around the track for the 3D view only (the physics uses the road profile): the surface model away from
    the track, held at the road's level near it (within ``flat`` metres of the centreline the ground is 0.35 m below
    the road, and beyond that it may rise or fall at most ``slope`` metres per metre). The view draws the grid as
    flat triangles, so a grid point may rise above the road only once none of its cells can reach the road (one cell
    diagonal beyond ``flat``), or the ground would show through the asphalt."""
    from pyproj import Transformer
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    x, y, z = cl["x"], cl["y"], el["z"]
    x0, y0 = float(np.floor((x.min() - margin) / dx) * dx), float(np.floor((y.min() - margin) / dx) * dx)
    nx, ny = int(np.ceil((x.max() + margin - x0) / dx)) + 1, int(np.ceil((y.max() + margin - y0) / dx)) + 1
    gx, gy = np.meshgrid(x0 + dx * np.arange(nx), y0 + dx * np.arange(ny))
    inv = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    lo, la = inv.transform(gx.ravel() + cl["X0"], gy.ravel() + cl["Y0"])
    col, row = ~el["aff"] * (np.asarray(lo), np.asarray(la))
    zd = map_coordinates(el["dsm"], [np.asarray(row) - 0.5, np.asarray(col) - 0.5], order=1, mode="nearest")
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
            "note": "Display only: the Copernicus GLO-30 surface (with its trees) away from the track, held to the road's "
                    "level near it. The physics uses the road profile, not this ground."}


def main():
    os.makedirs(WORK, exist_ok=True)
    print("1/4 finding the ways (Daylight OSM)")
    ways = cached("ways.pkl", scan_ways)
    raceways = cached("raceways.pkl", lambda: fetch_geometry(ways))
    print(f"2/4 chaining the loop from {len(raceways)} raceway ways")
    order = chain_loop(raceways)
    cl = centreline(order)
    print(f"    {len(order)} ways, {cl['nodes']} nodes, polyline {cl['poly_len']:.1f} m, smoothed {cl['L']:.1f} m, "
          f"{'clockwise' if cl['clockwise'] else 'anticlockwise'}, node deviation mean {cl['dev_mean']:.2f} m, max {cl['dev_max']:.2f} m")
    print("3/4 elevation (Copernicus GLO-30, canopy height)")
    el = elevation(cl)
    z = el["z"]
    g = np.gradient(z, cl["L"] / len(z)) * 100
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
    checks = {
        "length_m": round(cl["L"], 1), "length_official_m": OFFICIAL_LENGTH_M,
        "length_difference_pct": round(100 * (cl["L"] - OFFICIAL_LENGTH_M) / OFFICIAL_LENGTH_M, 2),
        "osm_polyline_length_m": round(cl["poly_len"], 1),
        "centreline_to_osm_nodes_mean_m": round(cl["dev_mean"], 2), "centreline_to_osm_nodes_max_m": round(cl["dev_max"], 2),
        "direction": "clockwise" if cl["clockwise"] else "anticlockwise",
        "elevation_range_m": round(float(z.max() - z.min()), 1), "elevation_range_published_m": PUBLISHED_RANGE_M,
        "lowest_m": round(float(z.min()), 1), "highest_m": round(float(z.max()), 1),
        "lowest_at": cl["names"][int(np.argmin(z))], "highest_at": cl["names"][int(np.argmax(z))],
        "max_climb_pct": round(float(g.max()), 1), "max_climb_published_pct": PUBLISHED_MAX_CLIMB,
        "max_descent_pct": round(float(-g.min()), 1), "max_descent_published_pct": PUBLISHED_MAX_DESCENT,
        "profile_rms_to_samples_m": round(float(np.sqrt(np.mean((z - el["z_raw"]) ** 2))), 2),
        "canopy_share_alpha": round(el["alpha"], 2), "canopy_over_centreline_mean_m": round(el["canopy_mean"], 1),
    }
    print("4/4 writing", os.path.normpath(OUT))
    for k, v in checks.items():
        print(f"    {k}: {v}")
    step = 2
    data = {
        "name": "Nordschleife",
        "description": "The Nürburgring Nordschleife, from its OpenStreetMap centreline, driven clockwise from the T13 start line.",
        "closed": True, "width_m": 9.0,
        "x": np.round(cl["x"][::step], 2).tolist(), "y": np.round(cl["y"][::step], 2).tolist(),
        "z": np.round(z[::step] - z.min(), 2).tolist(), "z_base_m": round(float(z.min()), 1),
        "origin": {"crs": "EPSG:25832 (ETRS89 / UTM zone 32N)", "easting": round(cl["X0"], 2), "northing": round(cl["Y0"], 2)},
        "sections": sections, "checks": checks,
        "accuracy": {
            "layout": "Calculated from the OpenStreetMap centreline: the lap length is within "
                      f"{abs(checks['length_difference_pct']):.1f} % of the published {OFFICIAL_LENGTH_M / 1000:.3f} km and the "
                      f"line stays within {checks['centreline_to_osm_nodes_max_m']:.1f} m of the mapped nodes.",
            "elevation": "Approximate: a 30 m satellite surface model, smoothed over about 100 m. The climbs and descents "
                         f"between sections are right in size (range {checks['elevation_range_m']:.0f} m against the published "
                         f"{PUBLISHED_RANGE_M:.0f} m), but crests, jumps and compressions shorter than about 100 m (Flugplatz, "
                         "Pflanzgarten, the Fuchsröhre compression) are not in the profile, and the steepest local gradients "
                         f"({checks['max_climb_pct']:.0f} % up, {checks['max_descent_pct']:.0f} % down) are steeper than the "
                         f"published {PUBLISHED_MAX_CLIMB:.0f} % and {PUBLISHED_MAX_DESCENT:.0f} %.",
            "width": "Not in the source data: 9 m is assumed everywhere.",
            "banking": "Not in the source data: the road is level across (the Karussell's banked concrete is not modelled).",
            "kerbs": "Not in the source data: Veltr places kerbs by rule on the insides of corners.",
            "surface": "Uniform asphalt; the surface roughness is Veltr's ISO 8608 class, not a survey.",
        },
        "attribution": [
            "Map data © OpenStreetMap contributors, available under the Open Database License (ODbL) 1.0. This track file is "
            "a derived database of OpenStreetMap and is made available under the ODbL.",
            "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided "
            "under COPERNICUS by the European Union and ESA; all rights reserved.",
            "Canopy height: Meta and World Resources Institute, High Resolution Canopy Height Maps, CC BY 4.0.",
            "Nürburgring and Nordschleife are names of a real circuit, used here to identify it. Veltr is not affiliated with "
            "or endorsed by the circuit's owner.",
        ],
        "built_with": "tools/build_nordschleife.py",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"    {os.path.getsize(OUT) / 1e3:.0f} kB")
    ter = terrain(cl, el)
    tout = OUT.replace(".json", "_terrain.json")
    with open(tout, "w", encoding="utf-8") as f:
        json.dump({**ter, "attribution": data["attribution"][1]}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"    terrain {ter['nx']} x {ter['ny']} every {ter['dx']:.0f} m: {os.path.getsize(tout) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

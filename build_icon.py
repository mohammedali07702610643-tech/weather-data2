import os, bz2, json, time, tempfile, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests

BASE = "https://opendata.dwd.de/weather/nwp/icon-eu/grib"
HOURS = 66
OUT = "site/icon"
LA0, LA1, LO0, LO1 = 29.5, 45.0, 25.0, 62.5
STRIDE = 2
VARS = {"clct": ("cloud_cover", 100, 0), "t_2m": ("temperature_2m", 100, 0),
        "pmsl": ("pressure_msl", 100, 1000), "relhum_2m": ("relative_humidity_2m", 100, 0),
        "tot_prec": ("precipitation", 1000, 0), "u_10m": ("u", 100, 0), "v_10m": ("v", 100, 0)}
S = requests.Session(); S.headers["User-Agent"] = "weather-map-live"

def url(d, hh, f, v):
    return f"{BASE}/{hh}/{v}/icon-eu_europe_regular-lat-lon_single-level_{d}{hh}_{f:03d}_{v.upper()}.grib2.bz2"

def exists(u):
    try: return S.head(u, timeout=30).status_code == 200
    except requests.RequestException: return False

def get_field(u, tries=3):
    import pygrib
    err = None
    for i in range(tries):
        try:
            r = S.get(u, timeout=120)
            if r.status_code == 404: return None
            if r.status_code != 200: raise IOError(r.status_code)
            with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as fh:
                fh.write(bz2.decompress(r.content)); p = fh.name
            try:
                m = pygrib.open(p)[1]
                a = np.ma.filled(m.values, np.nan).astype("float64")
                la, lo = m.latlons()
            finally: os.unlink(p)
            return a, la[:, 0], lo[0, :]
        except Exception as e:
            time.sleep(3 * (i + 1)); err = e
    print("  فشل:", u, err); return None

def crop(a, la, lo):
    if la[0] > la[-1]: a, la = np.flipud(a), la[::-1]
    ri = np.where((la >= LA0 - 1e-6) & (la <= LA1 + 1e-6))[0][::STRIDE]
    ci = np.where((lo >= LO0 - 1e-6) & (lo <= LO1 + 1e-6))[0][::STRIDE]
    return a[np.ix_(ri, ci)], la[ri], lo[ci]

def build_run(d, hh):
    got, grid = {}, {}
    jobs = [(v, f) for v in VARS for f in range(HOURS)]
    def work(j):
        v, f = j
        return j, get_field(url(d, hh, f, v))
    with ThreadPoolExecutor(8) as ex:
        for (v, f), r in ex.map(work, jobs):
            if r is None: continue
            a, la, lo = crop(*r)
            got[(v, f)] = a; grid = {"la": la, "lo": lo}
    if any((("clct", f) not in got) for f in range(HOURS)): return None
    return got, grid

def frames(got, v):
    if not all((v, f) in got for f in range(HOURS)): return None
    return [got[(v, f)] for f in range(HOURS)]

def convert(got):
    out = {}
    for v, (name, sc, off) in VARS.items():
        fr = frames(got, v)
        if fr is None: print("  متغير ناقص:", v); continue
        if v == "t_2m": fr = [x - 273.15 for x in fr]
        elif v == "pmsl": fr = [x / 100 for x in fr]
        elif v in ("u_10m", "v_10m"): fr = [x * 3.6 for x in fr]
        elif v in ("clct", "relhum_2m"): fr = [np.clip(x, 0, 100) for x in fr]
        elif v == "tot_prec":
            fr = [np.zeros_like(fr[0])] + [np.maximum(fr[i] - fr[i - 1], 0) for i in range(1, len(fr))]
        out[name] = fr
    if "u" in out and "v" in out:
        out["wind_speed_10m"] = [np.hypot(a, b) for a, b in zip(out["u"], out["v"])]
    return out

def write_site(out, grid, base):
    la, lo = grid["la"], grid["lo"]; ny, nx = len(la), len(lo)
    spec = {name: (sc, off) for _, (name, sc, off) in VARS.items() if name in out}
    if "wind_speed_10m" in out: spec["wind_speed_10m"] = (100, 0)
    for name, (sc, off) in spec.items():
        os.makedirs(f"{OUT}/data/{name}", exist_ok=True)
        for i, a in enumerate(out[name]):
            q = np.clip(np.round((np.nan_to_num(a) - off) * sc), -32768, 32767).astype("<i2")
            open(f"{OUT}/data/{name}/{i:02d}.bin", "wb").write(q.tobytes())
    meta = {"run": base.strftime("%Y-%m-%dT%H:%MZ"), "model": "icon-eu",
            "t0": int(base.replace(tzinfo=dt.timezone.utc).timestamp() * 1000),
            "nx": nx, "ny": ny, "la0": float(la.min()), "la1": float(la.max()),
            "lo0": float(lo.min()), "lo1": float(lo.max()), "hours": HOURS,
            "vars": {k: list(v) for k, v in spec.items()}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(meta, open(f"{OUT}/index.json", "w"))
    print("تم ICON-EU:", meta["run"], f"{nx}x{ny}", HOURS, list(spec))

def main():
    now = dt.datetime.utcnow()
    for back in range(0, 8):
        base = now - dt.timedelta(hours=6 * back)
        base = base.replace(hour=base.hour // 6 * 6, minute=0, second=0, microsecond=0)
        d, hh = base.strftime("%Y%m%d"), base.strftime("%H")
        print("محاولة دورة", d, hh)
        if not (exists(url(d, hh, 0, "clct")) and exists(url(d, hh, HOURS - 1, "clct"))):
            print("  الدورة غير مكتملة"); continue
        r = build_run(d, hh)
        if r is None: print("  بيانات السحاب ناقصة"); continue
        write_site(convert(r[0]), r[1], base); return
    raise SystemExit("تعذر إيجاد دورة ICON-EU مكتملة")

if __name__ == "__main__":
    main()

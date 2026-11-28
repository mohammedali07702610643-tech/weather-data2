"""يحمّل توقعات GFS (NOAA) لمنطقة العراق والجوار ويحوّلها إلى ملفات ثنائية صغيرة لصفحة الخريطة."""
import os, json, time, tempfile, datetime as dt
import numpy as np, requests

N, S, W, E = 45, 10, 25, 65      # حدود المنطقة
HOURS = 66                        # عدد الساعات المطلوبة (f000..f065)
OUT = "site"
SPEC = {  # الاسم: (معامل التكبير, الإزاحة) ، التخزين Int16
    "temperature_2m": (100, 0), "wind_speed_10m": (100, 0), "u": (100, 0), "v": (100, 0),
    "precipitation": (1000, 0), "cloud_cover": (100, 0), "pressure_msl": (100, 1000),
    "relative_humidity_2m": (100, 0), "visibility": (1, 0)}
URL = ("https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?dir=%2Fgfs.{ymd}%2F{hh}%2Fatmos"
       "&file=gfs.t{hh}z.pgrb2.0p25.f{f:03d}&var_TMP=on&var_UGRD=on&var_VGRD=on&var_PRATE=on"
       "&var_TCDC=on&var_PRMSL=on&var_RH=on&var_VIS=on&lev_2_m_above_ground=on&lev_10_m_above_ground=on"
       "&lev_surface=on&lev_entire_atmosphere=on&lev_mean_sea_level=on&subregion="
       "&toplat={N}&leftlon={W}&rightlon={E}&bottomlat={S}")

def fetch(ymd, hh, f, tries=3):
    for i in range(tries):
        try:
            r = requests.get(URL.format(ymd=ymd, hh=hh, f=f, N=N, W=W, E=E, S=S), timeout=120,
                             headers={"User-Agent": "weather-map-live"})
            if r.status_code == 200 and r.content[:4] == b"GRIB":
                return r.content
            if r.status_code in (404, 400):
                return None
        except requests.RequestException:
            pass
        time.sleep(5 * (i + 1))
    return None

def classify(m):
    n, t, l = (m.name or "").lower(), m.typeOfLevel, m.level
    if "temperature" in n and t == "heightAboveGround" and l == 2: return "t"
    if "u wind" in n or "u-component" in n or "u component" in n: return "u" if l == 10 else None
    if "v wind" in n or "v-component" in n or "v component" in n: return "v" if l == 10 else None
    if "relative humidity" in n and l == 2: return "rh"
    if "visibility" in n: return "vis"
    if "precipitation rate" in n: return "pr"
    if "cloud cover" in n and t in ("atmosphere", "entireAtmosphere"): return "tcc"
    if ("msl" in n or "mean sea level" in n) and t == "meanSea": return "msl"
    return None

def parse(raw):
    import pygrib
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as fh:
        fh.write(raw); p = fh.name
    got, lats, lons = {}, None, None
    for m in pygrib.open(p):
        k = classify(m)
        if not k:
            print("  تجاهل:", m.name, m.typeOfLevel, m.level); continue
        got[k] = np.array(m.values, dtype="float64")
        if lats is None: lats, lons = m.latlons()
    os.unlink(p)
    return got, lats, lons

def convert(g):
    o = {}
    if "t" in g: o["temperature_2m"] = g["t"] - 273.15
    if "u" in g and "v" in g:
        o["u"], o["v"] = g["u"] * 3.6, g["v"] * 3.6
        o["wind_speed_10m"] = np.hypot(g["u"], g["v"]) * 3.6
    if "pr" in g: o["precipitation"] = np.maximum(g["pr"] * 3600, 0)
    if "tcc" in g: o["cloud_cover"] = np.clip(g["tcc"], 0, 100)
    if "msl" in g: o["pressure_msl"] = g["msl"] / 100
    if "rh" in g: o["relative_humidity_2m"] = np.clip(g["rh"], 0, 100)
    if "vis" in g: o["visibility"] = np.clip(g["vis"], 0, 32767)
    return o

def write_site(frames, lats, lons, base):
    ny, nx = lats.shape
    for name, (sc, off) in SPEC.items():
        os.makedirs(f"{OUT}/data/{name}", exist_ok=True)
        prev = np.zeros((ny, nx))
        for i, fr in enumerate(frames):
            a = fr.get(name, prev)
            prev = a
            q = np.clip(np.round((np.nan_to_num(a) - off) * sc), -32768, 32767).astype("<i2")
            open(f"{OUT}/data/{name}/{i:02d}.bin", "wb").write(q.tobytes())
    meta = {"run": base.strftime("%Y-%m-%dT%H:%MZ"), "t0": int(base.replace(tzinfo=dt.timezone.utc).timestamp() * 1000),
            "nx": nx, "ny": ny, "la0": float(lats.min()), "la1": float(lats.max()),
            "lo0": float(lons.min()), "lo1": float(lons.max()), "hours": len(frames),
            "vars": {k: list(v) for k, v in SPEC.items()}}
    json.dump(meta, open(f"{OUT}/index.json", "w"))
    print("تم:", meta["run"], f"{nx}x{ny}", len(frames), "ساعة")

def main():
    now = dt.datetime.utcnow()
    for back in range(0, 8):
        base = now - dt.timedelta(hours=6 * back)
        base = base.replace(hour=base.hour // 6 * 6, minute=0, second=0, microsecond=0)
        ymd, hh = base.strftime("%Y%m%d"), base.strftime("%H")
        print("محاولة دورة", ymd, hh)
        frames, lats, lons = [], None, None
        for f in range(HOURS):
            raw = fetch(ymd, hh, f, tries=1 if f == 0 else 3)
            if raw is None: break
            g, la, lo = parse(raw)
            if lats is None: lats, lons = la, lo
            frames.append(convert(g)); time.sleep(0.4)
        if len(frames) >= 50:
            if lats[0, 0] > lats[-1, 0]:        # ترتيب الصفوف من الجنوب للشمال
                lats, lons = np.flipud(lats), np.flipud(lons)
                frames = [{k: np.flipud(v) for k, v in fr.items()} for fr in frames]
            write_site(frames, lats, lons, base); return
        print("بيانات غير كافية:", len(frames), "ساعة")
    raise SystemExit("تعذر إيجاد دورة GFS مكتملة")

if __name__ == "__main__":
    main()

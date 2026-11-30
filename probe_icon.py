import bz2, datetime as dt, sys, requests
import pygrib

BASE = "https://opendata.dwd.de/weather/nwp"
BAGHDAD = (33.31, 44.37)
now = dt.datetime.utcnow()

def runs():
    for back in range(0, 30, 3):
        t = now - dt.timedelta(hours=back)
        h = (t.hour // 6) * 6
        yield t.replace(hour=h, minute=0, second=0, microsecond=0)

def try_get(url):
    r = requests.get(url, timeout=120)
    print(" ", r.status_code, url, len(r.content) // 1024, "KB")
    return r.content if r.status_code == 200 else None

def inspect(raw, label):
    path = "/tmp/f.grib2"
    open(path, "wb").write(bz2.decompress(raw))
    g = pygrib.open(path)[1]
    print(label, "->", g.name, "| grid:", g.gridType, "| shape:", g.values.shape)
    try:
        la, lo = g.latlons()
        print("  lat", la.min(), la.max(), "lon", lo.min(), lo.max())
        d = ((la - BAGHDAD[0]) ** 2 + (lo - BAGHDAD[1]) ** 2)
        i = d.argmin()
        print("  Baghdad cloud cover %:", float(g.values.flat[i]))
    except Exception as e:
        print("  latlons not available:", e)

ok = False
for run in runs():
    d, hh = run.strftime("%Y%m%d"), run.strftime("%H")
    print("== run", d, hh)
    u = f"{BASE}/icon-eu/grib/{hh}/clct/icon-eu_europe_regular-lat-lon_single-level_{d}{hh}_000_CLCT.grib2.bz2"
    raw = try_get(u)
    if raw:
        inspect(raw, "ICON-EU")
        ok = True
    u2 = f"{BASE}/icon/grib/{hh}/clct/icon_global_icosahedral_single-level_{d}{hh}_000_CLCT.grib2.bz2"
    raw2 = try_get(u2)
    if raw2:
        inspect(raw2, "ICON-global")
        ok = True
    if ok:
        break
print("RESULT:", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)

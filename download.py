"""Download every measurement of the study from public archives. No account, no request and no payment is needed.

  python download.py clouds      Himawari-8/9 cloud products, June to September 2020 to 2026    12 GB on disk
  python download.py weather     forecasts of the American weather service (GFS)                0.1 GB
  python download.py reanalysis  hourly rain of ERA5                                            0.1 GB
  python download.py ground      reports of weather observers in Bangladesh                     60 MB
  python download.py maps        flood, power line and road maps of Bangladesh                  0.3 GB to fetch

One cloud file of the full disk has up to 850 MB. Only the pieces that cover the window are requested
(HTTP range requests), about 1 MB per image. Files that are already there are skipped, so the
download can be stopped and started again. Use --jobs to set the number of parallel requests.
"""
import argparse, io, os, re, struct, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import h5py, numpy as np, requests

GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
ISD = "https://noaa-global-hourly-pds.s3.amazonaws.com/"
ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/"
KIT = "https://zenodo.org/records/23265234/files/BGD.zip?download=1"
ROWS, COLS = (1400, 1800), (400, 800)
LEADS = (5, 7, 9, 11, 13)
YEARS = range(2020, 2027)
FIRST = {2023: date(2023, 8, 20)}            # the archive has no cloud heights between the two satellites before this day
_s = None


def bucket(day):
    """Himawari-9 took over in December 2022."""
    return f"https://noaa-himawari{8 if day < date(2022, 12, 13) else 9}.s3.amazonaws.com/"


def web():
    global _s
    if _s is None:
        _s = requests.Session()
        r = requests.adapters.Retry(total=6, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        _s.mount("https://", requests.adapters.HTTPAdapter(max_retries=r))
    return _s


def part(url, a, b):
    r = web().get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60)
    r.raise_for_status()
    return r.content


class Remote(io.RawIOBase):
    """A read-only file on a web server that fetches blocks of 16 kB when they are needed."""

    def __init__(self, url, size, block=2**14):
        super().__init__()
        self.url, self.size, self.block, self.at, self.have = url, size, block, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, o, whence=0):
        self.at = (0, self.at, self.size)[whence] + o
        return self.at

    def readinto(self, buf):
        n, out = min(len(buf), self.size - self.at), b""
        while len(out) < n:
            k, o = divmod(self.at + len(out), self.block)
            if k not in self.have:
                self.have[k] = part(self.url, k * self.block, min(self.size, (k + 1) * self.block))
            out += self.have[k][o:o + n - len(out)]
        buf[:n] = out
        self.at += n
        return n


def window(url, size, names):
    """The window of some variables of a remote HDF5 file."""
    out = {}
    with h5py.File(Remote(url, size), "r") as h:
        for v in names:
            d = h[v]
            cr, cc = d.chunks[:2]
            info = [(r, c, d.id.get_chunk_info_by_coord((r, c))) for r in range(*ROWS, cr) for c in range(*COLS, cc)]
            a = np.empty((ROWS[1] - ROWS[0], COLS[1] - COLS[0]), d.dtype)
            lo, hi = min(i.byte_offset for *_, i in info), max(i.byte_offset + i.size for *_, i in info)
            whole = part(url, lo, hi) if hi - lo < 3e6 else None
            for r, c, i in info:
                b = whole[i.byte_offset - lo:][:i.size] if whole else part(url, i.byte_offset, i.byte_offset + i.size)
                b = zlib.decompress(b)
                if d.shuffle and d.dtype.itemsize > 1:
                    b = np.frombuffer(b, "u1").reshape(d.dtype.itemsize, -1).T.tobytes()
                a[r - ROWS[0]:, c - COLS[0]:][:cr, :cc] = np.frombuffer(b, d.dtype).reshape(cr, cc)
            out[v] = a
    return out


def listing(base, prefix):
    out, token = [], None
    while True:
        r = web().get(base, params={"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}, timeout=60)
        r.raise_for_status()
        out += [(base + k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", r.text)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", r.text)
        if not m:
            return out
        token = m[1]


def image(job):
    clock, height, mask = job
    for n in range(4):
        try:
            h = window(*height, ["CldTopHght", "CldOptDpth"])
            m = window(*mask, ["CloudMask"])["CloudMask"]
            top, tau = (np.nan_to_num(h[v], nan=-999) for v in ("CldTopHght", "CldOptDpth"))
            top = np.where(top > -900, np.clip(np.round(top / 100), 0, 250), 255).astype("u1")          # 100 m
            tau = np.where(tau > -900, np.clip(np.round(tau * 10), 0, 250), 255).astype("u1")           # 0.1
            return clock, m.astype("i1"), top, tau
        except Exception as e:
            err = e
            time.sleep(1 + n)
    print("failed", height[0], err, flush=True)


def kind(name):
    """Cloud height or cloud mask file. The names changed in 2021."""
    if "CHGT" in name or "CLOUD_HEIGHT" in name:
        return "h"
    if "CMSK" in name or "CLOUD_MASK" in name:
        return "m"


def one_day(day):
    f = f"work/raw/{day}a.npz"
    if os.path.exists(f):
        return day, -1
    files = {}
    for url, size in listing(bucket(day), f"AHI-L2-FLDK-Clouds/{day:%Y/%m/%d}/"):
        clock, name = url.split("/")[-2:]
        if clock[2:] in ("00", "20", "40") and kind(name):
            files.setdefault(clock, {})[kind(name)] = (url, size)
    r = [x for x in (image((c, v["h"], v["m"])) for c, v in sorted(files.items()) if len(v) == 2) if x]
    if r:
        np.savez_compressed(f + ".tmp.npz", t=[x[0] for x in r], m=np.stack([x[1] for x in r]), h=np.stack([x[2] for x in r]), c=np.stack([x[3] for x in r]))
        os.replace(f + ".tmp.npz", f)
    return day, len(r)


def clouds(jobs):
    os.makedirs("work/raw", exist_ok=True)
    days = [a + timedelta(i) for y in YEARS for a in [FIRST.get(y, date(y, 6, 1))] for i in range((date(y, 9, 30) - a).days + 1)]
    with Pool(jobs) as pool:
        for n, (d, k) in enumerate(pool.imap_unordered(one_day, days)):
            print(f"{n + 1}/{len(days)}", d, "was there" if k < 0 else f"{k} images", flush=True)


def cycle(job):
    import eccodes
    day, hour, lead = job
    url = f"{GFS}gfs.{day:%Y%m%d}/{hour:02d}/atmos/gfs.t{hour:02d}z.pgrb2.0p25.f{lead:03d}"
    for n in range(4):
        try:
            r = web().get(url + ".idx", timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            rows, out = [x.split(":") for x in r.text.strip().split("\n")], []
            for name, level in (("TCDC", "entire atmosphere"), ("LCDC", "low cloud layer"), ("HCDC", "high cloud layer")):
                i = next(k for k, x in enumerate(rows) if x[3:6] == [name, level, f"{lead} hour fcst"])
                g = eccodes.codes_new_from_message(part(url, int(rows[i][1]), int(rows[i + 1][1])))
                out.append(eccodes.codes_get_values(g).reshape(721, 1440)[248:281, 336:381])             # 28 to 20 N, 84 to 95 E
                eccodes.codes_release(g)
            return [str(day), str(hour), str(lead)], np.round(np.array(out)).astype("u1")
        except Exception as e:
            err = e
            time.sleep(1 + n)
    print("failed", url, err, flush=True)


def weather(jobs):
    """Four runs a day. The public archive starts in 2021."""
    os.makedirs("work/gfs", exist_ok=True)
    with Pool(min(jobs, 32)) as pool:
        for y in YEARS[1:]:
            days = [date(y, 5, 31) + timedelta(i) for i in range(123)]
            for i in range(0, len(days), 30):
                f = f"work/gfs/{days[i]}.npz"
                if not os.path.exists(f):
                    r = [x for x in pool.map(cycle, [(d, h, l) for d in days[i:i + 30] for h in (0, 6, 12, 18) for l in LEADS]) if x]
                    np.savez_compressed(f, k=[x[0] for x in r], z=np.stack([x[1] for x in r]))
                    print(days[i], len(r), "fields", flush=True)


def era5_field(job):
    """The window 28 to 20 N, 84 to 95 E of one hour. A file is a chain of compressed blocks: only those with the window are read."""
    from numcodecs import Blosc
    v, t = job
    url, (r0, r1, c0, c1) = f"{ERA5}{v}/{int((t - datetime(1900, 1, 1)).total_seconds() // 3600)}.0.0", (248, 281, 336, 381)
    for n in range(5):
        try:
            h = part(url, 0, 4096)
            size, block, packed = struct.unpack("<III", h[4:16])
            count = (size + block - 1) // block
            at = np.frombuffer(h[16:16 + 4 * count], "<i4")
            a, b = r0 * 1440 * 4, r1 * 1440 * 4
            i, l = a // block, (b - 1) // block
            end, m = int(at[l + 1]) if l + 1 < count else packed, l - i + 1
            head = h[:4] + struct.pack("<III", m * block, block, 16 + 4 * m + end - int(at[i])) + (at[i:l + 1] - at[i] + 16 + 4 * m).astype("<i4").tobytes()
            x = Blosc().decode(head + part(url, int(at[i]), end))[a - i * block:b - i * block]
            return np.frombuffer(x, "<f4").reshape(-1, 1440)[:, c0:c1].copy()
        except Exception as e:
            err = e
            time.sleep(1 + n)
    print("failed", url, err, flush=True)
    return np.full((r1 - r0, c1 - c0), np.nan, "f4")


def reanalysis(jobs):
    hours = [datetime(y, 6, 1) + timedelta(hours=h) for y in YEARS for h in range(122 * 24)]
    with Pool(min(jobs, 24)) as pool:
        z = np.stack(pool.map(era5_field, [("total_precipitation", x) for x in hours], chunksize=20))
    np.savez_compressed("work/era5_total_precipitation.npz", t=np.array(hours, "datetime64[h]"), z=z)
    print(len(z), "fields", flush=True)


def ground(jobs):
    """Reports of the stations whose name ends with BG, the code of Bangladesh in the archive."""
    import pandas as pd
    cols = ["STATION", "NAME", "LATITUDE", "LONGITUDE", "DATE", "REPORT_TYPE", "GF1", "GA1", "GA2", "GA3", "AA1", "CIG", "MW1"]

    def get(url):
        d = pd.read_csv(io.StringIO(web().get(url, timeout=120).text), low_memory=False)
        return d.reindex(columns=cols) if ", BG" in str(d.NAME.iloc[0]) else None

    urls = [u for y in range(2020, 2026) for area in ("418", "419") for u, _ in listing(ISD, f"{y}/{area}")]
    with ThreadPoolExecutor(min(jobs, 12)) as pool:
        d = pd.concat([x for x in pool.map(get, urls) if x is not None])
    d["t"] = pd.to_datetime(d.DATE)
    d = d[d.t.dt.month.isin([6, 7, 8, 9])]
    d.to_pickle("work/ground.pkl")
    print(len(d), "reports from", d.STATION.nunique(), "stations")


def maps(jobs):
    os.makedirs("work/maps", exist_ok=True)
    with web().get(KIT, stream=True, timeout=120) as r, open("work/maps/BGD.zip", "wb") as f:
        r.raise_for_status()
        for piece in r.iter_content(2**20):
            f.write(piece)
    zipfile.ZipFile("work/maps/BGD.zip").extractall("work/maps")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = dict(clouds=clouds, weather=weather, reanalysis=reanalysis, ground=ground, maps=maps)
    a.add_argument("what", nargs="+", choices=list(jobs))
    a.add_argument("--jobs", type=int, default=48)
    a = a.parse_args()
    os.makedirs("work", exist_ok=True)
    for w in a.what:
        jobs[w](a.jobs)

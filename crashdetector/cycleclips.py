"""Fetch front-dashcam excerpts at the CycleCrash authors' published timestamps."""
import csv
import io
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from urllib.parse import parse_qs, urlsplit

import av
import requests

from .storage import local


def seconds(value):
    h, m, s, hundredths = map(int, value.split(":"))
    return h * 3600 + m * 60 + s + hundredths / 100


def recordings():
    groups = defaultdict(list)
    with local("data/cyclecrash/dataset.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            url = urlsplit(row["Link"])
            key = parse_qs(url.query).get("v", [""])[0]
            if (url.hostname in {"www.youtube.com", "youtube.com"}
                    and re.fullmatch(r"[\w-]{11}", key)
                    and row["Camera Position"].strip() in {"Front Dashcam", "Front Dashcam, Risky"}):
                groups[key].append(row)
    return groups


def clip_path(row):
    return local("data/cyclecrash/clips") / f"{int(row['Id']):04d}.mp4"


class VideoRanges(io.RawIOBase):
    """Seek the public MP4 index and fetch only blocks containing requested excerpts."""
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.session = requests.Session()
        self.block = lru_cache(maxsize=12)(self.get_block)

    def close(self):
        self.block.cache_clear()
        self.session.close()
        super().close()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        if self.pos < 0:
            raise OSError("Seek before start")
        return self.pos

    def get_block(self, start):
        end = min(self.size, start + 1024**2) - 1
        for attempt in range(3):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(12,30))
                r.raise_for_status()
                if r.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}" or len(r.content) != end-start+1:
                    raise OSError("Unexpected public video byte range")
                return r.content
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.size, self.pos + size)
        pieces = []
        while self.pos < stop:
            start = self.pos // 1024**2 * 1024**2
            take = min(stop, start + 1024**2)
            pieces.append(self.block(start)[self.pos-start:take-start])
            self.pos = take
        return b"".join(pieces)


def encode_excerpt(source, row):
    path = clip_path(row)
    start, stop = (seconds(row[k]) for k in ("Start Time", "End Time"))
    write_excerpt(source,path,start,stop)


def write_excerpt(source, path, start, stop):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not 0 <= start < stop or stop - start > 30:
        raise ValueError("Invalid source interval")
    stream = source.streams.video[0]
    origin = float((stream.start_time or 0) * stream.time_base)
    source.seek(int((start + origin) / stream.time_base), stream=stream)
    tmp = path.with_suffix(".partial.mp4")
    count, last, first = 0, None, None
    try:
        with av.open(str(tmp), "w") as output:
            target = output.add_stream("libx264", rate=12)
            target.width, target.height = stream.width // 2 * 2, stream.height // 2 * 2
            target.pix_fmt = "yuv420p"
            target.options = {"crf":"20", "preset":"veryfast"}
            for frame in source.decode(stream):
                t = float(frame.time) - origin
                if t >= stop:
                    break
                if t < start or t + 1e-6 < start + count/12:
                    continue
                first = t if first is None else first
                last = t
                frame = frame.reformat(width=target.width, height=target.height, format="yuv420p")
                frame.pts, frame.time_base = count, Fraction(1,12)
                for packet in target.encode(frame):
                    output.mux(packet)
                count += 1
            for packet in target.encode():
                output.mux(packet)
        if not count or first-start > .25 or stop-last > .3 or abs(count/12 - (stop-start)) > .3:
            raise ValueError("Incomplete source interval")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def public_mp4(key):
    from yt_dlp import YoutubeDL
    with YoutubeDL({"cachedir":False,"quiet":True,"no_warnings":True,"socket_timeout":12,
                    "retries":1,"extractor_retries":1,"js_runtimes":{"node":{}}}) as y:
        info = y.extract_info("https://www.youtube.com/watch?v="+key, download=False)
    formats = [f for f in info["formats"] if f.get("protocol") == "https" and f.get("ext") == "mp4"
               and f.get("vcodec","").startswith("avc") and f.get("filesize") and 240 <= f.get("height",0) <= 720]
    fmt = min(formats, key=lambda f: abs(f["height"]-360))
    return VideoRanges(fmt["url"], fmt["filesize"])


def fetch_recording(pair):
    key, rows = pair
    rng = random.Random(key)
    # Cap prolific compilations while retaining both hazards and routine driving.
    chosen = []
    for severity, limit in (("N.A.", 40), ("0", 12), ("positive", 18)):
        members = [r for r in rows if (r["Severity Score"] in {"1","2","3","4"} if severity == "positive"
                                       else r["Severity Score"] == severity)]
        chosen += rng.sample(members, min(limit, len(members)))
    pending = sorted((r for r in chosen if not clip_path(r).exists()), key=lambda r: seconds(r["Start Time"]))
    if not pending:
        return
    try:
        with public_mp4(key) as remote, av.open(remote,format="mp4") as source:
            for row in pending:
                try:
                    encode_excerpt(source, row)
                except ValueError:
                    continue
        print(key, sum(clip_path(r).exists() for r in chosen), "clips", flush=True)
    except Exception as exc:
        # Public uploads sometimes disappear. Never include an unavailable file.
        print(key, type(exc).__name__, "source unavailable", flush=True)


def fetch():
    groups = recordings()
    chosen = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:65]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch_recording, chosen))

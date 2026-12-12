"""Collect one short forward-camera sequence per Argoverse 2 validation log."""
import hashlib
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .cap_extension import encode
from .crowd import rank
from .storage import configure, digest, local, read_json, write_json

BUCKET = "https://argoverse.s3.us-east-1.amazonaws.com/"
PREFIX = "datasets/av2/sensor/val/"
FOLDER = "data/argoverse"
MANIFEST = FOLDER + "/candidates.json"
sessions = threading.local()


def get(url, **kwargs):
    if not hasattr(sessions, "client"):
        sessions.client = requests.Session()
        retries = Retry(total=4, backoff_factor=.5, status_forcelist=(429, 500, 502, 503, 504))
        sessions.client.mount("https://", HTTPAdapter(max_retries=retries))
    for attempt in range(4):
        try:
            response = sessions.client.get(url, timeout=(20, 60), **kwargs)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def listing(prefix, delimiter=None):
    params = {"list-type": 2, "prefix": prefix}
    if delimiter:
        params["delimiter"] = delimiter
    root = ET.fromstring(get(BUCKET, params=params).content)
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Expected one page of validation logs or frame keys")
    return root


def collect():
    local(FOLDER + "/clips").mkdir(parents=True, exist_ok=True)
    rows = read_json(MANIFEST) if local(MANIFEST).exists() else {}
    logs = [n.text for n in listing(PREFIX, "/").findall("{*}CommonPrefixes/{*}Prefix")]
    selected = sorted(logs, key=rank)
    def one(prefix):
        log = prefix.rstrip("/").split("/")[-1]
        path = FOLDER + "/clips/" + log + ".mp4"
        if path in rows and local(path).exists() and rows[path]["sha256"] == digest(local(path)):
            return path, rows[path]
        camera = prefix + "sensors/cameras/stereo_front_left/"
        objects = sorted((n.findtext("{*}Key"), n.findtext("{*}ETag").strip('"'))
                         for n in listing(camera).findall("{*}Contents") if n.findtext("{*}Key").endswith(".jpg"))
        start = max(0, (len(objects)-96)//2)
        frames = objects[start:start+96:2]
        times = [int(k.split("/")[-1].split(".")[0]) for k,_ in frames]
        if len(times) != 48 or any(abs(b-a-100_000_000)>5_000_000 for a,b in zip(times,times[1:])):
            return path, None
        def images():
            for key, etag in frames:
                data = get(BUCKET + key).content
                if hashlib.md5(data).hexdigest() != etag:
                    raise ValueError("Source frame integrity check failed for "+key)
                yield data
        encode(images(), local(path), fps=10)
        row = dict(path=path, sha256=digest(local(path)), duration=4.8, group="av2-log-"+log,
                   recording_group="Argoverse2-validation-collection", source="Argoverse 2 Sensor",
                   terms="https://www.argoverse.org/av2.html", source_url=BUCKET+camera,
                   source_first_frame_ns=times[0], source_last_frame_ns=times[-1], source_camera="stereo_front_left",
                   source_log=log, source_frame_count=48, frame_step=2, encoded_fps=10,
                   split="publisher", external=True, impact=None, end=None)
        return path, row
    with ThreadPoolExecutor(12) as pool:
        futures = {pool.submit(one,p):p for p in selected}
        for future in as_completed(futures):
            try:
                p,r = future.result()
            except requests.RequestException as exc:
                print("Unavailable camera sequence", futures[future], type(exc).__name__, flush=True)
                continue
            if r and rows.get(p) != r:
                rows[p] = r
                write_json(MANIFEST, rows)
                if len(rows)%10 == 0:
                    print("Collected",len(rows),"routine driving candidates",flush=True)
    print("Argoverse logs with complete media",len(rows),flush=True)


if __name__ == "__main__":
    configure()
    collect()

"""Resumable byte ranges for large public research artifacts."""
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

from .storage import digest, local


def download(url, destination, sha256=None, workers=6):
    target = local(destination)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and sha256 and digest(target)==sha256:
        return target
    with requests.get(url,headers={"Range":"bytes=0-0"},stream=True,timeout=(20,90)) as probe:
        probe.raise_for_status()
        if probe.status_code != 206:
            raise OSError(f"Range downloads unavailable on {probe.url.split('?')[0]}")
        size = int(probe.headers["Content-Range"].split("/")[-1])
    directory = target.with_name(target.name+".chunks")
    directory.mkdir(exist_ok=True)
    chunk_size = 4 * 1024**2
    workers_state = threading.local()

    def part(start):
        end = min(start+chunk_size,size)-1
        path = directory / str(start)
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        for attempt in range(5):
            try:
                if not hasattr(workers_state, "session"):
                    workers_state.session = requests.Session()
                with workers_state.session.get(url,headers={"Range":f"bytes={start}-{end}"},
                                  stream=True,timeout=(30,90)) as r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError("Server returned an unexpected range")
                    tmp = path.with_suffix(".part")
                    with tmp.open("wb") as stream:
                        for chunk in r.iter_content(131072):
                            stream.write(chunk)
                if tmp.stat().st_size != end-start+1:
                    raise OSError("Truncated download")
                tmp.replace(path)
                return path
            except (OSError,requests.RequestException):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(part,range(0,size,chunk_size)))
    tmp = target.with_suffix(".assembling")
    with tmp.open("wb") as output:
        for path in parts:
            output.write(path.read_bytes())
    if tmp.stat().st_size != size or (sha256 and digest(tmp) != sha256):
        raise ValueError(f"Failed verification for {target.name}")
    tmp.replace(target)
    for path in parts:
        path.unlink()
    directory.rmdir()
    return target

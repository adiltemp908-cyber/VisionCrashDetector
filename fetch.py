"""Fetch the CCD video release and pinned research checkpoint into this project."""
import argparse
import hashlib
import io
import random
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from struct import unpack_from
from pathlib import Path

from crashdetector.storage import configure, digest, local

configure()
import requests

FILES = {
    "Crash-1500.txt": "13OgrD0-8cKG0X00MlA6JXr0G_JJmHYXg",
    "Crash-1500.zip": "1fmcwGhr8JT9YfLUrlcvuCZ3ychi2eyFP",
    "Normal.zip": "11ErpWQmmV5au2JOQVxwYl3ebtuugdlan",
}
REPO = "MCG-NJU/videomae-base-finetuned-kinetics"
REV = "488eb9a"


class DriveArchive(io.RawIOBase):
    """Seekable reader for the central directory of the publisher's ZIP file."""
    def __init__(self, drive_id):
        self.params = dict(id=drive_id, export="download", confirm="t")
        self.position = 0
        response = self.request("0-0")
        self.length = int(response.headers["Content-Range"].split("/")[-1])

    def request(self, span):
        for attempt in range(3):
            try:
                r = requests.get("https://drive.usercontent.google.com/download",params=self.params,
                                 headers={"Range":"bytes="+span},timeout=(20,90))
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get("Content-Range","").startswith("bytes "+span+"/"):
                    raise OSError("Drive did not honor the requested byte range")
                return r
            except requests.RequestException:
                if attempt == 2:
                    raise

    def seek(self, offset, whence=0):
        self.position = [0,self.position,self.length][whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.position+size,self.length)
        if end <= self.position:
            return b""
        data = self.request(f"{self.position}-{end-1}").content
        self.position = end
        return data


def annotations():
    dest = local("data/ccd/Crash-1500.txt")
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        return
    response = requests.get("https://drive.usercontent.google.com/download",
                            params={"id":FILES[dest.name],"export":"download","confirm":"t"},timeout=60)
    response.raise_for_status()
    if not response.content.startswith(b"000001,["):
        raise ValueError("Unexpected CCD annotations")
    tmp=dest.with_suffix(".part")
    tmp.write_bytes(response.content)
    tmp.replace(dest)


def pilot(per_class=None, archives=("Crash-1500.zip","Normal.zip")):
    import zlib
    annotations()
    if per_class is not None and not 1 <= per_class <= 1500:
        raise ValueError("Pilot clips per class must be between 1 and 1500")
    directory = local("data/ccd")
    for name in archives:
        reader = DriveArchive(FILES[name])
        with zipfile.ZipFile(reader) as z:
            members = [m for m in z.infolist() if m.filename.lower().endswith(".mp4")
                       and "__MACOSX" not in m.filename]
        chosen = random.Random(42).sample(sorted(members,key=lambda m:m.filename),per_class or len(members))
        folder = directory / Path(name).stem
        folder.mkdir(parents=True, exist_ok=True)
        def one(member):
            path = folder / Path(member.filename).name
            if path.exists() and path.stat().st_size == member.file_size and zlib.crc32(path.read_bytes()) == member.CRC:
                return
            start = member.header_offset
            # A local ZIP header is followed by the variable name, extra field, and payload.
            end = min(reader.length-1,start+30+len(member.filename.encode())+member.compress_size+1024)
            data = reader.request(f"{start}-{end}").content
            if data[:4] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP local header")
            a,b = unpack_from("<HH",data,26)
            offset = 30+a+b
            if len(data) < offset+member.compress_size:
                data = reader.request(f"{start}-{start+offset+member.compress_size-1}").content
            payload = data[offset:offset+member.compress_size]
            if member.compress_type == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(payload,-15)
            if len(payload) != member.file_size or zlib.crc32(payload) != member.CRC:
                raise ValueError(f"Invalid payload: {member.filename}")
            with tempfile.NamedTemporaryFile(dir=folder,delete=False,suffix=".part") as writer:
                writer.write(payload)
            os.replace(writer.name,path)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(one,chosen))
        print("Ready",name,len(chosen),flush=True)


def checkpoint():
    directory = local("models/backbone")
    directory.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{REPO}/tree/{REV}"
    listing = requests.get(url, timeout=30)
    listing.raise_for_status()
    for entry in listing.json():
        name = entry["path"]
        if name not in {"config.json", "model.safetensors", "preprocessor_config.json", "README.md"}:
            continue
        dest = directory / name
        def valid(file):
            if not file.exists() or file.stat().st_size != entry["size"]:
                return False
            if "lfs" in entry:
                return digest(file) == entry["lfs"]["oid"]
            blob = file.read_bytes()
            return hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == entry["oid"]
        if valid(dest):
            continue
        tmp = dest.with_suffix(".part")
        if not valid(tmp):
            offset = tmp.stat().st_size if tmp.exists() and tmp.stat().st_size < entry["size"] else 0
            with tmp.open("ab" if offset else "wb") as output:
                while offset < entry["size"]:
                    end = min(offset+4*1024**2,entry["size"])-1
                    for attempt in range(5):
                        try:
                            response = requests.get(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
                                                    headers={"Range":f"bytes={offset}-{end}"},timeout=(20,90))
                            response.raise_for_status()
                            if len(response.content) != end-offset+1:
                                raise OSError("Unexpected checkpoint range size")
                            break
                        except (requests.RequestException,OSError):
                            if attempt == 4:
                                raise
                    output.write(response.content)
                    output.flush()
                    offset=end+1
        if not valid(tmp):
            raise ValueError(f"Checkpoint verification failed: {name}")
        tmp.replace(dest)
        print("Fetched", name, flush=True)


def regional_model():
    target = local("models/release-7500-regional.pt")
    expected = "cdf456b07e128e22eb8302a7ffb586600113556770c7665a36f18a39432eb05f"
    release = "https://github.com/adiltemp908-cyber/VisionCrashDetector/releases/download/v1.0.0"
    if target.exists() and digest(target) == expected:
        print("Ready", target.name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder, requests.Session() as session:
        assembled = Path(folder) / target.name
        with assembled.open("wb") as output:
            for part in range(1, 13):
                start = output.tell()
                size = min(32 * 1024**2, 371247529 - start)
                for attempt in range(3):
                    output.seek(start)
                    output.truncate()
                    try:
                        with session.get(f"{release}/{target.name}.part{part:02d}",
                                         stream=True, timeout=(20, 120)) as response:
                            response.raise_for_status()
                            for chunk in response.iter_content(1024 * 1024):
                                output.write(chunk)
                        if output.tell() - start != size:
                            raise OSError(f"Incomplete checkpoint part {part}")
                        break
                    except (OSError, requests.RequestException):
                        if attempt == 2:
                            raise
                print(f"Downloaded checkpoint part {part}/12", flush=True)
        if digest(assembled) != expected:
            raise ValueError("Regional checkpoint failed its SHA-256 check")
        assembled.replace(target)
    print("Ready", target.name)


def expansion():
    from crashdetector.transfer import download
    from crashdetector.cycleclips import fetch, recordings, clip_path
    from crashdetector.expansion import VRU_SHA
    base = ("https://huggingface.co/datasets/VRUAccidentAnonymous/VRU-Accident/resolve/"
            "0ac3dbd1adb51749f616fb1f6f2cc80219d2005b/")
    cycle_url = ("https://raw.githubusercontent.com/DeSinister/CycleCrash/"
                 "d32476796ae8c79a70d00841cc2d73da38ca5b5b/dataset.csv")
    annotations = [(base+f"{family}_{kind}.json",f"data/vru/{family}_{kind}.json")
                   for family in ("CAP_DATA","DADA_2000","DoTA","MANUAL_DATA")
                   for kind in ("VQA_annotation","Dense_Caption")]
    for url,name in annotations + [(cycle_url,"data/cyclecrash/dataset.csv")]:
        dest = local(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        r = requests.get(url,timeout=(15,60))
        r.raise_for_status()
        if name.endswith(".csv"):
            if hashlib.sha256(r.content).hexdigest()!="5eecbcbcdde3f560db4e956cd2ee696c3089a60e354e4df2ab89509e485134aa":
                raise ValueError("Unexpected CycleCrash annotations")
        else:
            r.json()
        tmp=dest.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
    download(base+"VRU_videos.zip","data/vru/VRU_videos.zip",VRU_SHA)
    download("https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip",
             "data/jaad/JAAD_clips.zip","1eeb511f74c2002907f06ec9c0a286ef85b7058f232595d4c28106c436d1582d")
    fetch()
    print("Available CycleCrash clips:",sum(clip_path(row).exists() for rows in recordings().values() for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["ccd", "checkpoint", "model", "pilot", "cuda-wheel","expansion"])
    parser.add_argument("--per-class", type=int, default=64)
    args = parser.parse_args()
    if args.source == "cuda-wheel":
        from crashdetector.transfer import download
        download("https://download-r2.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp313-cp313-win_amd64.whl",
                 ".cache/wheels/torch-2.9.1+cu126-cp313-cp313-win_amd64.whl",
                 "625703f377a53e20cade81291ac742f044ea46a1e86a3949069e62e321025ba3")
    elif args.source == "model":
        regional_model()
    elif args.source == "expansion":
        expansion()
    elif args.source == "pilot":
        pilot(args.per_class)
    else:
        (pilot if args.source == "ccd" else checkpoint)()

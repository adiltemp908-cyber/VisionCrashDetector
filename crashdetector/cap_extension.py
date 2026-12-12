"""Recover complete, annotated CAP sequences from verified MM-AU archive parts."""
import argparse
import re
import tarfile
from collections import defaultdict
from contextlib import ExitStack

import av
import cv2
import numpy as np

from .storage import configure, digest, local, read_json, write_json


REV = "540cb1277cb70e91a7022abe852decb3ee9adb0a"
SOURCE = "https://huggingface.co/datasets/JeffreyChou/MM-AU"
FOLDER = "data/mmau"
MANIFEST = FOLDER + "/extension-candidates.json"
FRAME = re.compile(r"CAP-DATA/44-62/(\d+)/(\d{6})/images/(\d+)\.jpg$")
METADATA_SHA = "493f9c95acb6f59f0b9717270707bde405c2d568e56face90395076e1f76dea8"


def fetch(count):
    import requests
    from .transfer import download
    meta = local(FOLDER + "/video_metadata.json")
    meta.parent.mkdir(parents=True, exist_ok=True)
    if not meta.exists() or digest(meta) != METADATA_SHA:
        response = requests.get("https://raw.githubusercontent.com/jeffreychou777/LOTVS-MM-AU/main/video_metadata.json",
                                timeout=90)
        response.raise_for_status()
        tmp = meta.with_suffix(".download")
        tmp.write_bytes(response.content)
        if digest(tmp) != METADATA_SHA:
            raise ValueError("Unexpected publisher metadata")
        tmp.replace(meta)
    endpoint = "https://huggingface.co/api/datasets/JeffreyChou/MM-AU/tree/" + REV + "/CAP-DATA_chunks/44-62"
    response = requests.get(endpoint, timeout=60)
    response.raise_for_status()
    parts = sorted((p for p in response.json() if p["path"].split("/")[-1].startswith("44-62.part_")),
                   key=lambda p:p["path"])
    if not 1 <= count <= len(parts):
        raise ValueError("Invalid number of archive parts")
    write_json(".cache/cap44-parts.json", parts)
    for p in parts[:count]:
        download(SOURCE + "/resolve/" + REV + "/" + p["path"], ".cache/cap44/" + p["path"].split("/")[-1],
                 p["lfs"]["oid"], workers=5)


class Parts:
    def __init__(self, streams):
        self.streams = iter(streams)
        self.current = next(self.streams, None)

    def read(self, size):
        chunks = []
        while size and self.current:
            block = self.current.read(size)
            if not block:
                self.current = next(self.streams, None)
                continue
            chunks.append(block)
            size -= len(block)
        return b"".join(chunks)


def encode(frames, path, fps=25):
    temp = path.with_suffix(".partial.mp4")
    try:
        with av.open(str(temp), "w") as out:
            stream = out.add_stream("libx264", rate=fps)
            stream.options = {"preset": "veryfast", "crf": "23", "threads": "2"}
            for index, data in enumerate(frames):
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Undecodable CAP frame")
                if index == 0:
                    h, w = image.shape[:2]
                    scale = min(1, 640 / w, 360 / h)
                    stream.width = max(2, 2 * round(w * scale / 2))
                    stream.height = max(2, 2 * round(h * scale / 2))
                    stream.pix_fmt = "yuv420p"
                image = cv2.resize(image, (stream.width, stream.height), interpolation=cv2.INTER_AREA)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def extract(count):
    cv2.setNumThreads(1)
    if digest(local(FOLDER + "/video_metadata.json")) != METADATA_SHA:
        raise ValueError("Unexpected CAP metadata hash")
    metadata = defaultdict(list)
    for key, row in read_json(FOLDER + "/video_metadata.json").items():
        metadata[row["video_name"]].append((key, row))
    parts = read_json(".cache/cap44-parts.json")[:count]
    files = [local(".cache/cap44/" + p["path"].split("/")[-1]) for p in parts]
    for path, info in zip(files, parts):
        if digest(path) != info["lfs"]["oid"]:
            raise ValueError("Archive part digest mismatch: " + str(path))
    dest = local(FOLDER + "/clips")
    dest.mkdir(exist_ok=True)
    rows = read_json(MANIFEST) if local(MANIFEST).exists() else {}

    def finish(event, frames):
        if not event:
            return
        matches = [(key, r) for key, r in metadata[event]
                   if int(r["total_frames"]) == len(frames)]
        if len(matches) != 1 or sorted(frames) != list(range(1, len(frames) + 1)):
            return
        key, r = matches[0]
        contact = int(r["t_co"])
        if r["accident occurred"] != "1" or not 1 <= contact <= len(frames):
            return
        path = FOLDER + "/clips/" + key + ".mp4"
        if path in rows and local(path).is_file() and digest(local(path)) == rows[path]["sha256"]:
            return
        encode((frames[n] for n in sorted(frames)), local(path))
        rows[path] = dict(path=path, sha256=digest(local(path)), duration=len(frames)/25,
                          label="crash", involvement="unknown", impact=None, end=None,
                          recording_group="VRU-Accident/CAP_DATA-collection", group="mmau-cap-"+key,
                          source="MM-AU CAP-DATA", terms=SOURCE, split="train", external=False,
                          source_url=SOURCE+"/tree/"+REV+"/CAP-DATA_chunks/44-62",
                          source_sequence=event, metadata_id=key, source_contact_frame=contact,
                          source_frame_count=len(frames), encoded_fps=25, source_fps=None,
                          label_basis="publisher_accident_flag_and_contact_frame", tags=[])
        if len(rows) % 50 == 0:
            write_json(MANIFEST, rows)
            print("Complete CAP clips", len(rows), flush=True)

    event = None
    frames = {}
    with ExitStack() as stack:
        source = Parts([stack.enter_context(p.open("rb")) for p in files])
        try:
            with tarfile.open(mode="r|gz", fileobj=source) as archive:
                for entry in archive:
                    match = FRAME.fullmatch(entry.name)
                    if not match or not entry.isfile():
                        continue
                    category, sequence, number = map(int, match.groups())
                    current = f"{category}_{sequence}"
                    if current != event:
                        finish(event, frames)
                        event, frames = current, {}
                    if number in frames:
                        raise ValueError("Repeated frame in " + current)
                    frames[number] = archive.extractfile(entry).read()
        except (EOFError, tarfile.ReadError) as exc:
            if isinstance(exc, tarfile.ReadError) and "unexpected end of data" not in str(exc):
                raise
        # Only complete, contiguous sequences can pass finish, even at a part boundary.
        finish(event, frames)
    write_json(MANIFEST, rows)
    print("Complete annotated CAP sequences", len(rows), flush=True)


def audit():
    from .expansion import inventory
    from .overlap import audit as match
    from .crowd import group_audit
    from .crowd_next import historical
    from .routine_driving import MANIFEST as ROUTINE
    rows = read_json(MANIFEST)
    rows.update(read_json(ROUTINE))
    cache = ".cache/cap-av2-media.json"
    landmarks = ".cache/cap-av2-landmarks.json"
    previous_edges = []
    if local(landmarks).exists() and local(cache).exists():
        prior = read_json(cache)
        if all(p in rows and rows[p]["sha256"] == r["sha256"] for p,r in prior.items()):
            previous_edges = read_json(landmarks)
    new = inventory(sorted(map(local, rows)), cache)
    for path,r in rows.items():
        actual = new[path]
        if actual["sha256"] != r["sha256"] or abs(actual["duration"]-r["duration"]) > 0.002:
            raise ValueError("Decoded clip differs from its source manifest: " + path)
    old = historical() | read_json(".cache/crowd-02-media.json")
    edges = match(old, new, landmarks)
    if previous_edges:
        edges = sorted({tuple(sorted(pair)) for pair in previous_edges + edges})
        write_json(landmarks,edges)
    groups = {p:dict(upload=r["group"], split=r["split"], label=r.get("label","unscreened"))
              for p,r in rows.items()}
    group_audit(groups, old, new, edges, "data/extension-1000")


if __name__ == "__main__":
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "extract", "audit"))
    parser.add_argument("--parts", type=int, default=3)
    args = parser.parse_args()
    if args.action == "audit":
        audit()
    elif args.action == "fetch":
        fetch(args.parts)
    else:
        extract(args.parts)

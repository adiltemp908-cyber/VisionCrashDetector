"""Local browser workspace for clip-level predictions."""

import io
import json
import logging
import tempfile
import threading
import time
from fractions import Fraction
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av

from .storage import local


STATIC = Path(__file__).with_name("web")
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/style.css": ("style.css", "text/css"),
          "/workspace.js": ("workspace.js", "text/javascript")}
SAMPLES = {
    "intersection": ("City intersection", "-GeZe_4y3zg_00020.mp4"),
    "night": ("Night drive", "-GeZe_4y3zg_00012.mp4"),
    "residential": ("Residential crossing", "-GeZe_4y3zg_00027.mp4"),
}
MAX_BYTES = 100 * 1024 * 1024


def sample_path(key):
    return local("data/crowd/clips") / SAMPLES[key][1]


@lru_cache(maxsize=len(SAMPLES))
def sample_details(key):
    with av.open(str(sample_path(key))) as container:
        stream = container.streams.video[0]
        image = next(container.decode(stream)).to_image()
        image.thumbnail((640, 360))
        poster = io.BytesIO()
        image.save(poster, format="JPEG", quality=86)
        return container.duration / av.time_base, poster.getvalue()


def check_clip(path):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("This file has no video track.")
        stream = container.streams.video[0]
        duration = stream.duration * stream.time_base if stream.duration else None
        if duration is None and container.duration:
            duration = container.duration / av.time_base
        if duration and duration > 60.1:
            raise ValueError("Choose a clip up to 60 seconds long.")
        if not duration:
            # Some camera containers omit duration. Inspect packets without buffering frames.
            first = None
            for packet in container.demux(stream):
                if packet.pts is None:
                    continue
                first = packet.pts if first is None else min(first, packet.pts)
                if (packet.pts - first + (packet.duration or 0)) * stream.time_base > 60.1:
                    raise ValueError("Choose a clip up to 60 seconds long.")


def browser_preview(path, output):
    # Browser codec support varies. Preserve presentation timing in a silent H.264 preview.
    with av.open(str(path)) as source, av.open(str(output), "w") as target:
        video = source.streams.video[0]
        scale = min(1, 1280 / max(video.width, video.height))
        encoded = target.add_stream("libx264", rate=video.average_rate or 30)
        encoded.width = max(2, int(video.width * scale) // 2 * 2)
        encoded.height = max(2, int(video.height * scale) // 2 * 2)
        encoded.pix_fmt = "yuv420p"
        encoded.options = {"preset": "veryfast", "crf": "23"}
        clock = Fraction(1, 90000)
        encoded.codec_context.time_base = clock
        origin = None
        last = -1
        for index, frame in enumerate(source.decode(video)):
            seconds = frame.time if frame.time is not None else index / float(video.average_rate or 30)
            origin = seconds if origin is None else origin
            frame = frame.reformat(width=encoded.width, height=encoded.height, format="yuv420p")
            last = max(last + 1, round((seconds - origin) / clock))
            frame.pts, frame.time_base = last, clock
            target.mux(encoded.encode(frame))
        if last < 0:
            raise ValueError("This clip contains no readable frames.")
        target.mux(encoded.encode())


class Workspace(ThreadingHTTPServer):
    def __init__(self, port, model):
        self.bundle = model
        self.model_name = Path(model).stem
        self.predict_lock = threading.Lock()
        self.loaded = None
        super().__init__(("127.0.0.1", port), Handler)

    def analyze(self, path):
        from .model import load, predict_loaded

        with self.predict_lock:
            started = time.monotonic()
            if self.loaded is None:
                config, windows = load(self.bundle)
                self.loaded = ({key: config[key] for key in ("threshold", "role_threshold") if key in config}, windows)
            config, windows = self.loaded
            result = predict_loaded(path, config, windows)
            return dict(result, threshold=config["threshold"], elapsed=time.monotonic() - started)


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def json(self, value, status=200):
        self.send_bytes(json.dumps(value, allow_nan=False).encode(), "application/json", status)

    def do_GET(self):
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            return self.send_bytes((STATIC / name).read_bytes(), mime)
        if self.path == "/api/workspace":
            samples = []
            for key, (title, filename) in SAMPLES.items():
                if sample_path(key).is_file():
                    try:
                        duration, _ = sample_details(key)
                    except (av.FFmpegError, OSError, IndexError, StopIteration):
                        continue
                    samples.append(dict(key=key, title=title, filename=filename, duration=duration))
            return self.json(dict(model=self.server.model_name, samples=samples))
        parts = self.path.split("/")
        if len(parts) == 4 and parts[1] == "samples" and parts[2] in SAMPLES:
            key = parts[2]
            if sample_path(key).is_file():
                if parts[3] == "clip":
                    return self.send_bytes(sample_path(key).read_bytes(), "video/mp4")
                if parts[3] == "poster":
                    return self.send_bytes(sample_details(key)[1], "image/jpeg")
        self.send_error(404)

    def do_POST(self):
        if self.path not in ("/api/predict", "/api/preview"):
            return self.send_error(404)
        if self.headers.get("X-Clip-Upload") != "1":
            return self.json({"error": "Open the workspace to submit a clip."}, 403)
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BYTES:
            return self.json({"error": "Choose a nonempty video under 100 MB."}, 413)
        try:
            with tempfile.TemporaryDirectory(dir=local(".cache/tmp")) as folder:
                clip = Path(folder) / "upload"
                with clip.open("wb") as stream:
                    remaining = size
                    while remaining:
                        block = self.rfile.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise ValueError("The upload was interrupted.")
                        stream.write(block)
                        remaining -= len(block)
                check_clip(clip)
                if self.path == "/api/preview":
                    output = Path(folder) / "preview.mp4"
                    browser_preview(clip, output)
                    return self.send_bytes(output.read_bytes(), "video/mp4")
                return self.json(self.server.analyze(clip))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except av.FFmpegError:
            return self.json({"error": "The video could not be decoded. Try another clip."}, 422)
        except ValueError as exc:
            return self.json({"error": str(exc)}, 422)
        except Exception:
            logging.exception("Clip processing failed")
            return self.json({"error": "Processing failed. Check the server console for details."}, 500)


def serve(port, model):
    if not local(model).is_file():
        raise FileNotFoundError(f"Model bundle missing: {model}")
    with Workspace(port, model) as server:
        print(f"VisionCrash workspace: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

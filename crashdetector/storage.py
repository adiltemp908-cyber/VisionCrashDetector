import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local(path):
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError(f"Project path escapes {ROOT}: {path}")
    return target


def configure():
    for name, folder in {
        "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "PIP_CACHE_DIR": "pip",
        "TORCH_HOME": "torch", "HF_HOME": "huggingface", "HF_HUB_CACHE": "huggingface/hub",
        "XDG_CACHE_HOME": "xdg", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "matplotlib",
        "NUMBA_CACHE_DIR": "numba", "TORCHINDUCTOR_CACHE_DIR": "inductor",
    }.items():
        target = local(".cache") / folder
        target.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(target)
    tempfile.tempdir = os.environ["TEMP"]
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    target = local(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=target.parent,
                                     delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(target)


def read_json(path):
    return json.loads(local(path).read_text(encoding="utf8"))

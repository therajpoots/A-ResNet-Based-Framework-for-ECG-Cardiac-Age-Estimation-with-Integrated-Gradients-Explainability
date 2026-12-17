"""Fetch the public study resources in resumable, checked ranges."""

import hashlib
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"


def fetch(name, url, size, md5=None, sha256=None):
    ASSETS.mkdir(exist_ok=True)
    target = ASSETS / name
    def valid(path):
        if not path.exists() or path.stat().st_size != size:
            return False
        if md5 or sha256:
            with path.open("rb") as f:
                return hashlib.file_digest(f, "md5" if md5 else "sha256").hexdigest() == (md5 or sha256)
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    if valid(target):
        return target
    for existing in (HERE / name, HERE / "code_age_mirror.zip" if md5 else HERE / name):
        if valid(existing):
            shutil.copyfile(existing, target)
            return target
    parts = ASSETS / (name + ".parts")
    parts.mkdir(exist_ok=True)
    chunk = (4 if size>200_000_000 else 1) * 1024 * 1024
    def get(start):
        end = min(size, start + chunk) - 1
        path = parts / f"{start:09d}"
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}, timeout=(12,45))
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}" or len(r.content) != end-start+1:
                    raise ValueError(f"Unexpected range {r.status_code}, {r.headers.get('Content-Range')}")
                path.write_bytes(r.content)
                return path
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(1+attempt)
    with ThreadPoolExecutor(max_workers=7) as workers:
        ordered = list(workers.map(get, range(0, size, chunk)))
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as out:
        for part in ordered:
            out.write(part.read_bytes())
    assert valid(tmp)
    tmp.replace(target)
    for part in ordered:
        part.unlink()
    parts.rmdir()
    return target


if __name__ == "__main__":
    source = fetch("code_age_weights.zip", "https://zenodo.org/api/records/4892365/files/model.zip/content",
                   63003529, "00aad2c0341942837019086cf5d94cd5")
    with zipfile.ZipFile(source) as z:
        for leaf in ("model.pth", "config.json"):
            entry, = [n for n in z.namelist() if n.split("/")[-1] == leaf and "__MACOSX" not in n]
            (ASSETS / leaf).write_bytes(z.read(entry))
    print("CODE model ready", flush=True)
    fetch("ludb-1.0.1.zip", "https://physionet-open.s3.amazonaws.com/ludb/ludb-1.0.1.zip",14474484)
    print("LUDB archive ready", flush=True)
    fetch("founder.pth","https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth",
          369942585,sha256="ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997")
    fetch("beat_ukb.pth","https://huggingface.co/chiangfish/beat-age/resolve/main/v1_best.pth",
          1664095,sha256="1e69607e062a6e8dd85d808a037ab7dbc556b138cd3d273182a29b858d26821d")
    print("ECGFounder and Beat-Age ready",flush=True)

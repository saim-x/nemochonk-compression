"""Package only locally compiled binaries and their notices, excluding CUDA downloads."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PROGRAMS = ["llama-server", "llama-completion", "llama-bench"]
LIBS = ["ggml", "ggml-base", "ggml-cpu", "llama", "llama-common", "mtmd"]


def package(work, dest):
    revision = json.loads((PROJECT / "configs/source.json").read_text())["runtime"]
    source = work / ("llama.cpp-" + revision)
    build = work / "build"
    files = {f"{name}.dll": build / "bin" / f"{name}.dll" for name in LIBS}
    for name in PROGRAMS:
        for ext in (".exe", "-impl.dll"):
            files[name + ext] = build / "bin" / (name + ext)
    files["LICENSE-llama.cpp"] = source / "LICENSE"
    files["THIRD-PARTY-NOTICES.cpp"] = build / "license.cpp"
    for sub in ("licenses", "vendor"):
        for path in (source / sub).rglob("LICENSE*"):
            if path.is_file():
                files[path.relative_to(source).as_posix()] = path
    dest.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(dest, "w") as z:
        for name, path in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name), path.read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("REVISION"), revision + "\n")
    with dest.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest(), dest.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    package(args.work, args.dest)

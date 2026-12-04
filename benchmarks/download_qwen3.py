from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master"
FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
)


def download(name: str, directory: Path) -> None:
    destination = directory / name
    if destination.exists() and destination.stat().st_size > 0:
        print(f"exists: {name} ({destination.stat().st_size} bytes)", flush=True)
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{BASE}/{name}", timeout=180) as response:
                total = int(response.headers.get("content-length", 0))
                downloaded = 0
                last_report = 0
                with temporary.open("wb") as handle:
                    while True:
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded - last_report >= 64 * 1024**2:
                            print(
                                f"{name}: {downloaded / 1024**2:.0f}/{total / 1024**2:.0f} MiB",
                                flush=True,
                            )
                            last_report = downloaded
            if total and downloaded != total:
                raise IOError(f"short read: {downloaded} != {total}")
            os.replace(temporary, destination)
            print(f"done: {name} ({downloaded} bytes)", flush=True)
            return
        except Exception as exc:
            print(f"retry {attempt + 1}/3 for {name}: {exc}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download {name}")


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "models/Qwen3-0.6B")
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, directory)
    print(directory, flush=True)


if __name__ == "__main__":
    main()

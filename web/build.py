"""Build the browser page: one HTML file with everything in it, ready to copy to any site.

    python web/build.py        writes web/dist/switchcheck.html

Needs Rust's WebAssembly target: rustup target add wasm32-unknown-unknown
"""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
PAGE = HERE / "dist/switchcheck.html"
TARGET = "wasm32-unknown-unknown"


def build_core() -> bytes:
    """Compile the Rust core without the folder names of this machine, since the page is public."""
    cargo_home = os.environ.get("CARGO_HOME", Path.home() / ".cargo")
    flags = [
        "-Ctarget-feature=+simd128",
        f"--remap-path-prefix={cargo_home}=cargo",
        f"--remap-path-prefix={ROOT}=switchcheck",
    ]
    command = ["cargo", "build", "--release", "--locked", "--quiet", "--package=switchcheck-web"]
    command += [f"--target={TARGET}", "--config=profile.release.strip=true"]
    subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)},
        check=True,
    )
    return (ROOT / f"target/{TARGET}/release/switchcheck_web.wasm").read_bytes()


def build() -> Path:
    font = (HERE / "font/Geist-Variable.woff2").read_bytes()
    parts = {
        "font": base64.b64encode(font).decode(),
        "core": base64.b64encode(build_core()).decode(),
        "engine": (HERE / "engine.js").read_text(encoding="utf-8"),
        "page": (HERE / "page.js").read_text(encoding="utf-8"),
        "sample": (ROOT / "tests/data/v1_results.csv").read_text(encoding="utf-8"),
    }
    page = (HERE / "page.html").read_text(encoding="utf-8")
    for name, text in parts.items():
        if "</script" in text.lower():
            raise ValueError(f"{name} would end its script tag early")
        page = page.replace(f"{{{{{name}}}}}", text)
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(page, encoding="utf-8")
    return PAGE


if __name__ == "__main__":
    built = build()
    print(f"{built} ({built.stat().st_size / 1_000:.0f} kB)")

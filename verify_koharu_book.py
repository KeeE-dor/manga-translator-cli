"""Run one real, copied chapter through Koharu. Print only validation metadata."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


def choose_chapter(root):
    candidates = []
    for parent, folders, files in os.walk(root):
        directory = Path(parent)
        folders[:] = [
            n
            for n in folders
            if not n.lower().startswith(
                ("chinese", "manga_translator_work", ".", "roundtrip", "output")
            )
        ]
        pages = sorted(
            directory / n
            for n in files
            if Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if len(pages) >= 6 and len({p.stem for p in pages}) == len(pages):
            candidates.append(pages)
    if not candidates:
        raise RuntimeError("No chapter with at least six image files")
    return min(candidates, key=len)


def main():
    pages = choose_chapter(Path(r"D:\manga\Normal"))
    work = Path(tempfile.mkdtemp(prefix="koharu-book-"))
    print("Test copy:", work, "pages:", len(pages), flush=True)
    for page in pages:
        shutil.copyfile(page, work / page.name)
    out = work / "Chinese"
    command = [
        "manga-translator-cli",
        "--json",
        "pipeline",
        "run",
        str(work),
        "--engine",
        "koharu",
        "--via",
        "cdp",
        "--cdp-site",
        "gemini",
        "--koharu-mode",
        "external",
        "--batch-pages",
        "5",
        "--preset",
        "chinese_png",
        "--output-dir",
        str(out),
    ]
    repo = Path(__file__).resolve().parent
    env = {**os.environ, "PYTHONUTF8": "1"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo / "agent-harness"), str(repo / "koharu-harness"), str(repo)]
    )
    command[:1] = [
        sys.executable,
        "-c",
        "from cli_anything.manga_translator.cli import cli; cli()",
    ]
    result = subprocess.run(command, cwd=repo, capture_output=True, env=env)
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(
            f"CLI did not return JSON (exit {result.returncode})"
        ) from None
    if result.returncode or not payload.get("ok"):
        known = (
            "Missing or non-finite Koharu text bounds",
            "Invalid Koharu text bounds",
            "bind denied",
            "Login required",
            "Timed out",
            "connection refused",
        )
        reason = next(
            (s for s in known if s.lower() in str(payload).lower()), "no known cause"
        )
        raise RuntimeError(
            f"Pipeline failed: {payload.get('error', result.returncode)} ({reason})"
        )
    validate(payload["stages"], pages, out)


def validate(stages, pages, out):
    stats = stages["translate_cdp"]
    batches = stats["initial_batches"]
    indices = [idx for batch in batches for idx in batch]
    sizes = [len(batch) for batch in batches]
    if (
        len(indices) < 6
        or len(set(indices)) != len(indices)
        or len(indices) != stats["pages"]
        or stats["requests"] < len(batches)
        or sizes != [min(5, len(indices) - i) for i in range(0, len(indices), 5)]
    ):
        raise RuntimeError(f"Five-page batching not demonstrated: {sizes}")
    applied = stages["apply"]["applied_regions"]
    if not applied or applied != stages["export_manifest"]["total_candidates"]:
        raise RuntimeError("Incomplete text write-back")
    if stages["render"]["processed"] != len(pages) or stages["render"]["failed"]:
        raise RuntimeError("Incomplete render stage")
    rendered = list(out.glob("*.png"))
    if {p.stem for p in rendered} != {p.stem for p in pages} or len(rendered) != len(
        pages
    ):
        raise RuntimeError(
            f"Rendered {len(rendered)} of {len(pages)} pages; verify output names"
        )
    for png in rendered:
        with Image.open(png) as im:
            im.load()
    print(
        "PASS",
        len(pages),
        "pages,",
        applied,
        "applied regions, batches",
        sizes,
        "requests",
        stats["requests"],
        "retries",
        stats["retries"],
    )


if __name__ == "__main__":
    main()

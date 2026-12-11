#!/usr/bin/env python3
"""Download all PDFs from a public Google Drive folder into a local directory.

Features:
- Lists all files (including >50 items and nested subfolders) via gdown.
- Filters for `.pdf` files by default (configurable with `--all-files`).
- Skips already-downloaded valid non-empty files (`--force` to re-download).
- Downloads concurrently with per-file retries and exponential backoff.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import gdown

DEFAULT_FOLDER_URL = "https://drive.google.com/drive/folders/1kSzYexS9jqC5pnVxPOFYOYy3laDloeu0"


def _is_valid_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f:
        return f.read(4) == b"%PDF"


def _download_one(
    file_id: str,
    dest_path: Path,
    retries: int,
    force: bool,
    only_pdfs: bool,
    timeout: tuple[float, float] = (15.0, 45.0),
) -> tuple[str, str]:
    """Download a single Google Drive file with retries. Returns (rel_name, status)."""
    if not force and dest_path.exists() and dest_path.stat().st_size > 0:
        if not only_pdfs or _is_valid_pdf(dest_path):
            return dest_path.name, "skipped"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            out = gdown.download(
                id=file_id,
                output=str(tmp_path),
                quiet=True,
                use_cookies=False,
                timeout=timeout,
            )
            if out and tmp_path.exists() and tmp_path.stat().st_size > 0:
                if only_pdfs and not _is_valid_pdf(tmp_path):
                    raise RuntimeError("Downloaded file is not a valid PDF (possible Drive rate limit)")
                tmp_path.replace(dest_path)
                return dest_path.name, "downloaded"
            raise RuntimeError("Empty or missing output from gdown.download")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 30))

    return dest_path.name, f"failed: {last_err}"


def download_folder_pdfs(
    folder_url: str,
    output_dir: Path,
    workers: int = 2,
    retries: int = 4,
    only_pdfs: bool = True,
    force: bool = False,
) -> dict[str, int]:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching file list from: {folder_url}")
    entries = gdown.download_folder(
        url=folder_url, skip_download=True, quiet=True, timeout=(15.0, 45.0)
    )
    if not entries:
        print("No files found in the Google Drive folder.")
        return {"total": 0, "downloaded": 0, "skipped": 0, "failed": 0}

    targets = [
        e
        for e in entries
        if not only_pdfs or e.path.lower().endswith(".pdf")
    ]
    print(f"Found {len(targets)} matching files (out of {len(entries)} entries). Downloading to: {output_dir}")

    counts = {"total": len(targets), "downloaded": 0, "skipped": 0, "failed": 0}
    failed_items: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(
                _download_one,
                entry.id,
                output_dir / entry.path,
                retries,
                force,
                only_pdfs,
            ): entry.path
            for entry in targets
        }
        done = 0
        for fut in as_completed(futures):
            done += 1
            name, status = fut.result()
            if status == "downloaded":
                counts["downloaded"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
            else:
                counts["failed"] += 1
                failed_items.append((name, status))

            if done % 10 == 0 or done == len(targets):
                print(
                    f"Progress: {done}/{len(targets)} "
                    f"(downloaded={counts['downloaded']}, skipped={counts['skipped']}, failed={counts['failed']})"
                )

    if failed_items:
        print("Failed files:")
        for name, err in failed_items[:20]:
            print(f"  {name}: {err}")

    print(f"Finished in {time.time() - t0:.1f}s")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download all PDFs from a public Google Drive folder into a local folder."
    )
    parser.add_argument(
        "folder_url",
        nargs="?",
        default=DEFAULT_FOLDER_URL,
        help="Google Drive folder URL",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="/Users/tusharrohilla/Desktop/translator/Voter List 53-SAS Nagar (Total)",
        help="Destination directory for downloaded PDFs",
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel download threads (default: 2)")
    parser.add_argument("--retries", type=int, default=4, help="Retries per file (default: 4)")
    parser.add_argument("--all-files", action="store_true", help="Download all file types, not only PDFs")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    download_folder_pdfs(
        folder_url=args.folder_url,
        output_dir=out_dir,
        workers=args.workers,
        retries=args.retries,
        only_pdfs=not args.all_files,
        force=args.force,
    )


if __name__ == "__main__":
    main()

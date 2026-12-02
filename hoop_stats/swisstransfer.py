"""
SwissTransfer Link Resolver & Resumable Cache Downloader
========================================================
Resolves SwissTransfer share links (https://www.swisstransfer.com/dl/<id>)
into presigned S3 video streaming URLs and optionally caches the video locally
so long evaluations do not hit presigned token expiry or slow HTTPS seeking.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Optional, Tuple


VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _select_primary_video_file(files: list[dict]) -> dict:
    """Selects the largest video file in a transfer, falling back to files[0]."""
    video_files = []
    for item in files:
        name = str(item.get("path") or item.get("name") or "")
        mime = str(item.get("mime_type") or "").lower()
        if mime.startswith("video/") or Path(name).suffix.lower() in VIDEO_EXTENSIONS:
            video_files.append(item)
    if video_files:
        return max(video_files, key=lambda item: int(item.get("size", 0) or 0))
    return files[0]


def _safe_cache_filename(link_id: str, filename: str) -> str:
    raw_name = Path(filename or "video.mp4").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem).strip("._") or "video"
    ext = Path(raw_name).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        ext = ".mp4"
    return f"{link_id}_{stem}{ext}"


def resolve_swisstransfer_url(url: str, timeout: int = 10) -> Tuple[Optional[str], Optional[dict]]:
    """
    Extracts the direct presigned download/streaming URL from a SwissTransfer link.

    Args:
        url: Full SwissTransfer share link (e.g. 'https://www.swisstransfer.com/dl/01a1dbe6-1d8b-73f7-a03c-05fe50a667e3')
        timeout: HTTP request timeout in seconds

    Returns:
        (direct_stream_url, metadata_dict) or (None, None) if resolution fails.
    """
    match = re.search(r"/dl/([0-9a-fA-F-]+)", url or "")
    if not match:
        return None, None
    link_id = match.group(1)

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("utf-8")

        script_match = re.search(
            r'<script data-page="app" type="application/json">(.*?)</script>',
            html,
            re.DOTALL,
        )
        if not script_match:
            return None, None

        page_data = json.loads(script_match.group(1))
        props = page_data.get("props", {})
        transfer = props.get("transfer", {})
        files = transfer.get("files", [])
        if not files:
            return None, None

        primary_file = _select_primary_video_file(files)
        file_id = primary_file.get("id")
        file_name = primary_file.get("path") or primary_file.get("name")
        file_size = int(primary_file.get("size", 0) or 0)

        api_url = f"https://www.swisstransfer.com/api/1/links/{link_id}/files/{file_id}"
        api_headers = {
            "User-Agent": headers["User-Agent"],
            "Accept": "application/json",
        }
        api_req = urllib.request.Request(api_url, headers=api_headers)
        with urllib.request.urlopen(api_req, timeout=timeout) as api_resp:
            api_data = json.loads(api_resp.read().decode("utf-8"))

        stream_url = api_data.get("data", {}).get("url")
        metadata = {
            "link_id": link_id,
            "transfer_id": transfer.get("id"),
            "file_id": file_id,
            "filename": file_name,
            "size_bytes": file_size,
            "size_gb": round(file_size / (1024 ** 3), 2),
            "mime_type": primary_file.get("mime_type"),
            "expires_at": transfer.get("expires_at"),
        }
        return stream_url, metadata

    except Exception as exc:
        print(f"[SwissTransferResolver] Error resolving URL {url}: {exc}")
        return None, None


def _supports_http_ranges(stream_url: str, timeout: int = 15) -> bool:
    req = urllib.request.Request(
        stream_url,
        headers={"User-Agent": DEFAULT_USER_AGENT, "Range": "bytes=0-0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 206
    except Exception:
        return False


def download_swisstransfer_video(
    url: str,
    cache_dir: str = "uploads/swisstransfer_cache",
    max_workers: int = 4,
    chunk_size_mb: int = 16,
    timeout: int = 60,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Optional[str], Optional[dict]]:
    """
    Resolves and caches a SwissTransfer video locally (multi-stream ranged download
    when supported) so long-running evaluations never suffer S3 URL expiration or
    slow HTTPS frame seeking.

    Returns:
        (local_file_path, metadata_dict) or (None, None) on failure.
    """
    stream_url, meta = resolve_swisstransfer_url(url, timeout=min(timeout, 20))
    if not stream_url or not meta:
        match = re.search(r"swisstransfer\.com/dl/([a-zA-Z0-9-]+)", url or "")
        if match:
            link_id = match.group(1)
            cache_root = Path(cache_dir)
            if cache_root.exists():
                for candidate in sorted(cache_root.glob(f"{link_id}_*")):
                    if (
                        candidate.is_file()
                        and candidate.suffix.lower() in VIDEO_EXTENSIONS
                        and candidate.stat().st_size > 0
                    ):
                        size_bytes = candidate.stat().st_size
                        return str(candidate), {
                            "link_id": link_id,
                            "filename": candidate.name,
                            "size_bytes": size_bytes,
                            "size_gb": round(size_bytes / (1024**3), 2),
                            "cached": True,
                        }
        return None, None

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    target_path = cache_root / _safe_cache_filename(meta["link_id"], meta.get("filename"))
    total_bytes = int(meta.get("size_bytes", 0) or 0)

    if target_path.exists():
        existing_size = target_path.stat().st_size
        if total_bytes > 0 and existing_size == total_bytes:
            return str(target_path), {**meta, "cached": True}
        if total_bytes == 0 and existing_size > 0:
            return str(target_path), {**meta, "cached": True}

    part_path = target_path.with_suffix(target_path.suffix + ".part")
    use_ranged = total_bytes > 8 * 1024 * 1024 and max_workers > 1 and _supports_http_ranges(stream_url)

    try:
        if use_ranged:
            _download_ranged(
                share_url=url,
                stream_url=stream_url,
                part_path=part_path,
                total_bytes=total_bytes,
                max_workers=max_workers,
                chunk_bytes=max(1, chunk_size_mb) * 1024 * 1024,
                timeout=timeout,
                progress_callback=progress_callback,
            )
        else:
            _download_sequential(
                stream_url=stream_url,
                part_path=part_path,
                total_bytes=total_bytes,
                timeout=timeout,
                progress_callback=progress_callback,
            )

        if total_bytes > 0 and part_path.stat().st_size != total_bytes:
            raise IOError(
                f"Incomplete SwissTransfer download: expected {total_bytes} bytes, got {part_path.stat().st_size}"
            )
        os.replace(part_path, target_path)
        return str(target_path), meta
    except Exception as exc:
        print(f"[SwissTransferDownloader] Error downloading {url}: {exc}")
        return None, meta


def _download_sequential(
    stream_url: str,
    part_path: Path,
    total_bytes: int,
    timeout: int,
    progress_callback: Optional[Callable[[int, int], None]],
) -> None:
    req = urllib.request.Request(stream_url, headers={"User-Agent": DEFAULT_USER_AGENT})
    downloaded = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, part_path.open("wb") as out:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
            downloaded += len(buf)
            if progress_callback:
                progress_callback(downloaded, total_bytes)


def _download_ranged(
    share_url: str,
    stream_url: str,
    part_path: Path,
    total_bytes: int,
    max_workers: int,
    chunk_bytes: int,
    timeout: int,
    progress_callback: Optional[Callable[[int, int], None]],
) -> None:
    ranges = []
    offset = 0
    while offset < total_bytes:
        end = min(total_bytes - 1, offset + chunk_bytes - 1)
        ranges.append((offset, end))
        offset = end + 1

    # Pre-allocate file size so workers can write to disjoint offsets safely.
    with part_path.open("wb") as fp:
        fp.truncate(total_bytes)

    url_lock = threading.Lock()
    file_lock = threading.Lock()
    active_url = [stream_url]
    progress_lock = threading.Lock()
    downloaded_bytes = [0]

    def get_url(refresh: bool = False) -> str:
        with url_lock:
            if refresh:
                new_url, _ = resolve_swisstransfer_url(share_url, timeout=20)
                if new_url:
                    active_url[0] = new_url
            return active_url[0]

    def fetch_range(start: int, end: int) -> None:
        expected = end - start + 1
        last_err = None
        for attempt in range(4):
            current_url = get_url(refresh=(attempt > 0))
            req = urllib.request.Request(
                current_url,
                headers={"User-Agent": DEFAULT_USER_AGENT, "Range": f"bytes={start}-{end}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if resp.status not in (200, 206):
                        raise IOError(f"Unexpected HTTP status {resp.status}")
                    buf = resp.read()
                if len(buf) != expected:
                    raise IOError(f"Short range read {len(buf)} != {expected}")
                with file_lock:
                    with part_path.open("r+b") as fp:
                        fp.seek(start)
                        fp.write(buf)
                with progress_lock:
                    downloaded_bytes[0] += expected
                    if progress_callback:
                        progress_callback(downloaded_bytes[0], total_bytes)
                return
            except Exception as exc:
                last_err = exc
                time.sleep(min(2.0, 0.5 * (attempt + 1)))
        raise IOError(f"Failed range {start}-{end}: {last_err}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(fetch_range, start, end) for start, end in ranges]
        for fut in as_completed(futures):
            fut.result()

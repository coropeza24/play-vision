"""Fetch a video from a link so it can be analyzed like an uploaded file.

Supported:
  * Direct links to a video file (.mp4 / .mov / .avi / .mkv / .m4v / .webm)
  * Dropbox share links (converted to direct download)
  * Google Drive "anyone with the link" file links
  * Any other URL that serves a video file (checked by content type)

  * Video platform links (YouTube, X/Twitter, Instagram, TikTok, Vimeo, ...)
    via yt-dlp. Only analyze videos you have the right to use, and don't
    repost broadcast footage.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlparse, urlunparse

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
PLATFORM_HOSTS = ("youtube.com", "youtu.be", "tiktok.com", "instagram.com", "x.com", "twitter.com",
                  "facebook.com", "fb.watch", "vimeo.com", "twitch.tv", "streamable.com", "nfl.com", "reddit.com",
                  "v.redd.it")
MB = 1024 * 1024


class SourceError(Exception):
    """Raised with a message that is safe to show to the user."""


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def link_key(url: str) -> str:
    """Stable key for a link (YouTube ids normalized so watch?v=, youtu.be and shorts match)."""
    u = urlparse(url.strip())
    host = (u.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        return "yt:" + u.path.strip("/").split("/")[0]
    if host.endswith("youtube.com"):
        q = parse_qs(u.query)
        if "v" in q:
            return "yt:" + q["v"][0]
        m = re.search(r"/(?:shorts|embed|live)/([A-Za-z0-9_-]{6,})", u.path)
        if m:
            return "yt:" + m.group(1)
    return f"{host}{u.path}?{u.query}"


def _index_path(dest_dir: Path) -> Path:
    return Path(dest_dir) / "_links.json"


def cached_download(url: str, dest_dir: str | Path) -> Path | None:
    import json
    idx = _index_path(Path(dest_dir))
    try:
        data = json.loads(idx.read_text())
    except Exception:
        return None
    name = data.get(link_key(url))
    p = Path(dest_dir) / name if name else None
    return p if p and p.exists() and p.stat().st_size > 0 else None


def remember_download(url: str, path: Path):
    import json
    idx = _index_path(path.parent)
    try:
        data = json.loads(idx.read_text())
    except Exception:
        data = {}
    data[link_key(url)] = path.name
    idx.write_text(json.dumps(data, indent=1))


def is_platform(url: str) -> bool:
    host = _host(url)
    return any(host == h or host.endswith("." + h) for h in PLATFORM_HOSTS)


def normalize_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        raise SourceError("Paste a full link that starts with http:// or https://.")
    host = _host(url)
    p = urlparse(url)
    # Dropbox: force direct download
    if host.endswith("dropbox.com"):
        q = parse_qs(p.query)
        q["dl"] = ["1"]
        return urlunparse(p._replace(query=urlencode(q, doseq=True)))
    # Google Drive: /file/d/<id>/view  or  open?id=<id>  or  uc?id=<id>
    if host in ("drive.google.com", "docs.google.com"):
        m = re.search(r"/d/([A-Za-z0-9_-]{10,})", p.path)
        fid = m.group(1) if m else parse_qs(p.query).get("id", [None])[0]
        if not fid:
            raise SourceError("That Google Drive link doesn't point to a single file.")
        return f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    return url


def _filename(url: str, headers) -> str:
    cd = headers.get("content-disposition", "")
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, re.I)
    name = unquote(m.group(1)) if m else unquote(Path(urlparse(url).path).name)
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip() or "clip.mp4"
    if Path(name).suffix.lower() not in VIDEO_EXTS:
        name += ".mp4"
    return name


def fetch_video(url: str, dest_dir: str | Path, max_mb: int = 500, timeout: int = 30,
                progress=None) -> Path:
    """Download the video at `url` into dest_dir and return its path.

    progress(downloaded_bytes, total_bytes_or_None) is called while downloading.
    """
    import requests

    url = url.strip()
    hit = cached_download(url, dest_dir) if re.match(r"^https?://", url, re.I) else None
    if hit is not None:
        return hit                      # downloaded before: reuse it, no network needed
    if re.match(r"^https?://", url, re.I) and is_platform(url):
        out = fetch_platform(url, dest_dir, max_mb=max_mb, progress=progress)
        remember_download(url, out)
        return out
    direct = normalize_url(url)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(direct, stream=True, timeout=timeout, allow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0 (NFL Play Vision)"})
    except requests.RequestException as e:
        raise SourceError(f"Couldn't reach that link ({e.__class__.__name__}).") from e
    if r.status_code in (401, 403):
        raise SourceError("That link needs a login or isn't shared publicly. Set sharing to "
                          "'anyone with the link' or download the file and upload it.")
    if r.status_code >= 400:
        raise SourceError(f"The link returned an error ({r.status_code}).")
    ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
    suffix = Path(urlparse(r.url).path).suffix.lower()
    if ctype.startswith("text/html"):
        raise SourceError("That link opens a web page, not a video file. Use the file's direct "
                          "download link (it usually ends in .mp4).")
    if not (ctype.startswith("video/") or ctype in ("application/octet-stream", "binary/octet-stream",
                                                    "application/x-download") or suffix in VIDEO_EXTS):
        raise SourceError(f"That link doesn't serve a video (it served '{ctype or 'unknown'}').")
    total = int(r.headers.get("content-length") or 0) or None
    limit = max_mb * 1024 * 1024
    if total and total > limit:
        raise SourceError(f"That video is {total / 1e6:.0f} MB; the limit is {max_mb} MB. Trim it to the plays you need.")

    out = dest_dir / f"{uuid.uuid4().hex[:8]}_{_filename(r.url, r.headers)}"
    done = 0
    with open(out, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if not chunk:
                continue
            done += len(chunk)
            if done > limit:
                f.close()
                out.unlink(missing_ok=True)
                raise SourceError(f"That video is over the {max_mb} MB limit. Trim it to the plays you need.")
            f.write(chunk)
            if progress:
                progress(done, total)

    cap = cv2.VideoCapture(str(out))
    ok, _ = cap.read()
    cap.release()
    if not ok:
        out.unlink(missing_ok=True)
        raise SourceError("Downloaded the file, but it isn't a video OpenCV can read. Try an .mp4.")
    remember_download(url, out)
    return out


def _download_minute_cap() -> int:
    """Longest video a link may download. Follows PV_MAX_CLIP_MINUTES (people can still trim after
    downloading, so allow some headroom); 90 minutes when no limit is set."""
    import os
    try:
        lim = float(os.environ.get("PV_MAX_CLIP_MINUTES", "0"))
    except ValueError:
        lim = 0
    return int(max(30, lim * 2)) if lim > 0 else 90


def fetch_platform(url: str, dest_dir: str | Path, max_mb: int = 500, max_minutes: int | None = None,
                   progress=None) -> Path:
    """Download a YouTube / X / Instagram / Vimeo ... video with yt-dlp (video track only, H.264 mp4
    preferred so OpenCV and browsers can read it, no ffmpeg needed)."""
    try:
        import yt_dlp
    except ImportError as e:
        raise SourceError("YouTube and social links need the yt-dlp package. Close the Terminal window and "
                          "double-click setup_and_run.command to install it.") from e

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    if max_minutes is None:
        max_minutes = _download_minute_cap()

    def hook(d):
        if progress and d.get("status") == "downloading":
            progress(d.get("downloaded_bytes") or 0, d.get("total_bytes") or d.get("total_bytes_estimate"))

    opts = {
        "format": ("bv*[ext=mp4][vcodec^=avc1][height<=1080]/bv*[ext=mp4][height<=1080]/"
                   "b[ext=mp4][height<=1080]/bv*[height<=1080]/b"),
        "outtmpl": str(dest_dir / f"{uid}_%(title).60s.%(ext)s"),
        "restrictfilenames": True, "noplaylist": True, "quiet": True, "no_warnings": True,
        "noprogress": True, "max_filesize": max_mb * MB, "progress_hooks": [hook],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info.get("_type") == "playlist":
                raise SourceError("That's a playlist. Paste the link to a single video.")
            dur = info.get("duration") or 0
            if dur > max_minutes * 60:
                raise SourceError(f"That video is {dur / 60:.0f} minutes long; the limit is {max_minutes}. "
                                  "Use a shorter highlight clip.")
            if info.get("is_live"):
                raise SourceError("Live streams can't be analyzed. Wait until it's a regular video.")
            info = ydl.process_ie_result(info, download=True)
            reqs = info.get("requested_downloads") or []
            path = Path(reqs[0]["filepath"]) if reqs and reqs[0].get("filepath") else Path(ydl.prepare_filename(info))
    except SourceError:
        raise
    except Exception as e:  # yt_dlp.utils.DownloadError and friends
        for part in dest_dir.glob(f"{uid}_*"):
            part.unlink(missing_ok=True)
        msg = re.sub(r"\x1b\[[0-9;]*m|\[[0-9;]*m", "", str(e)).replace("ERROR:", "").strip()
        msg = (msg.splitlines() or [""])[0][:220]
        low = msg.lower()
        if "max_filesize" in low or "larger than" in low:
            raise SourceError(f"That video is over the {max_mb} MB limit. Use a shorter clip.") from e
        if "403" in low or "sign in to confirm" in low or "not a bot" in low or "forbidden" in low:
            import os
            if os.environ.get("PV_HOSTED") == "1":
                raise SourceError("This site doesn't allow downloads to the online version of Play Vision. Download "
                                  "the clip yourself and use Upload file, or share it from Google Drive.") from e
            raise SourceError("YouTube refused this download right now (it blocks repeated automated downloads). "
                              "Links you've already downloaded once are reused automatically. Otherwise wait a "
                              "while and try again, or upload the clip as a file.") from e
        if "private" in low or "unavailable" in low or "removed" in low:
            raise SourceError("That video is private, removed, or not available in your region.") from e
        raise SourceError(f"Couldn't get that video ({msg}). If links from this site worked before, the "
                          "downloader may need an update: rerun setup_and_run.command.") from e

    if not path.exists():
        raise SourceError("The download finished but the file wasn't saved. Try again.")
    try:
        import json
        meta = {k: info.get(k) for k in ("title", "description", "uploader", "upload_date", "webpage_url")}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    except Exception:
        pass
    cap = cv2.VideoCapture(str(path))
    ok, _ = cap.read()
    cap.release()
    if not ok:
        path.unlink(missing_ok=True)
        raise SourceError("Got the video, but its format can't be read. Try a different link or upload the file.")
    return path


def parse_time(text: str) -> float | None:
    """'1:23', '83', '1:02:03' or '' -> seconds (None when blank)."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        parts = [float(x) for x in text.split(":")]
    except ValueError as e:
        raise SourceError(f"Couldn't read the time '{text}'. Use m:ss, like 1:23.") from e
    secs = 0.0
    for x in parts:
        secs = secs * 60 + x
    return secs


def trim_video(src: str | Path, start_s: float | None, end_s: float | None) -> Path:
    """Cut [start_s, end_s] out of a video (OpenCV only). Returns a new file next to src."""
    from .pipeline import open_writer

    if start_s is None and end_s is None:
        return Path(src)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    dur = n / fps if n else None
    start = max(0.0, start_s or 0.0)
    end = end_s if end_s is not None else (dur or 1e9)
    if dur is not None and start >= dur:
        cap.release()
        raise SourceError(f"The start time is past the end of the video ({dur:.0f}s long).")
    if end <= start:
        cap.release()
        raise SourceError("The end time has to be after the start time.")
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = Path(src).with_name(Path(src).stem + f"_trim_{int(start)}-{int(min(end, 99999))}.mp4")
    writer = open_writer(str(out), fps, (w, h))
    written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > end:
            break
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()
    if written == 0:
        out.unlink(missing_ok=True)
        raise SourceError("No frames in that time range.")
    return out


def video_meta_text(path: str | Path) -> str:
    """Title + description saved next to a downloaded video, plus its file name."""
    import json
    p = Path(path)
    txt = p.stem
    try:
        meta = json.loads(p.with_suffix(".json").read_text())
        txt = " ".join(str(meta.get(k) or "") for k in ("title", "description")) + " " + txt
    except Exception:
        pass
    return txt

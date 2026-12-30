from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.rag import build_vector_store
from app.web_search import DEFAULT_COLLEGE_WEBSITE_URL, sync_website_to_knowledge_base

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNC_STATUS_PATH = PROJECT_ROOT / "vectorstore" / "sync_status.json"

_SCHEDULER_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()
_SCHEDULER_THREAD: threading.Thread | None = None
_CURRENT_INTERVAL_HOURS: float | None = None


def _write_sync_status(payload: dict[str, Any]) -> None:
    SYNC_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SYNC_STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def get_sync_status() -> dict[str, Any]:
    """Read the last recorded periodic website sync status."""
    running = _SCHEDULER_THREAD is not None and _SCHEDULER_THREAD.is_alive()
    base: dict[str, Any] = {
        "running": running,
        "interval_hours": _CURRENT_INTERVAL_HOURS,
        "last_run_utc": None,
        "last_ok": None,
        "pages_synced": 0,
        "error": None,
        "website_url": DEFAULT_COLLEGE_WEBSITE_URL,
    }
    if SYNC_STATUS_PATH.exists():
        try:
            saved = json.loads(SYNC_STATUS_PATH.read_text(encoding="utf-8"))
            base.update(saved)
            base["running"] = running
            if running:
                base["interval_hours"] = _CURRENT_INTERVAL_HOURS
        except Exception:
            pass
    return base


def run_sync_once(*, website_url: str | None = None, max_pages: int = 8) -> dict[str, Any]:
    """Sync live SVEC website pages into data/ and rebuild the SQLite vector store."""
    target_url = (website_url or DEFAULT_COLLEGE_WEBSITE_URL).strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        saved_path, meta = sync_website_to_knowledge_base(
            base_url=target_url,
            max_pages=max_pages,
        )
        vs = build_vector_store(force_rebuild=True)
        payload = {
            "last_run_utc": now_iso,
            "last_ok": True,
            "website_url": target_url,
            "saved_file": saved_path.name,
            "pages_synced": len(meta),
            "indexed_chunks": vs.count(),
            "error": None,
        }
    except Exception as exc:
        payload = {
            "last_run_utc": now_iso,
            "last_ok": False,
            "website_url": target_url,
            "saved_file": None,
            "pages_synced": 0,
            "error": str(exc),
        }
    _write_sync_status(payload)
    return payload


def _scheduler_loop(interval_hours: float, website_url: str | None, max_pages: int) -> None:
    wait_seconds = max(60.0, interval_hours * 3600.0)
    while not _STOP_EVENT.is_set():
        run_sync_once(website_url=website_url, max_pages=max_pages)
        if _STOP_EVENT.wait(timeout=wait_seconds):
            break


def start_periodic_website_sync(
    *,
    interval_hours: float = 6.0,
    website_url: str | None = None,
    max_pages: int = 8,
    run_immediately: bool = False,
) -> bool:
    """Start a single background daemon thread that refreshes campus notices periodically."""
    global _SCHEDULER_THREAD, _CURRENT_INTERVAL_HOURS
    with _SCHEDULER_LOCK:
        if _SCHEDULER_THREAD is not None and _SCHEDULER_THREAD.is_alive():
            return False
        _STOP_EVENT.clear()
        _CURRENT_INTERVAL_HOURS = interval_hours
        if run_immediately:
            _SCHEDULER_THREAD = threading.Thread(
                target=_scheduler_loop,
                args=(interval_hours, website_url, max_pages),
                name="svec-website-sync",
                daemon=True,
            )
        else:
            def _delayed_loop() -> None:
                wait_seconds = max(60.0, interval_hours * 3600.0)
                if not _STOP_EVENT.wait(timeout=wait_seconds):
                    _scheduler_loop(interval_hours, website_url, max_pages)

            _SCHEDULER_THREAD = threading.Thread(
                target=_delayed_loop,
                name="svec-website-sync",
                daemon=True,
            )
        _SCHEDULER_THREAD.start()
        return True


def stop_periodic_website_sync() -> None:
    """Stop the background website sync daemon cleanly."""
    global _SCHEDULER_THREAD, _CURRENT_INTERVAL_HOURS
    with _SCHEDULER_LOCK:
        _STOP_EVENT.set()
        _SCHEDULER_THREAD = None
        _CURRENT_INTERVAL_HOURS = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Periodically sync https://srivasaviengg.ac.in/ into the SVEC Knowledge Base."
    )
    parser.add_argument("--once", action="store_true", help="Run a single sync immediately and exit.")
    parser.add_argument(
        "--interval-hours",
        type=float,
        default=6.0,
        help="Hours between periodic refreshes (default: 6.0).",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_COLLEGE_WEBSITE_URL,
        help="College website root URL.",
    )
    parser.add_argument("--max-pages", type=int, default=8, help="Max subpages to snapshot.")
    args = parser.parse_args()

    if args.once:
        result = run_sync_once(website_url=args.url, max_pages=args.max_pages)
        print(json.dumps(result, indent=2))
        return

    print(f"Starting periodic SVEC website sync every {args.interval_hours}h from {args.url}. Press Ctrl+C to stop.")
    try:
        while True:
            result = run_sync_once(website_url=args.url, max_pages=args.max_pages)
            print(json.dumps(result))
            time.sleep(max(60.0, args.interval_hours * 3600.0))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

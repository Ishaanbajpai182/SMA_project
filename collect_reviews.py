"""Collect English Stardew Valley reviews from Steam.

Primary attempt: parse the public Steam Community reviews HTML with BeautifulSoup.
Fallback: Steam's public appreviews JSON endpoint, because Steam frequently renders
review cards dynamically and may not include them in the initial HTML response.
Respect Steam rate limits; this script waits between requests and stores provenance.
"""
from __future__ import annotations
import argparse, json, time, re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
import requests
from bs4 import BeautifulSoup

APP_ID = 413150
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "data" / "raw" / "stardew_valley_reviews.csv"
META = BASE / "data" / "raw" / "collection_metadata.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; academic-text-analysis/1.0)"}


def parse_html_page(html: str) -> list[dict[str, Any]]:
    """Extract review cards if Steam supplies them in server-rendered HTML."""
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select(".apphub_Card")
    rows = []
    for card in cards:
        body = card.select_one(".apphub_CardTextContent")
        if not body:
            continue
        text = body.get_text(" ", strip=True)
        recommendation = "positive" if card.select_one(".thumb_up") else "negative" if card.select_one(".thumb_down") else None
        if text:
            rows.append({"review_id": card.get("data-recommendationid"), "review_text": text,
                         "recommended": recommendation, "source_method": "beautifulsoup_html"})
    return rows


def fetch_html(session: requests.Session, cursor: str = "*") -> list[dict[str, Any]]:
    url = f"https://steamcommunity.com/app/{APP_ID}/reviews/"
    params = {"browsefilter": "toprated", "filterLanguage": "english", "filter": "all",
              "p": "1", "num_per_page": "100", "cursor": cursor}
    response = session.get(url, params=params, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return parse_html_page(response.text)


def fetch_api_page(session: requests.Session, cursor: str, num_per_page: int = 100) -> dict[str, Any]:
    """Official public Steam review endpoint; used when HTML is dynamically rendered."""
    url = f"https://store.steampowered.com/appreviews/{APP_ID}"
    params = {"json": 1, "language": "english", "filter": "recent", "review_type": "all",
              "purchase_type": "all", "num_per_page": num_per_page, "cursor": cursor,
              "filter_offtopic_activity": 0}
    response = session.get(url, params=params, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def collect(target: int = 3000, delay: float = 1.0) -> pd.DataFrame:
    session = requests.Session()
    records: list[dict[str, Any]] = []
    seen = set()
    method_counts = {"beautifulsoup_html": 0, "steam_public_json_fallback": 0}

    # Try the HTML route first, as required by the assignment preference.
    try:
        for row in fetch_html(session):
            key = str(row.get("review_id") or row["review_text"][:120])
            if key not in seen:
                seen.add(key); records.append(row); method_counts["beautifulsoup_html"] += 1
    except requests.RequestException as exc:
        print(f"HTML request unavailable; will use public endpoint fallback: {exc}")

    # Steam often injects review cards after page load, so initial HTML can be empty.
    cursor = "*"
    while len(records) < target:
        payload = fetch_api_page(session, cursor)
        if payload.get("success") != 1:
            raise RuntimeError(f"Steam endpoint returned an unsuccessful response: {payload}")
        batch = payload.get("reviews", [])
        if not batch:
            break
        for item in batch:
            text = re.sub(r"\s+", " ", BeautifulSoup(item.get("review", ""), "html.parser").get_text(" ", strip=True))
            if not text:
                continue
            rid = str(item.get("recommendationid", ""))
            if rid and rid in seen:
                continue
            if rid: seen.add(rid)
            records.append({
                "review_id": rid,
                "review_text": text,
                "recommended": "positive" if item.get("voted_up") else "negative",
                "votes_helpful": item.get("votes_up", 0),
                "playtime_hours": round((item.get("author", {}).get("playtime_at_review") or 0) / 60, 2),
                "review_created_utc": item.get("timestamp_created"),
                "review_updated_utc": item.get("timestamp_updated"),
                "language": item.get("language", "english"),
                "steam_purchase": item.get("steam_purchase"),
                "received_for_free": item.get("received_for_free"),
                "source_method": "steam_public_json_fallback",
            })
            method_counts["steam_public_json_fallback"] += 1
            if len(records) >= target: break
        next_cursor = payload.get("cursor")
        if not next_cursor or next_cursor == cursor: break
        cursor = next_cursor
        time.sleep(delay)

    df = pd.DataFrame(records).drop_duplicates(subset=["review_id", "review_text"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    metadata = {"product": "Stardew Valley", "steam_app_id": APP_ID,
                "source_url": f"https://store.steampowered.com/app/{APP_ID}/",
                "collected_at_utc": datetime.now(timezone.utc).isoformat(),
                "requested_target": target, "records_collected": len(df),
                "collection_methods": method_counts,
                "note": "HTML was attempted with BeautifulSoup first. Steam may dynamically render review cards; the public appreviews JSON endpoint is used as a documented fallback."}
    META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(df):,} reviews to {OUT}")
    print(json.dumps(metadata, indent=2))
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=3000, help="Number of reviews to collect")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between API pages in seconds")
    args = parser.parse_args()
    collect(args.target, args.delay)

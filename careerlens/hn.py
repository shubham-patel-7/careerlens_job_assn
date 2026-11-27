"""Hacker News "Who is hiring?" source, via the public Algolia HN API (https://hn.algolia.com/api)."""
import re
from datetime import datetime, timezone
from html.parser import HTMLParser

import httpx

API = "https://hn.algolia.com/api/v1"
HEADERS = {"User-Agent": "careerlens-portfolio-project/0.1"}


class _Text(HTMLParser):
    """HN comments are small HTML; turn <p> into newlines and keep the real href of links."""

    def __init__(self):
        super().__init__()
        self.out, self._in_link = [], False

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "br"):
            self.out.append("\n")
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:  # link text is truncated by HN ("https://exa..."), the href is not
                self.out.append(href)
                self._in_link = True

    def handle_endtag(self, tag):
        if tag == "a":
            self._in_link = False

    def handle_data(self, data):
        if not self._in_link:
            self.out.append(data)


def html_to_text(s: str) -> str:
    p = _Text()
    p.feed(s)
    return "".join(p.out).strip()


ROLE = re.compile(r"engineer|developer|designer|scientist|manager|intern|analyst|architect|researcher|"
                  r"\bsre\b|devops|founder|full.?stack|back.?end|front.?end|\blead\b", re.I)
NOT_PLACE = re.compile(r"^(full.?time|part.?time|contract|internships?|visas?|onsite|on-site|hybrid)$|[$€£]|http|www\.", re.I)


def parse_post(item: dict, thread_id: str) -> dict | None:
    """Turn one top-level HN comment into a job dict, or None if it is not a job post.

    shortcut: header-line heuristics ("Company | Role | Location | ..."), not an LLM parser;
    fine for most posts, wrong for oddly formatted ones. Upgrade: LLM extraction at ingest time.
    """
    text = html_to_text(item.get("text") or "")
    if not text:  # deleted comment
        return None
    head = text.split("\n", 1)[0]
    parts = [p.strip() for p in head.split("|") if p.strip()]
    if len(parts) < 2 or len(parts[0]) > 80:  # replies and chatter have no "A | B | C" header
        return None
    rest = parts[1:]
    title = next((p for p in rest if ROLE.search(p) and len(p) < 100), rest[0])
    location = next((p for p in rest if p != title and len(p) < 60 and not NOT_PLACE.search(p)), None)

    top = text[:300].lower()
    h = head.lower()  # header line only: body text says things like "no onsite days" or "not remote"
    remote = (0 if re.search(r"\b(not|no)\s+remote|on-?site only", h) else
              1 if re.search(r"\bremote\b", h) else
              0 if re.search(r"on-?site|in.office", h) else None)
    seniority = ("intern" if re.search(r"\bintern(ship)?s?\b", top) else
                 "junior" if re.search(r"\b(junior|new.?grad|entry.level)\b", top) else
                 "senior" if re.search(r"\b(senior|sr\.|staff|principal)\b", top) else "unknown")
    sid = str(item["id"])
    link = re.search(r"https?://\S+", text)
    return {
        "source": "hn", "source_id": sid, "thread_id": thread_id,
        "company": parts[0], "title": title, "description": text, "location": location,
        "remote": remote, "seniority": seniority,
        "url": f"https://news.ycombinator.com/item?id={sid}",
        "apply_url": link.group(0).rstrip(".,)") if link else None,
        "posted_at": datetime.fromtimestamp(item["created_at_i"], timezone.utc).isoformat(timespec="seconds"),
    }


def find_threads(client: httpx.Client, n: int) -> list[str]:
    """Ids of the n most recent 'Ask HN: Who is hiring?' threads (posted by the 'whoishiring' bot)."""
    r = client.get(f"{API}/search_by_date",
                   params={"tags": "story,author_whoishiring", "hitsPerPage": max(20, n * 4)})  # the bot posts 3 threads a month
    r.raise_for_status()
    hits = [h for h in r.json()["hits"] if "who is hiring" in (h.get("title") or "").lower()]
    return [h["objectID"] for h in hits[:n]]


def fetch_thread(client: httpx.Client, thread_id: str) -> list[dict]:
    """Top-level comments of a thread (one request returns the whole tree)."""
    r = client.get(f"{API}/items/{thread_id}")
    r.raise_for_status()
    return r.json().get("children", [])


def client() -> httpx.Client:
    return httpx.Client(timeout=60, headers=HEADERS)

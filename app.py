#!/usr/bin/env python3
"""
Email Scraper Web App (Streamlit)

What this does
--------------
• Server-side Streamlit app (your API key stays private) that:
  1) Runs Google Places **Text Search** across multiple keywords × cities to bypass the ~60/results cap per query
  2) Fetches **Place Details** to get website/phone
  3) Crawls each business website (home + likely contact pages) to extract emails
  4) De-duplicates across runs and lets you **download a CSV**

Quick start
-----------
1) Create a .env file in the same folder with:
   GOOGLE_PLACES_API_KEY=YOUR_KEY
2) Install deps:
   pip install streamlit requests beautifulsoup4 python-dotenv tldextract rapidfuzz pandas
3) Run the app:
   streamlit run app.py

Notes
-----
• Respect Google & target-site Terms. Use for legitimate lead enrichment.
• If you need county-wide coverage, list the major cities OR run multiple sweeps.
• For an even larger sweep, add a "Nearby Search grid" later (this app is structured to add it).
"""

import os
import re
import time
import io
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Set, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import tldextract

# =============== Config & Helpers ===============
EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CONTACT_HINTS = ["contact", "contact-us", "contactus", "about", "team", "our-team", "support"]
HTML_EXTS = (".html", ".htm", "/", "")
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}
TEXTSEARCH_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"
DETAILS_URL = "https://maps.googleapis.com/maps/api/place/details/json"

@dataclass
class Biz:
    place_id: str
    name: str
    formatted_address: Optional[str] = None
    rating: Optional[float] = None
    user_ratings_total: Optional[int] = None
    website: Optional[str] = None
    phone: Optional[str] = None
    emails: Optional[List[str]] = None
    source_pages: Optional[List[str]] = None

# Backwards compatible alias for tldextract new property name
_DEF_DOMAIN_ATTR = "top_domain_under_public_suffix"

def _domain(url_or_host: str) -> str:
    ext = tldextract.extract(url_or_host or "")
    return getattr(ext, _DEF_DOMAIN_ATTR)

# =============== Google Places Client ===============
class PlacesClient:
    def __init__(self, api_key: str, lang: str = "en"):
        self.api_key = api_key
        self.lang = lang
        self.sess = requests.Session()

    def text_search(self, query: str, region: Optional[str], max_results: int) -> List[Dict]:
        results = []
        params = {"query": f"{query} in {region}" if region else query, "language": self.lang, "key": self.api_key}
        next_token = None
        while True:
            if next_token:
                params["pagetoken"] = next_token
                time.sleep(2.0)
            r = self.sess.get(TEXTSEARCH_URL, params=params, timeout=20)
            r.raise_for_status()
            data = r.json()
            results.extend(data.get("results", []))
            next_token = data.get("next_page_token")
            if not next_token or len(results) >= max_results:
                break
        return results[:max_results]

    def details(self, place_id: str) -> Dict:
        params = {
            "place_id": place_id,
            "key": self.api_key,
            "language": self.lang,
            "fields": "name,formatted_address,website,formatted_phone_number,international_phone_number,rating,user_ratings_total,url"
        }
        r = self.sess.get(DETAILS_URL, params=params, timeout=20)
        r.raise_for_status()
        return r.json().get("result", {})

# =============== Crawler ===============
class Crawler:
    def __init__(self, timeout=12, max_pages=6, workers=10, respect_robots=True):
        self.sess = requests.Session()
        self.sess.headers.update(UA)
        self.timeout = timeout
        self.max_pages = max_pages
        self.workers = workers
        self.respect_robots = respect_robots
        self._robots_cache: Dict[str, Optional[Set[str]]] = {}

    def _abs(self, base: str, href: str) -> Optional[str]:
        from urllib.parse import urljoin
        if not href:
            return None
        href = href.strip()
        if href.startswith("mailto:"):
            return None
        return urljoin(base, href)

    def _same_domain(self, url: str, root: str) -> bool:
        return _domain(url) == _domain(root)

    def _robots_allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        try:
            ext = tldextract.extract(url)
            base = f"https://{getattr(ext, _DEF_DOMAIN_ATTR)}"
            robots_url = f"{base}/robots.txt"
            if robots_url in self._robots_cache:
                disallows = self._robots_cache[robots_url]
            else:
                resp = self.sess.get(robots_url, headers=UA, timeout=8)
                if resp.status_code != 200:
                    self._robots_cache[robots_url] = None
                    return True
                disallows = set()
                for line in resp.text.splitlines():
                    line = line.strip().lower()
                    if line.startswith("disallow:"):
                        path = line.split(":", 1)[1].strip()
                        disallows.add(path)
                self._robots_cache[robots_url] = disallows
            if not disallows:
                return True
            from urllib.parse import urlparse
            path = urlparse(url).path or "/"
            return not any(rule and path.startswith(rule) for rule in disallows)
        except Exception:
            return True

    def _fetch(self, url: str) -> Optional[str]:
        try:
            if not self._robots_allowed(url):
                return None
            r = self.sess.get(url, timeout=self.timeout)
            if r.status_code == 200 and "text/html" in r.headers.get("Content-Type", ""):
                return r.text
        except Exception:
            return None
        return None

    def _discover_candidates(self, html: str, base_url: str) -> List[str]:
        soup = BeautifulSoup(html or "", "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            text = (a.get_text(strip=True) or "").lower()
            abs_url = self._abs(base_url, href)
            if not abs_url or not self._same_domain(abs_url, base_url):
                continue
            if any(h in abs_url.lower() for h in CONTACT_HINTS) or any(h in text for h in CONTACT_HINTS):
                links.append(abs_url)
        # Dedup, preserve order
        seen = set(); out = []
        for u in links:
            if u not in seen:
                seen.add(u); out.append(u)
        # Extend with common guesses
        base = f"https://{_domain(base_url)}"
        for hint in CONTACT_HINTS:
            for ext in HTML_EXTS:
                out.append(f"{base}/{hint}{ext}")
        # final dedup & cap
        final = []
        seen = set()
        for u in out:
            if u not in seen and self._same_domain(u, base_url):
                seen.add(u); final.append(u)
        return final[: max(0, self.max_pages - 1)]

    def extract_emails(self, html: str) -> Set[str]:
        emails = set(m.group(0) for m in EMAIL_REGEX.finditer(html or ""))
        # basic filter: strip image filenames etc.
        return {e for e in emails if not any(e.lower().endswith(t) for t in [".jpg", ".png", ".gif"]) }

    def crawl_for_emails(self, root_url: str) -> Tuple[Set[str], Set[str]]:
        visited: Set[str] = set()
        emails: Set[str] = set()
        sources: Set[str] = set()

        home_html = self._fetch(root_url)
        if not home_html:
            return emails, sources
        visited.add(root_url)
        start = self.extract_emails(home_html)
        if start:
            emails.update(start); sources.add(root_url)

        candidates = self._discover_candidates(home_html, root_url)
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(self._fetch, url): url for url in candidates}
            for fut in as_completed(futs):
                url = futs[fut]
                html = fut.result()
                if not html:
                    continue
                visited.add(url)
                found = self.extract_emails(html)
                if found:
                    emails.update(found)
                    sources.add(url)
        return emails, sources

# =============== Core run ===============
def normalize_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    url = url.strip()
    if not url:
        return None
    if url.startswith("http://") or url.startswith("https://"):
        return url.rstrip("/")
    return "https://" + url.rstrip("/")


def run_sweep(api_key: str, keywords: List[str], cities: List[str], per_query_limit: int,
              pages_per_site: int, crawl_workers: int, respect_robots: bool) -> List[Biz]:
    places = PlacesClient(api_key)
    crawler = Crawler(max_pages=pages_per_site, workers=crawl_workers, respect_robots=respect_robots)

    all_biz: Dict[str, Biz] = {}

    for kw in keywords:
        for city in cities:
            st.write(f"🔎 Searching: **{kw}** in **{city}** (limit {per_query_limit})")
            hits = places.text_search(kw, city, per_query_limit)
            st.write(f"Found {len(hits)} candidates for {kw} / {city}.")
            for h in hits:
                pid = h.get("place_id")
                if not pid or pid in all_biz:
                    continue
                d = places.details(pid)
                website = normalize_url(d.get("website"))
                phone = d.get("formatted_phone_number") or d.get("international_phone_number")
                b = Biz(
                    place_id=pid,
                    name=d.get("name") or h.get("name") or "",
                    formatted_address=d.get("formatted_address") or h.get("formatted_address"),
                    rating=d.get("rating") or h.get("rating"),
                    user_ratings_total=d.get("user_ratings_total") or h.get("user_ratings_total"),
                    website=website,
                    phone=phone,
                    emails=[],
                    source_pages=[],
                )
                all_biz[pid] = b
                time.sleep(0.05)

    # Crawl websites for emails
    st.write(f"🕷️ Crawling {sum(1 for b in all_biz.values() if b.website)} websites for emails…")
    for b in all_biz.values():
        if not b.website:
            continue
        emails, sources = crawler.crawl_for_emails(b.website)
        b.emails = sorted(emails)
        b.source_pages = sorted(sources)

    # Score/reorder emails: prefer business-domain over free webmail
    for b in all_biz.values():
        if not b.emails:
            continue
        biz_dom = _domain(b.website or "")
        scored = []
        for e in b.emails:
            edom = _domain(e.split("@")[-1])
            score = 100 if edom == biz_dom else 40
            if any(f in e for f in ["gmail.com","yahoo.com","outlook.com","hotmail.com","icloud.com"]):
                score -= 30
            scored.append((score, e))
        b.emails = [e for _, e in sorted(scored, key=lambda x: (-x[0], x[1]))]

    return list(all_biz.values())

# =============== Streamlit UI ===============
load_dotenv()
API_KEY = os.getenv("GOOGLE_PLACES_API_KEY", "")

st.set_page_config(page_title="Google Maps Email Scraper", layout="wide")
st.title("Google Maps Email Scraper 🗺️ → ✉️")
st.caption("Multi-keyword × multi-city sweep to gather more than ~60 results per Text Search.")

with st.sidebar:
    st.subheader("Setup")
    api_key_input = st.text_input("Google Places API Key", value=API_KEY, type="password")
    st.markdown("""Store this in a `.env` file as `GOOGLE_PLACES_API_KEY=...` to auto-fill next time.""")

    st.subheader("Search Space")
    keywords_text = st.text_area("Keywords (one per line)", value="solar installers\nsolar companies\nsolar energy contractors")
    cities_text = st.text_area("Cities/Regions (one per line)", value="Irvine, CA\nAnaheim, CA\nHuntington Beach, CA\nSanta Ana, CA\nOrange, CA\nFullerton, CA\nGarden Grove, CA\nCosta Mesa, CA\nTustin, CA\nNewport Beach, CA\nMission Viejo, CA")

    st.subheader("Limits & Crawl")
    per_query_limit = st.number_input("Max Places per keyword×city", min_value=20, max_value=60, value=60, step=20, help="Each Text Search page returns up to 20; ~60 is the practical cap.")
    pages_per_site = st.slider("Pages per site to scan", min_value=1, max_value=10, value=6)
    crawl_workers = st.slider("Parallel crawl workers", min_value=1, max_value=20, value=10)
    respect_robots = st.checkbox("Respect robots.txt (recommended)", value=True)

    run_btn = st.button("Run Sweep 🚀", type="primary")

if run_btn:
    if not api_key_input:
        st.error("Please provide a Google Places API key in the sidebar.")
    else:
        kws = [k.strip() for k in keywords_text.splitlines() if k.strip()]
        cities = [c.strip() for c in cities_text.splitlines() if c.strip()]
        if not kws or not cities:
            st.error("Please enter at least one keyword and one city/region.")
        else:
            with st.spinner("Running sweep… this can take a few minutes depending on size"):
                rows = run_sweep(api_key_input, kws, cities, int(per_query_limit), int(pages_per_site), int(crawl_workers), bool(respect_robots))

            # Make DataFrame
            df = pd.DataFrame([
                {
                    "name": b.name,
                    "place_id": b.place_id,
                    "rating": b.rating,
                    "user_ratings_total": b.user_ratings_total,
                    "formatted_address": b.formatted_address,
                    "phone": b.phone,
                    "website": b.website,
                    "emails": "; ".join(b.emails or []),
                    "source_pages": "; ".join(b.source_pages or []),
                } for b in rows
            ])

            st.success(f"Done! Collected {len(df)} unique places across all queries.")
            st.dataframe(df, use_container_width=True)

            # CSV download
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            st.download_button(
                label="Download CSV",
                data=buf.getvalue(),
                file_name="email_scrape_results.csv",
                mime="text/csv",
            )

            st.caption("Tip: run additional sweeps with new cities/keywords, then merge & dedupe in Excel/Sheets by website or email.")

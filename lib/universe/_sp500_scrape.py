"""One-shot scraper: Wikipedia -> SP500 historical membership.

Run as a module to refresh `_sp500_membership.json`:
    python -m lib.universe._sp500_scrape

Output: per-ticker list of [start_date, end_date_exclusive] intervals
        spanning 2013-01-01 .. 2026-12-31 (clamped to study window).

Wikipedia sources:
- https://en.wikipedia.org/wiki/List_of_S%26P_500_companies
  Table 0 = current 500 (Symbol, Security, GICS Sector, GICS Sub-Industry,
            Headquarters Location, Date added, CIK, Founded)
  Table 1 = "Selected changes to the list of S&P 500 components"
            (Date, Added Ticker, Added Security, Removed Ticker,
             Removed Security, Reason)
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
import pandas as pd


WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
STUDY_START = pd.Timestamp("2013-01-02")
STUDY_END   = pd.Timestamp("2026-12-31")
ETERNITY    = "9999-01-01"
DEFAULT_PRE = "2000-01-01"   # if ticker is in current list but no "Date added"


def _normalise_ticker(t: str) -> str:
    """Yahoo Finance format: BRK.B -> BRK-B, BF.B -> BF-B."""
    if not isinstance(t, str): return ""
    t = t.strip().upper().replace(".", "-")
    # strip non-ticker noise
    t = re.sub(r"[^A-Z0-9\-]", "", t)
    return t


def _parse_date(x) -> pd.Timestamp | None:
    if pd.isna(x): return None
    s = str(x).strip()
    if not s or s.lower() in {"nan", "—", "-", "none"}: return None
    # strip footnote refs like "[a]"
    s = re.sub(r"\[\w+\]", "", s).strip()
    try:
        return pd.Timestamp(s)
    except Exception:
        return None


def fetch_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the Wikipedia page and return (current_df, changes_df)."""
    import io, urllib.request
    req = urllib.request.Request(WIKI_URL, headers={"User-Agent": "bl-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8")
    tables = pd.read_html(io.StringIO(html))
    if len(tables) < 2:
        raise RuntimeError(f"Expected at least 2 tables on Wikipedia page, got {len(tables)}")
    current = tables[0].copy()
    changes = tables[1].copy()
    return current, changes


def build_membership(current: pd.DataFrame, changes: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Reconstruct membership intervals from Wikipedia data.

    Strategy:
      1. Open: for every ticker in current list, mark as active from
         (Date added if present else DEFAULT_PRE) to ETERNITY.
      2. Walk historical changes chronologically (OLDEST first):
         - "Removed" ticker: close their current interval at change date.
         - "Added" ticker: open new interval at change date (closing prior).
      3. Filter to tickers whose intervals overlap STUDY_START..STUDY_END.
    """
    # ----- 1. seed from current list -----------------------------------
    # Find the column names. Wikipedia uses "Symbol" and "Date added"
    sym_col = next((c for c in current.columns if "Symbol" in c), current.columns[0])
    date_added_col = next((c for c in current.columns if "added" in str(c).lower()), None)
    if date_added_col is None:
        date_added_col = sym_col  # fallback (will produce NaT)

    membership: dict[str, list[tuple[str, str]]] = {}
    for _, row in current.iterrows():
        tic = _normalise_ticker(row[sym_col])
        if not tic: continue
        ds = _parse_date(row[date_added_col]) if date_added_col != sym_col else None
        ds = max(pd.Timestamp(DEFAULT_PRE), ds) if ds else pd.Timestamp(DEFAULT_PRE)
        membership[tic] = [(ds.strftime("%Y-%m-%d"), ETERNITY)]

    # ----- 2. process changes chronologically (oldest first) -------------
    # Identify columns: changes table uses MultiIndex header on Wikipedia
    # Top-level: "Date", "Added", "Removed", "Reason"
    # Sub-level for Added/Removed: "Ticker", "Security"
    # `read_html` flattens these to e.g. ("Added", "Ticker")
    cols = list(changes.columns)
    def find_col(top, sub=None):
        for c in cols:
            if isinstance(c, tuple):
                top_match = top.lower() in str(c[0]).lower()
                sub_match = sub is None or sub.lower() in str(c[1]).lower()
                if top_match and sub_match: return c
            else:
                top_match = top.lower() in str(c).lower()
                sub_match = sub is None or sub.lower() in str(c).lower()
                if top_match and sub_match: return c
        return None

    date_col   = find_col("Date")    # matches "Effective Date" too
    add_t_col  = find_col("Added", "Ticker") or find_col("Added")
    rem_t_col  = find_col("Removed", "Ticker") or find_col("Removed")

    if not all([date_col, add_t_col, rem_t_col]):
        print(f"[warn] cannot find expected columns; got {cols}", file=sys.stderr)
        return membership

    parsed = []
    for _, row in changes.iterrows():
        d = _parse_date(row[date_col])
        if d is None: continue
        a = _normalise_ticker(row[add_t_col]) if pd.notna(row[add_t_col]) else ""
        r = _normalise_ticker(row[rem_t_col]) if pd.notna(row[rem_t_col]) else ""
        parsed.append((d, a, r))
    parsed.sort(key=lambda x: x[0])    # oldest first

    for d, added, removed in parsed:
        date_str = d.strftime("%Y-%m-%d")
        # close prior interval for removed ticker
        if removed:
            ivs = membership.get(removed, [])
            if ivs:
                # Close the LAST interval whose end is ETERNITY at this date
                ivs_new = list(ivs)
                for i in range(len(ivs_new) - 1, -1, -1):
                    s, e = ivs_new[i]
                    if e == ETERNITY:
                        if pd.Timestamp(s) < d:
                            ivs_new[i] = (s, date_str)
                        else:
                            # Interval would be empty; drop it
                            ivs_new.pop(i)
                        break
                membership[removed] = ivs_new
            else:
                # Removed ticker that's not in current list — was removed before our snapshot.
                # We don't know its start; assume DEFAULT_PRE.
                membership[removed] = [(DEFAULT_PRE, date_str)]
        # open new interval for added ticker
        if added:
            ivs = membership.get(added, [])
            # If the new interval would start before the last close, ignore
            if ivs and ivs[-1][1] == ETERNITY and pd.Timestamp(ivs[-1][0]) <= d:
                # already open; could be a re-listing. Skip duplicate add.
                continue
            ivs = list(ivs)
            ivs.append((date_str, ETERNITY))
            membership[added] = ivs

    # ----- 3. filter to study window -----------------------------------
    out = {}
    for tic, ivs in membership.items():
        kept = []
        for s, e in ivs:
            s_ts = pd.Timestamp(s); e_ts = pd.Timestamp(e)
            # overlap test
            if e_ts <= STUDY_START or s_ts >= STUDY_END: continue
            s2 = max(s_ts, STUDY_START); e2 = min(e_ts, STUDY_END + pd.Timedelta(days=1))
            kept.append((s2.strftime("%Y-%m-%d"), e if e == ETERNITY and e_ts >= STUDY_END else e2.strftime("%Y-%m-%d")))
        if kept:
            out[tic] = kept
    return out


def main():
    print("[scrape] downloading Wikipedia tables...")
    current, changes = fetch_tables()
    print(f"  current: {len(current)} rows, cols={list(current.columns)[:3]}...")
    print(f"  changes: {len(changes)} rows, cols={list(changes.columns)[:3]}...")
    m = build_membership(current, changes)
    print(f"\n[scrape] reconstructed membership: {len(m)} unique tickers")

    # sanity: count members at a few dates
    def members_on(date):
        d = pd.Timestamp(date)
        n = 0
        for tic, ivs in m.items():
            for s, e in ivs:
                if pd.Timestamp(s) <= d < pd.Timestamp(e):
                    n += 1; break
        return n

    print()
    for d in ["2013-02-14", "2015-01-01", "2018-01-01", "2020-08-31",
              "2024-01-01", "2026-04-02"]:
        n = members_on(d)
        flag = "OK" if 480 <= n <= 510 else f"!! {n} !!"
        print(f"  {d}: {n} members  {flag}")

    out_path = Path(__file__).resolve().parent / "_sp500_membership.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    print(f"\n[scrape] wrote {out_path}  ({len(m)} tickers)")


if __name__ == "__main__":
    main()

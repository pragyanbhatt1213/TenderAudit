"""Score two known development examples from exported Quick or Full reports."""
import argparse
import json
from pathlib import Path


def score(path, cctv):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = {
        "corrigendum_number": 1 if cctv else 2,
        "tender_fee": 4720,
        "pre_bid_meeting": "11-12-2026 12:00:00",
        "submission_deadline": "21-12-2026 16:00:00" if cctv else "21-12-2026 15:00:00",
        "physical_submission_deadline": "21-12-2026 17:00:00",
        "bid_opening_date": "22-12-2026 11:00:00",
        "annual_turnover": 4000000 if cctv else 3000000,
        "experience_window_years": 3,
        "emd_amount": 200000 if cctv else 150000,
        "performance_security_pct": 10,
    }
    matches = 0
    for field, value in expected.items():
        rows = [r for r in report["effective_requirements"] if r["field"] == field]
        actual = [r.get("effective_value") for r in rows]
        sources = [e["source"] for e in report["evidence"] if e["field"] == field and e["value"] == value]
        ok = (actual == [value] and rows[0]["status"] == "RESOLVED"
              and any(s.get("page") and s.get("exact_text") for s in sources))
        matches += int(ok)
        if not ok:
            print(field, "expected", value, "got", actual)
    items = report["boq_items"]
    wanted = set(range(13, 47)) if cctv else {14, 15, 16, 18, 19, 20, 21, 22}
    # Full AI can add PDF-derived rows. Keep them in the extra count, but
    # never credit them as spreadsheet rows.
    found = {b.get("row") for b in items if b.get("sheet") == "BoQ1"} & wanted
    blank = sum(b.get("price_status") == "unquoted" and b.get("total_exact") is None
                for b in items if b.get("sheet") == "BoQ1" and b.get("row") in wanted)
    print(f"{path.name}  fields {matches}/10  BOQ rows {len(found)}/{len(wanted)}"
          f"  extra {len(items)-len(found)}  unquoted {blank}/{len(wanted)}")
    return matches == 10 and len(items) == len(found) == len(wanted) == blank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cctv_export", type=Path)
    parser.add_argument("video_export", type=Path)
    args = parser.parse_args()
    results = [score(args.cctv_export, True), score(args.video_export, False)]
    raise SystemExit(0 if all(results) else 1)


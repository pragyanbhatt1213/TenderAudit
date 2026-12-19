"""Paired evaluation of source-labelled conditions, independent of extraction code."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def norm(text):
    return " ".join(text.casefold().split())


def cited(row, page, pages):
    source = row.get("source") or {}
    quote = norm(source.get("exact_text", ""))
    return bool(quote and source.get("page") == page and quote in pages[page])


def work_ok(row, gold, pages):
    options = row.get("alternatives", [])
    return (all(row.get(k) == gold[k] for k in ("operator", "subject", "applicability",
                "lookback_years", "includes_current_fy", "time_scope"))
            and all(a.get("value_basis") == gold["value_basis"] and not a.get("aggregate") for a in options)
            and sorted([a.get("minimum_contracts"), str(a.get("minimum_value_pct"))] for a in options)
            == [[n, str(pct)] for n, pct in gold["alternatives"]]
            and cited(row, gold["page"], pages))


def past_performance_ok(row, page, percent, pages):
    source = row.get("source") or {}
    text = norm(json.dumps(
        {k: v for k, v in row.items() if k not in ("source", "sources")},
        ensure_ascii=False,
    ))
    return (
        row.get("category") == "past_performance"
        and str(row.get("percentage_of_bid_quantity")) == str(percent)
        and row.get("minimum_qualifying_years") == 1
        and row.get("lookback_years") == 3
        and row.get("lookback_basis") == "financial_years"
        and row.get("product_scope") == "same_or_similar"
        and set(row.get("qualifying_buyers", []))
        == {"central_government", "state_government", "psu"}
        and row.get("supply_basis")
        == "cumulative_order_quantity_in_any_one_financial_year"
        and source.get("page") == page
        and cited(row, page, pages)
        and re.search(rf"(?<!\d){percent}\s*%\s+of (?:the )?bid quantity", text)
        and "bidder" in text
        and "oem" in text
        and "similar" in text
        and re.search(
            r"one of (?:the )?(?:last|previous) (?:3|three) financial years",
            text,
        )
        and "contract" in text
        and "psu" in text
        and "cumulative" in text
    )


def score(report, gold, pages):
    rules = report.get("eligibility_requirements", [])
    exemptions = report.get("exemptions", [])
    groups = [x for x in rules if x["category"] == "similar_work"]
    checks, flags = {}, {}
    if "work" in gold:
        checks["similar_work"] = len(groups) == 1 and work_ok(groups[0], gold["work"], pages)
    if "performance" in gold:
        page, percent = gold["performance"]
        assert f"{percent}% of bid quantity" in pages[page] and "past performance:" in pages[page]
        checks["past_performance"] = any(
            past_performance_ok(row, page, percent, pages)
            for row in rules
        )
    if "emd_page" in gold:
        page = gold["emd_page"]
        assert "under mse category" in pages[page] and "traders are excluded" in pages[page]
        entries = [x for x in exemptions if x["beneficiary"] == "mse" and "emd" in x["requirements"]
                   and cited(x, page, pages)]
        checks["conditional_emd"] = any(
            x["status"] == "conditional" and x.get("required_proof") and "traders" in x.get("exclusions", [])
            and "manufacturer" in norm(x["source"]["exact_text"])
            and "service provider" in norm(x["source"]["exact_text"]) for x in entries)
    for who in ("mse", "startup"):
        label = gold[who]
        entries = [x for x in exemptions if x["kind"] == "table" and x["beneficiary"] == who]
        for key in (label if isinstance(label, dict) else ["experience", "turnover"]):
            matches = [x for x in entries if key in x["requirements"]]
            allowed = {"not_allowed"} if label == "no" else {"allowed", "conditional"}
            flags[who+"_"+key] = len(matches) == 1 and matches[0]["status"] in allowed
        if isinstance(label, dict):
            fields = {"experience":"reduced_experience_years", "turnover":"reduced_turnover_inr"}
            checks["partial_"+who] = any(
                x["status"] == "conditional" and x.get("relaxation") == "partial" and cited(x, 1, pages)
                and set(x["requirements"]) == set(label)
                and all(str(x.get(fields[k])) == str(v) for k,v in label.items()) for x in entries)
    return checks, flags, len(groups)


def compare(root):
    import pymupdf
    gold = read(HERE/"reserve_conditions.json")
    manifest = read(HERE/"public_manifest.json")
    assert set(gold) == {k for k, v in manifest.items() if v["split"] == "reserve"}
    records = {}
    for mode in ("quick", "full"):
        folder = root/mode
        stats = read(folder/"stats.json")
        assert set(stats) == set(gold)
        results = {}
        for name, label in gold.items():
            pdf = root/"pdfs"/(name+".pdf")
            assert hashlib.sha256(pdf.read_bytes()).hexdigest() == manifest[name]["sha256"] == stats[name]["sha256"]
            with pymupdf.open(pdf) as doc:
                pages = {i+1:norm(p.get_text()) for i,p in enumerate(doc)}
            report = {} if "failed" in stats[name] else read(folder/(name+".json"))
            if report:
                assert report["mode"] == mode
            checks, flags, groups = score(report, label, pages)
            summary = report.get("eligibility_criteria") or {}
            mismatches = []
            for key in ("experience", "turnover"):
                actual = summary.get("mse_" + key + "_relaxation")
                if actual is not None and "mse_" + key in flags and actual != (label["mse"] != "no"):
                    mismatches.append(key)
            docs = report.get("coverage", {}).get("documents", [])
            results[name] = dict(seconds=stats[name]["seconds"], checks=checks, flags=flags,
                                 summary_mse_mismatches=mismatches,
                                 work_groups=groups, review=report.get("review_status"),
                                 stages=[d.get("stage") for d in docs], status=[d.get("status") for d in docs],
                                 failure=stats[name].get("failed"),
                                 validation_warning=any("failed validation" in n or "could not be validated" in n
                                                        for n in report.get("review_notes", [])))
        records[mode] = results
        times = [v["seconds"] for v in results.values()]
        print(mode, "total", round(sum(times),3), "median", median(times))
        for field in ("checks", "flags"):
            counts = Counter((k, v) for r in results.values() for k,v in r[field].items())
            print(field, sum(n for (_,v),n in counts.items() if v), "/", sum(counts.values()), counts)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    (root/"condition_scores.json").write_text(json.dumps(compare(root),indent=2), encoding="utf8")

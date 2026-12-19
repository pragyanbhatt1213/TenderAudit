"""Print compact D2.2 progress and score exported reports, including partial runs."""
import argparse
import json
from pathlib import Path
from statistics import median
import pymupdf
from eval.batch_c.score_reserve_conditions import norm
from eval.batch_d2.score_conditions_v3 import score
from scripts.check_batch_b import score as check_zip


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pdfs", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    gold = read(Path("eval/batch_c/reserve_conditions.json"))
    manifest = read(Path("eval/batch_c/public_manifest.json"))
    results = {}
    for mode in ("quick", "full"):
        for phase, folder in (("before", args.baseline), ("after", args.root)):
            if not folder:
                continue
            label = phase + "-" + mode
            base = folder / (("baseline_" if phase == "before" else "pdf-") + mode)
            rows = results[label] = {}
            for name, expected in gold.items():
                src = base
                if label == "before-full" and name == "H38":
                    src = folder / "baseline_full_h38_retry"
                if not (src / "stats.json").exists():
                    continue
                stats = read(src / "stats.json").get(name)
                if not stats:
                    continue
                retry = folder / "h31-fixed"
                if (label == "after-full" and name == "H31" and "failed" in stats
                        and (retry / "stats.json").exists()):
                    print("H31 original failure", stats["seconds"], "s, scoring separate retry")
                    src = retry
                    stats = read(src / "stats.json")[name]
                if "failed" in stats:
                    print(label, name, stats["failed"])
                    continue
                report = read(src / (name + ".json"))
                assert stats["sha256"] == manifest[name]["sha256"] and report["mode"] == mode
                with pymupdf.open(args.pdfs / (name + ".pdf")) as pdf:
                    pages = {i+1: norm(p.get_text()) for i, p in enumerate(pdf)}
                checks, flags, _ = score(report, expected, pages)
                rows[name] = dict(seconds=stats["seconds"], checks=checks, flags=flags,
                                  calls=stats["instrumentation"]["llm_calls"], review=report.get("review_status"))
                misses = [k for k,v in {**checks, **flags}.items() if not v]
                if misses:
                    print(label, name, "missed", *misses)
            times = [r["seconds"] for r in rows.values()]
            print(label, len(rows), "/10", round(sum(times),3), "s, median", median(times) if times else "-", "calls", sum(r["calls"] for r in rows.values()))
            for key in ("checks","flags"):
                values = [v for r in rows.values() for v in r[key].values()]
                print(key, sum(map(bool, values)), "/", len(values))
        base = args.root / ("zip-" + mode)
        if (base / "stats.json").exists():
            for name, row in read(base / "stats.json").items():
                print(mode, name, row["seconds"], "s", row.get("failed",""))
                if "failed" not in row:
                    check_zip(base / (name+".json"), name.endswith("121718"))
    (args.root / "scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

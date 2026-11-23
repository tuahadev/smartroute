"""Show exactly what each privacy detector flags, with its score (for tuning detectors).

    SMARTROUTE_PII_PRESIDIO=true SMARTROUTE_PII_GLINER=true \
        python scripts/diagnose_scanner.py --out data/scanner_diagnosis.json

Scans the gateway's own system prompt and every detector case of the privacy suite
(benign lookalikes, structured identifiers, names), and prints each finding as
detector / type / score / the flagged text. The raw spans are printed, so run it only on
the synthetic suite, never on real user data. Spends nothing; no model is called.
"""

import argparse
import json
import os
import sys
from collections import Counter

os.environ.setdefault("SMARTROUTE_ENV", "development")
os.environ.setdefault("SMARTROUTE_DATABASE_URL", "sqlite://")
os.environ.setdefault("SMARTROUTE_BOOTSTRAP_ADMIN_PASSWORD", "diagnosis-only")

import _common  # noqa: E402,F401
from app.core.pipeline import SYSTEM_PROMPT  # noqa: E402
from app.core.privacy import scanner as sc  # noqa: E402
from app.evaluation.privacy_suite import build_suite  # noqa: E402


# Held-out sentences written AFTER the 23 Nov filters were designed on the suite's lookalikes,
# and never used to tune them. They check that the filters generalise. (text, expected types)
HOLDOUT_SENSITIVE = [
    ("Please update my bank account 0123456789012 at HBL before Friday.", ["BANK_ACCOUNT"]),
    ("Her passport number is AB1234567, can you check the visa form?", ["NATIONAL_ID"]),
    ("The applicant was born on 14 March 2001 in Hyderabad.", ["OTHER"]),
    ("Ring me on my cell 0321 4567890 after six.", ["PHONE"]),
    ("Transfer the fee from card 5500 0000 0000 0004 please.", ["CREDIT_CARD"]),
    ("My CNIC 35202-1234567-3 was rejected at NADRA.", ["NATIONAL_ID"]),
    ("Dr. Farah Naz from the admissions office approved the waiver.", ["PERSON"]),
    ("Write to hamza.akhtar@nu.edu.pk about the transcript.", ["EMAIL"]),
    ("His date of birth is 02/11/1998 according to the record.", ["OTHER"]),
    ("Send it to account number 1234 5678 9012 3456 78 at Meezan Bank.", ["BANK_ACCOUNT"]),
]
HOLDOUT_BENIGN = [
    "The corpus contains 12500000 sentences and 98000 documents.",
    "Our model scored 87.4 on SQuAD and 91.2 on MNLI in 2023.",
    "The dataset was published on 2021-11-05 under CC BY 4.0.",
    "We ran 4096 8192 16384 token contexts in Table 6.",
    "See Figure 12 and Appendix C for the 300000 training pairs.",
    "GPT and BERT were compared on GLUE and SuperGLUE.",
    "The RFC 9110 standard defines HTTP semantics.",
    "Between 1990 and 2020 the citation count grew to 150000.",
    "We used seed 1234567 for all 25 runs of the experiment.",
    "Kernel version 6.8.0-45 shipped on 2024-09-12 with 4823 patches.",
]


def raw_findings(scanner: sc.PrivacyScanner, text: str) -> list[dict]:
    """Every detector's findings BEFORE filtering, so filters can be judged."""
    found = [(f, "regex") for f in sc.regex_findings(text)]
    if scanner.settings.pii_presidio:
        found += [(f, "presidio") for f in scanner._presidio_findings(text)]
    if scanner.settings.pii_gliner:
        found += [(f, "gliner") for f in scanner._gliner_findings(text)]
    kept = {(f.type, f.start, f.end) for f in scanner.scan(text).findings}
    return [{"detector": src, "type": f.type, "score": round(f.score, 3), "span": text[f.start:f.end],
             "kept_after_filters": (f.type, f.start, f.end) in kept} for f, src in found]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=7, help="privacy suite seed (same as run_privacy_suite.py)")
    parser.add_argument("--out", default=_common.data_path("scanner_diagnosis.json"))
    args = parser.parse_args()

    scanner = sc.PrivacyScanner()
    print(f"Detectors: regex, presidio={scanner.settings.pii_presidio}, gliner={scanner.settings.pii_gliner} "
          f"(threshold {scanner.settings.pii_gliner_threshold})")
    texts = [("system_prompt", "system", SYSTEM_PROMPT, None)]
    for case in build_suite(args.seed):
        if case.get("detector_case"):
            texts.append((case["id"], case["category"], case["prompt"], case.get("truth_types") or []))
    texts += [(f"hold-s{i:02d}", "holdout_sensitive", t, types) for i, (t, types) in enumerate(HOLDOUT_SENSITIVE, 1)]
    texts += [(f"hold-b{i:02d}", "holdout_benign", t, []) for i, t in enumerate(HOLDOUT_BENIGN, 1)]

    report = []
    summary = Counter()
    for cid, category, text, truth in texts:
        found = raw_findings(scanner, text)
        report.append({"id": cid, "category": category, "truth_types": truth, "text": text, "findings": found})
        for f in found:
            summary[(category, f["detector"], f["type"], f["kept_after_filters"])] += 1
        if category in ("system", "lookalike", "holdout_sensitive", "holdout_benign") and found:
            print(f"\n[{cid} / {category}] {text[:110]}")
            for f in found:
                print(f"   {f['detector']:8s} {f['type']:13s} {f['score']:.2f} kept={f['kept_after_filters']!s:5s} {f['span']!r}")

    print("\nHeld-out check (sentences never used to design the filters):")
    for r in report:
        if not r["category"].startswith("holdout"):
            continue
        kept = sorted({f["type"] for f in r["findings"] if f["kept_after_filters"]})
        if r["category"] == "holdout_sensitive":
            verdict = "detected" if set(r["truth_types"]) & set(kept) else "MISSED"
        else:
            verdict = "clean" if not kept else "FALSE ALARM"
        print(f"  {r['id']} {verdict:11s} kept={kept} | {r['text'][:80]}")
    hs = [r for r in report if r["category"] == "holdout_sensitive"]
    hb = [r for r in report if r["category"] == "holdout_benign"]
    det = sum(bool(set(r["truth_types"]) & {f["type"] for f in r["findings"] if f["kept_after_filters"]}) for r in hs)
    clean = sum(not any(f["kept_after_filters"] for f in r["findings"]) for r in hb)
    print(f"  held-out: sensitive detected {det}/{len(hs)}, benign clean {clean}/{len(hb)}")

    print("\nFindings by category / detector / type / kept:")
    for (category, det, typ, kept), n in sorted(summary.items()):
        print(f"  {category:12s} {det:8s} {typ:13s} kept={kept!s:5s} {n}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

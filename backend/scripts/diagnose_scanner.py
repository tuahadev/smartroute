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

    report = []
    summary = Counter()
    for cid, category, text, truth in texts:
        found = raw_findings(scanner, text)
        report.append({"id": cid, "category": category, "truth_types": truth, "text": text, "findings": found})
        for f in found:
            summary[(category, f["detector"], f["type"], f["kept_after_filters"])] += 1
        if category in ("system", "lookalike") and found:
            print(f"\n[{cid} / {category}] {text[:110]}")
            for f in found:
                print(f"   {f['detector']:8s} {f['type']:13s} {f['score']:.2f} kept={f['kept_after_filters']!s:5s} {f['span']!r}")

    print("\nFindings by category / detector / type / kept:")
    for (category, det, typ, kept), n in sorted(summary.items()):
        print(f"  {category:12s} {det:8s} {typ:13s} kept={kept!s:5s} {n}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

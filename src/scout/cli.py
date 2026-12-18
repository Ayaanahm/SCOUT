"""Command line: `scout evaluate`, `scout serve`, `scout score`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import DEFAULT_ROOT, load


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scout", description="Supply-chain disruption risk scoring")
    ap.add_argument("--data", default=str(DEFAULT_ROOT), help="SupplyGraph folder (scripts/fetch_data.sh)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="walk-forward evaluation; writes reports/evaluation.json")
    ev.add_argument("--out", default="reports/evaluation.json")
    sv = sub.add_parser("serve", help="live replay API and dashboard")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8040)
    sc = sub.add_parser("score", help="print the risk table for one replay day")
    sc.add_argument("--date", help="YYYY-MM-DD (default: first live day)")
    sc.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)

    if a.cmd == "evaluate":
        from .evaluate import report, walk_forward
        from .features import panel
        supply = load(a.data)
        r = report(walk_forward(panel(supply)))
        r["excluded_skus"] = supply.excluded
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))
        for part in ("tuning", "holdout"):
            print(f"\n{part} ({r[part]['rows']} scores, {r[part]['days']} days, shortfall rate {r[part]['shortfall_rate']:.0%})")
            print(f"  {'model':<12}{'ROC-AUC':>9}{'PR-AUC':>9}{'Brier':>8}{'top-5 hit':>11}")
            for m, v in r[part]["metrics"].items():
                print(f"  {m:<12}{v['roc_auc']:>9.3f}{v['pr_auc']:>9.3f}{v['brier']:>8.3f}{v['top5_precision']:>11.0%}")
        print(f"\nwrote {a.out}")
        return 0

    if a.cmd == "serve":
        import uvicorn

        from .server import create_app
        uvicorn.run(create_app(a.data), host=a.host, port=a.port, log_level="warning")
        return 0

    if a.cmd == "score":
        from .live import Live
        lv = Live(load(a.data))
        if a.date:
            import pandas as pd
            lv.seek(int(lv.supply.dates.get_loc(pd.Timestamp(a.date))))
        st = lv.state()
        print(f"{st['date']}: next-7-day shortfall risk, top {a.top}")
        for s in st["skus"][: a.top]:
            print(f"  {s['rank']:>2}. {s['sku']:<14}{s['risk']:>6.0%}  {s['why']}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

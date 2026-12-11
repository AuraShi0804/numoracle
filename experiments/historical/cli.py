"""Run the reused historical pipeline and its #92 diagnostic under the final source."""
import argparse
import signal
import time
from pathlib import Path

from experiments.counterexample import CampaignStop
from .runner import BudgetExpired, run_batch, write_json
from .sources import ensure_sources
from .supplement import rms_diagnostic


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--budget-sec', type=float, default=3300)
    ap.add_argument('--cases', default=None, help='comma-separated subset, e.g. liger1433')
    args = ap.parse_args(argv)
    out = Path(args.out)/'historical_bugs'
    started = time.monotonic()
    def budget(*_):
        raise BudgetExpired('Session budget exhausted; partial historical data retained')
    signal.signal(signal.SIGTERM, budget)
    def check_budget():
        if time.monotonic()-started >= args.budget_sec: budget()
    record = dict(complete=False, quick=args.quick, status='running')
    code = 0
    try:
        root = ensure_sources()
        cases = args.cases.split(',') if args.cases else None
        run_batch(root, out, quick=args.quick, cases=cases, budget_sec=max(0., args.budget_sec-(time.monotonic()-started)))
        if cases is None or 'liger92' in cases:
            rms_diagnostic(root, out, check_budget=check_budget)
        record.update(complete=True, status='completed study and separate RMS92 diagnostics')
    except BudgetExpired as e:
        record['status'] = str(e); code = 3
    except CampaignStop as e:
        record['status'] = str(e); code = 2
    finally:
        if out.exists():
            record['wall_sec'] = time.monotonic()-started
            write_json(out/'completion.json', record)
    raise SystemExit(code)


if __name__ == '__main__':
    main()

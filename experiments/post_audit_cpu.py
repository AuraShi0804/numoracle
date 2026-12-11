"""Reproduce T7/T10 CPU campaigns on an exported, locally audited source tree.

No Git history is fabricated: the upstream commit and exact local source hashes are
recorded separately. Existing campaign directories are never overwritten.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = '6eacd3dd50f57bc3cd69a9d1d8665737aa05dd87'


def source_manifest():
    records = {}
    for directory in ('numoracle', 'experiments', 'tests'):
        for path in sorted((ROOT / directory).rglob('*.py')):
            data = path.read_bytes()
            records[str(path.relative_to(ROOT))] = dict(
                bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                git_blob_sha1=hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest())
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', choices=('T7', 'T10_cpu_ablation'), required=True)
    parser.add_argument('--trials', type=int, default=200)
    parser.add_argument('--figure-seeds', type=int, default=20)
    parser.add_argument('--out-root', default=str(ROOT / 'results/post_audit_cpu'))
    args = parser.parse_args(argv)
    out = Path(args.out_root).resolve() / args.campaign
    out.mkdir(parents=True, exist_ok=False)
    sources = source_manifest()
    metadata = dict(
        upstream_repository='https://github.com/AuraShi0804/lowprec-oracle',
        upstream_commit=BASE_COMMIT,
        source_state='export of upstream commit plus local post-audit corrections; see exact hashes',
        campaign=args.campaign, command=sys.argv, trials=args.trials,
        figure_seeds=args.figure_seeds if args.campaign == 'T7' else None,
        seed='10000 + 97 * trial; families cycle gauss, t3, outlier, cancel',
        figure_seed='range(figure_seeds), unchanged original Figure 1 configurations',
        torch=torch.__version__, python=sys.version, platform=platform.platform(),
        torch_threads=torch.get_num_threads(),
        environment={key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        source_files=sources,
        original_results='preserved in results/T7 and results/T10_cpu_ablation',
        baseline_manifest='../baseline_source_manifest.json',
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), status='running')
    provenance = out / 'provenance.json'
    provenance.write_text(json.dumps(metadata, indent=2) + '\n')
    started = time.monotonic()
    try:
        if args.campaign == 'T7':
            from experiments import paper_tightness as campaign
            rows = campaign.acceptance_data(out, args.trials)
            figures = campaign.figure_data(out, args.figure_seeds)
            campaign.summarize(out, rows, figures, args.trials, args.figure_seeds, time.monotonic() - started)
            summary = out.parent / 'T7_summary.md'
            summary.write_text(
                '# Post-audit CPU refresh\n\n'
                'This refresh uses the source hashes in T7/provenance.json, including the audit corrections. '
                'Original campaign results are preserved. The inherited description below documents the '
                'unchanged original seeds, emulations, and measurement definitions; its earlier rule-acceptance '
                'wording is historical, and its gate status is not a new test result.\n\n' + summary.read_text())
            metadata['tightness_rows'], metadata['figure_rows'] = len(rows), len(figures)
        else:
            from experiments.t10 import cpu_ablation
            cpu_ablation.main(['--trials', str(args.trials), '--out', str(out), '--compare-archival-context'])
        after = source_manifest()
        changed_library = [path for path, value in sources.items()
                           if path.startswith('numoracle/') and after.get(path) != value]
        if changed_library:
            raise RuntimeError('Library source changed during campaign: ' + ', '.join(changed_library))
        metadata['status'] = 'complete'
    except BaseException as error:
        metadata['status'] = 'stopped'
        metadata['error'] = repr(error)
        raise
    finally:
        metadata['elapsed_seconds'] = time.monotonic() - started
        metadata['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        provenance.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"{args.campaign}: complete in {metadata['elapsed_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()

"""Separate the T10 v3 vLLM 'nondeterministic_kernel_output' events by their observed evidence.

The T10 v3 run compared its verdicts with the archived final G4 campaign on source 52e744ea (old tensor-core
charge). Three sessions on the same GPU are available for each event: the archived campaign (old charge), the v3 main
campaign (new charge) and the T10 v3 run (new charge). No session stored kernel outputs or output hashes. The old
and v3 main campaigns stored an error profile per output (the fraction of elements outside 310 tolerance levels and
the worst element at each, against two references), fingerprinted in error_profiles.csv; T10 stored only verdicts,
ratios and the bit-identical flag (mutant output == correct output, within that session).

Classes:
- consistent_with_wider_bound: identical error profile in the old and v3 main campaigns, the same bit-identical flag
  in all three sessions, both new-charge sessions agree with each other and differ from the archived verdict. This is
  what a wider bound on an unchanged output produces; without stored outputs it is not proof that T10's own output was
  unchanged.
- output_changed_between_sessions: the bit-identical flag differs between sessions, which can only happen if the
  mutant's or the correct kernel's output differs between them.

    python -m experiments.t10.classify_v3_changes
"""
import collections
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'results'
OLD = ROOT / 'final_runs/vllm_ssd/runs.csv'
NEW = ROOT / 'final_runs/vllm_ssd_v3/G4/runs.csv'
T10 = ROOT / 'T10/gpu/t10-v3_ablation_vllm_ssd_G4_4ab3fcda5b3b_20261006T233621Z'
KEYS = ('phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config', 'variant')


def key(r):
    return tuple(str(r.get(k, 'default')) for k in KEYS)


def flag(v):
    return {'1': True, 'True': True, '0': False, 'False': False}.get(v)


def profiles(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(key(r), {})[r['output']] = r['error_profile_sha256']
    return out


def main():
    p_old = profiles(OLD.parent / 'error_profiles.csv')
    p_new = profiles(NEW.parent / 'error_profiles.csv')
    old = {key(r): r for r in csv.DictReader(open(OLD))}
    new = {key(r): r for r in csv.DictReader(open(NEW))}
    t10 = {key(r): r for r in csv.DictReader(open(T10 / 'runs.csv')) if r['setting'] == 'full'}
    out, counts = [], collections.Counter()
    for e in csv.DictReader(open(T10 / 'nondeterministic_kernel_outputs.csv')):
        k = key(e)
        o, n, t = old[k], new[k], t10[k]
        vo = 'fail' if o['numoracle'] == '1' else 'pass'
        vn = 'fail' if n['numoracle'] == '1' else 'pass'
        vt = t['verdict']
        same_flag = flag(o['identical']) == flag(n['identical']) == flag(t['identical'])
        same_profile = p_old.get(k) is not None and p_old.get(k) == p_new.get(k)
        if not same_flag:
            c = 'output_changed_between_sessions'
        elif vn == vt and vo != vn and same_profile:
            c = 'consistent_with_wider_bound'
        else:
            c = 'unexplained'
        counts[c, e['variant'].split('#')[0][-2:] if c == 'output_changed_between_sessions' else f'{vo}->{vn}'] += 1
        out.append(dict(e, old_verdict=vo, v3_main_verdict=vn, t10_v3_verdict=vt, old_identical=o['identical'],
                        v3_main_identical=n['identical'], t10_v3_identical=t['identical'],
                        old_ratio=o['nm_ratio'], v3_main_ratio=n['nm_ratio'], t10_v3_ratio=t['ratio'],
                        same_error_profile_old_vs_v3_main=same_profile, cause=c))
    with open(T10 / 'nondeterministic_events_classified.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for (c, d), v in sorted(counts.items()):
        print(f'{v:4d}  {c}  {d}')


if __name__ == '__main__':
    main()

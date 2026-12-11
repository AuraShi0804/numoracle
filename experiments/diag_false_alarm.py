"""Re-run the *correct* Liger kernels on every instance of the mutation run and print full details of every numoracle
(certified) flag: which check failed, the element, the exact value, the bound and its parts, and whether the kernel
output is reproducible across 3 launches.

    python -m experiments.diag_false_alarm --device cuda [--ops rms_norm] [--dtypes bf16]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from experiments import liger_loader as LL                        # noqa: E402
from experiments import liger_subjects as LS                      # noqa: E402
from experiments.oracles import bits_equal as _bits_equal, unravel as _unravel  # noqa: E402
from numoracle.check import check                                 # noqa: E402
from numoracle.shadow import lam_N                                # noqa: E402

DELTA = 1e-6


def _parts(S, idx):
    N = S.numel()
    return dict(v=float(S.v[idx]), D=float(S.D[idx]), Wt=float(S.Wt()[idx]), R=float(S.R()[idx]),
                lam=lam_N(N, DELTA), B=float(S.bound(N, DELTA)[idx]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--ops", default="")
    ap.add_argument("--dtypes", default="bf16,fp16,fp32")
    ap.add_argument("--liger-dir", default="third_party/Liger-Kernel")
    a = ap.parse_args(argv)
    src = LL.ensure_checkout(a.liger_dir)
    ops = a.ops.split(",") if a.ops else list(LL.OPS)
    n_runs, n_flag, top = 0, 0, []
    for seed in range(a.seeds):
        kind = LS.KINDS[seed % len(LS.KINDS)]
        for op in ops:
            mod = LL.load_op(src, op)
            for dt in a.dtypes.split(","):
                for shape in LS.SHAPES[op]:
                    inp = LS.make_inputs(op, shape, dt, seed, kind, a.device)
                    nref = LS.numoracle_ref(op, inp)
                    outs = {k: v.detach().clone() for k, v in LS.run_kernel(mod, op, inp, LL.scalar).items()}
                    n_runs += 1
                    for name, o in outs.items():
                        S = nref[name]
                        rep = check(o.double(), S)
                        top.append((rep["ratio"], op, dt, shape, kind, seed, name))
                        if rep["certified"]["verdict"] == "pass":
                            continue
                        n_flag += 1
                        same = []
                        for _ in range(3):
                            again = LS.run_kernel(mod, op, inp, LL.scalar)[name].detach().clone()
                            same.append(_bits_equal(again, o))
                        print(f"\n=== FLAG {op} {dt} shape={'x'.join(map(str, shape))} data={kind} seed={seed} output={name} "
                              f"dtype={o.dtype}; reproducible over 3 re-launches: {same}")
                        for c in rep["certified"]["details"]["checks"]:
                            d = c["details"]
                            print(f"  {c['check']}: {c['verdict']}  " +
                                  ", ".join(f"{k}={d[k]}" for k in ("N", "C", "lam", "max_ratio", "n_fail", "n_exact",
                                                                     "n_allowed_flips", "n_disallowed") if k in d))
                            for row in (d.get("failures") or d.get("disallowed") or [])[:5]:
                                print("    ", row)
                        ob = o.double()
                        err = (ob - S.v).abs() / S.bound(S.numel(), DELTA).clamp_min(1e-300)
                        i = int(err.flatten().argmax())
                        idx = tuple(_unravel(i, tuple(o.shape)))
                        print(f"  worst element {idx}: kernel={float(ob[idx])!r}  |o-v|/B={float(err.flatten()[i]):.4f}")
                        print(f"    output bound parts: {_parts(S, idx)}")
                        if S.pre is not None:
                            print(f"    pre-rounding parts: {_parts(S.pre, idx)}")
                        print(f"    neighbouring elements in the same row (kernel, exact): "
                              f"{[(float(ob[idx[:-1] + (j,)]), float(S.v[idx[:-1] + (j,)])) for j in range(max(0, idx[-1] - 2), min(o.shape[-1], idx[-1] + 3))] if o.dim() else []}")
                    del inp, nref, outs
        print(f"[diag] seed {seed} done: {n_runs} correct-kernel runs, {n_flag} flagged outputs", flush=True)
    top.sort(key=lambda t: -t[0])
    print("\nlargest check_max ratios on correct kernels:")
    for t in top[:10]:
        print("  ", f"{t[0]:.4f}", *t[1:])
    print(f"\n[diag] total: {n_runs} correct-kernel runs, {n_flag} flagged outputs")


if __name__ == "__main__":
    main()

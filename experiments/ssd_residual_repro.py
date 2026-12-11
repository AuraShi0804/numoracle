"""Minimal reproduction of the residual Mamba2 SSD bug that remained after vLLM PR #21783 (fixed upstream by PR #23279).

In continuous batching with initial states, _state_passing_fwd_kernel (vLLM 46ae7f66, post-#21783) resets the running
state to a sequence's initial state when a new sequence ends a chunk, and then multiplies it by exp(dA_cs_last) of the
WHOLE chunk. When that sequence starts inside the chunk (at offset s > 0), the decay must only cover the rows from s on:
exp(dA_cs_last - dA_cs[s - 1]). The initial state therefore enters every later chunk of that sequence too strongly
decayed, by the extra factor exp(sum of dA over the chunk rows before s). Outputs inside the starting chunk are right
(the scan kernel handles them with chunk_offsets), so the bug needs a sequence that (1) has a nonzero initial state,
(2) starts inside a chunk and (3) continues past the end of that chunk.

    python -m experiments.ssd_residual_repro [--device cpu|cuda] [--out results/ssd_residual_bug.md]

Commits: 1891a265 (pre-#21783), 46ae7f66 (post-#21783, the "correct" kernel of Task 2b), e0413141 (post-#23279).
References: float64 sequential recurrence h_t = exp(dt_t A) h_{t-1} + dt_t x_t B_t^T, y_t = h_t C_t per sequence; and the
same recurrence with the bug's extra decay ("bug model").
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from experiments import vllm_loader as VL           # noqa: E402

PR23279_SHA = "e041314184e3b1c4d797b2b025a5a9f54ade5a00"
COMMITS = [("pre-#21783 1891a265", VL.BASE_SHA), ("post-#21783 46ae7f66", VL.FIX_SHA), ("post-#23279 e0413141", PR23279_SHA)]
TD = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def recurrence(X, dt, A, B, C, cu, init, G, cs, bug=False):
    """float64 recurrence per sequence; bug=True adds the extra decay of the initial-state contribution when the
    sequence enters the chunk after the one it started in (mid-chunk starts only)."""
    L, H, P = X.shape
    rep = H // G
    Y = torch.zeros(L, H, P, dtype=torch.float64)
    fin = []
    dA = dt.double() * A.double()
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        h = init[i].double().clone()
        ic = init[i].double().clone()                 # decayed initial-state part of h
        c0 = s // cs
        for t in range(s, e):
            if bug and s % cs and t == (c0 + 1) * cs:
                extra = torch.exp(dA[c0 * cs:s].sum(0))
                h = h + (extra - 1)[:, None, None] * ic
                ic = ic * extra[:, None, None]
            a = torch.exp(dA[t])
            ic = ic * a[:, None, None]
            Bt = B[t].double().repeat_interleave(rep, 0)
            Ct = C[t].double().repeat_interleave(rep, 0)
            h = h * a[:, None, None] + dt[t].double()[:, None, None] * X[t].double()[:, :, None] * Bt[:, None, :]
            Y[t] = (h * Ct[:, None, :]).sum(-1)
        fin.append(h)
    return Y, torch.stack(fin)


def run(mod, ci_fn, X, dt, A, B, C, lens, cs, init, device):
    L = sum(lens)
    cu = torch.tensor((0,) + tuple(lens)).cumsum(0)
    seq_idx = torch.zeros(1, L, dtype=torch.int32)
    for i in range(len(lens)):
        seq_idx[0, cu[i]:cu[i + 1]] = i
    ci, co = ci_fn(cu, cs, int(cu[-1]))
    d = lambda t: t.to(device)
    Y = torch.empty(1, L, *X.shape[1:], dtype=X.dtype, device=device)
    st = mod.mamba_chunk_scan_combined(d(X[None]), d(dt[None]), d(A), d(B[None]), d(C[None]), cs, D=None,
                                       cu_seqlens=d(cu), seq_idx=d(seq_idx), chunk_indices=d(ci), chunk_offsets=d(co),
                                       return_varlen_states=True, initial_states=d(init), out=Y)
    return Y[0].double().cpu(), st.double().cpu()


def minimal(mods, ci_fn, device, L):
    """Deterministic toy: 1 head, headdim 2, dstate 2, chunk 16; sequence 0 = 12 tokens (zero initial state), sequence 1 =
    8 tokens starting at row 12 with initial state 1; every token has dt = 0.1, x = B = C = 1, A = -1 (dA = -0.1)."""
    cs, lens, H, P, N = 16, (12, 8), 1, 2, 2
    T = sum(lens)
    X = torch.ones(T, H, P)
    dt = torch.full((T, H), 0.1)
    A = -torch.ones(H)
    B = torch.ones(T, 1, N)
    C = torch.ones(T, 1, N)
    init = torch.zeros(2, H, P, N)
    init[1] = 1.0
    cu = [0, 12, 20]
    ex, exs = recurrence(X, dt, A, B, C, cu, init, 1, cs)
    bm, bms = recurrence(X, dt, A, B, C, cu, init, 1, cs, bug=True)
    outs = {name: run(m, ci_fn, X, dt, A, B, C, lens, cs, init, device) for name, m in mods.items()}
    L += ["## 1. Minimal case (fp32)", "",
          "chunk_size 16; sequence 0: rows 0-11, initial state 0; sequence 1: rows 12-19 (starts at offset 12 of chunk 0, "
          "continues into chunk 1), initial state 1 (all entries); every token: dt = 0.1, A = -1, x = B = C = 1; 1 head, "
          "headdim 2, dstate 2. y of sequence 1 (headdim 0); exact = float64 recurrence; bug model = the same recurrence "
          "with the initial state decayed over the whole chunk 0 (extra factor exp(-1.2) = 0.301) when entering chunk 1.", "",
          "| row | position in seq 1 | chunk | exact | bug model | " + " | ".join(mods) + " |",
          "|---|---|---|---|---|" + "---|" * len(mods)]
    for t in range(12, 20):
        L.append(f"| {t} | {t - 12} | {t // cs} | {float(ex[t, 0, 0]):.6f} | {float(bm[t, 0, 0]):.6f} | " +
                 " | ".join(f"{float(o[0][t, 0, 0]):.6f}" for o in outs.values()) + " |")
    L += ["", "Final state of sequence 1 (entry [0, 0, 0]): exact " + f"{float(exs[1, 0, 0, 0]):.6f}, bug model "
          f"{float(bms[1, 0, 0, 0]):.6f}, " + ", ".join(f"{n} {float(o[1][1, 0, 0, 0]):.6f}" for n, o in outs.items()), ""]


LAYOUTS = [((500, 300), "seq 1 starts at offset 244 of chunk 1 (12 rows left), continues 288 rows"),
           ((300, 500), "seq 1 starts at offset 44 of chunk 1, continues into chunks 2-3"),
           ((100, 412), "seq 1 starts at offset 100 of chunk 0, continues into chunk 1"),
           ((300, 200), "seq 1 starts at offset 44 and ends inside chunk 1 (control: no later chunk)"),
           ((256, 300), "seq 1 starts on a chunk boundary (control)")]


def table(mods, ci_fn, device, dtypes, L, slow=False, layouts=LAYOUTS):
    """Random inputs as in vLLM's test (A = -exp(U(0,1)), dt = softplus(N(0,1) - 4): dA ~ -0.03 per token), or with
    slow=True Mamba2-like long-memory heads (dt log-uniform in [1e-3, 1e-2], A = -1: dA ~ -0.001..-0.01 per token);
    x, B, C ~ N(0,1), initial states 0.5 N(0,1); Mamba2-like sizes."""
    cs, H, P, N, G = 256, 8, 64, 128, 1
    if slow:
        L += ["## 3. Long-memory heads (dt log-uniform in [1e-3, 1e-2], A = -1)", "",
              "Real Mamba2 models have heads whose dA = dt A is ~-1e-3 per token (dt down to 1e-3, A = -exp(A_log) "
              "down to -1): their state, and so the initial-state error, persists over thousands of tokens. Same sizes "
              "and columns as section 2.", ""]
    else:
        L += ["## 2. Mamba2-like sizes (random inputs as in vLLM's test)", "",
              f"chunk_size {cs}, nheads {H}, headdim {P}, dstate {N}, ngroups {G}; initial states 0.5 N(0,1) for every "
              "sequence. err = max |y - exact| over the rows of sequence 1 after its first chunk, relative to max |y| of "
              "sequence 1; state err = max |varlen state - exact| / max |exact state| of sequence 1; bug model err = the "
              "same for the float64 bug model (how well it explains the kernel).", ""]
    L += [
          "| layout | dtype | " + " | ".join(f"{n}: err / state err" for n in mods) + " | post-#21783 vs bug model |",
          "|---|---|" + "---|" * len(mods) + "---|"]
    for lens, what in layouts:
        for dtn in dtypes:
            dt_ = TD[dtn]
            Lt = sum(lens)
            g = torch.Generator().manual_seed(7)
            if slow:
                A = -torch.ones(H).to(dt_)
                dtv = (10 ** (-3 + torch.rand(1, H, generator=g))).expand(Lt, H).contiguous().to(dt_)
                torch.randn(Lt, H, generator=g)                       # keep the generator stream aligned
            else:
                A = (-torch.exp(torch.rand(H, generator=g))).to(dt_)
                dtv = torch.nn.functional.softplus(torch.randn(Lt, H, generator=g) - 4).to(dt_)
            X = torch.randn(Lt, H, P, generator=g).to(dt_)
            B = torch.randn(Lt, G, N, generator=g).to(dt_)
            C = torch.randn(Lt, G, N, generator=g).to(dt_)
            init = (0.5 * torch.randn(len(lens), H, P, N, generator=g)).to(dt_)     # input dtype, as in vLLM
            cu = [0, lens[0], Lt]
            ex, exs = recurrence(X, dtv, A, B, C, cu, init, G, cs)
            bm, _ = recurrence(X, dtv, A, B, C, cu, init, G, cs, bug=True)
            s1 = slice(cu[1], cu[2])
            after = slice(max(cu[1], (cu[1] // cs + 1) * cs), cu[2])
            ymax = float(ex[s1].abs().max())
            smax = float(exs[1].abs().max())
            cells, vs_bug = [], ""
            for name, m in mods.items():
                y, st = run(m, ci_fn, X, dtv, A, B, C, lens, cs, init, device)
                e = float((y[after] - ex[after]).abs().max()) / ymax if after.start < after.stop else 0.0
                es = float((st[1] - exs[1]).abs().max()) / smax
                cells.append(f"{e:.2e} / {es:.2e}")
                if name.startswith("post-#21783") and after.start < after.stop:
                    vs_bug = f"{float((y[after] - bm[after]).abs().max()) / ymax:.2e}"
            L.append(f"| {lens[0]}+{lens[1]} ({what}) | {dtn} | " + " | ".join(cells) + f" | {vs_bug or 'n/a'} |")
    L.append("")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--vllm-dir", default="third_party")
    ap.add_argument("--dtypes", default="fp32,bf16")
    ap.add_argument("--out", default="results/ssd_residual_bug.md")
    a = ap.parse_args(argv)
    if a.device == "cpu":
        os.environ.setdefault("TRITON_INTERPRET", "1")
    t0 = time.time()
    mods = {}
    for name, sha in COMMITS:
        root = VL.ensure_checkout(a.vllm_dir, sha)
        mods[name] = VL.load_ssd(root, tag="repro_" + sha[:8])
    ci_fn = VL.chunk_indices_offsets_fn(VL.ensure_checkout(a.vllm_dir, VL.FIX_SHA))
    L = ["# Residual bug of the post-#21783 Mamba2 SSD kernels (fixed upstream by vLLM PR #23279)", "",
         f"Generated by `python -m experiments.ssd_residual_repro` on {a.device}"
         f"{' (Triton CPU interpreter)' if os.environ.get('TRITON_INTERPRET') == '1' else ''}.", ""]
    minimal(mods, ci_fn, a.device, L)
    table(mods, ci_fn, a.device, a.dtypes.split(","), L)
    table(mods, ci_fn, a.device, ["fp32", "bf16"], L, slow=True, layouts=LAYOUTS[:3] + LAYOUTS[4:])
    L.append(f"Elapsed {time.time() - t0:.0f} s.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

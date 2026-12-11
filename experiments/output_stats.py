"""Per-output tolerance sufficient statistics and auditable worst elements (no oracle rule changes).

f(t) = max_i (|o_i-r_i| - t|r_i|), c = max_i |o_i-r_i|/(1+|r_i|).
Statistics use float64; each grid point and the diagonal retain their own argmax.
This also retains the old per-run maxima through aggregate().
"""
import math

import numpy as np
import torch

from experiments.oracles import RTOL_GRID, TOL_REFS, _err

SAFETY_FACTORS = (1, 2, 4, 8, 16)
# Fixed before the campaign. Extra points allow both atol and rtol to be scaled exactly.
FAIR_RTOL_GRID = np.concatenate([[0.0], np.logspace(-9, 0, 37)])
ATOL_GRID = np.concatenate([[0.0], np.logspace(-12, 3, 61)])
OUTPUT_RTOL_GRID = np.unique(np.concatenate([RTOL_GRID] + [FAIR_RTOL_GRID * s for s in SAFETY_FACTORS]))


def by_output(outs, tref, nref, *, audit=False, grid=OUTPUT_RTOL_GRID, chunk=1 << 21):
    """Return one independent record per output, with optional correct/equivalent-run witnesses."""
    records = []
    for name, o in outs.items():
        n = o.numel()
        fs, cs, indexes, witnesses = [], [], [], []
        ob = o.detach().double().reshape(-1)
        tv = tref[name].detach().double().reshape(-1)
        sv = nref[name].v.detach().double().reshape(-1)
        bounds = nref[name].bound().reshape(-1) if audit else None
        for ref in TOL_REFS:
            e, a = _err(o, (tref[name] if ref == "torch" else nref[name].v).to(o.device))
            t = torch.as_tensor(grid, dtype=torch.float64, device=e.device)
            best = torch.full(t.shape, -math.inf, dtype=torch.float64, device=e.device)
            idx = torch.zeros(t.shape, dtype=torch.int64, device=e.device)
            rows = max(1, chunk // len(grid))
            for start in range(0, n, rows):
                block = e[start:start + rows, None] - a[start:start + rows, None] * t[None, :]
                val, bi = block.max(0)
                improve = val > best
                idx = torch.where(improve, bi + start, idx)
                best = torch.maximum(best, val)
            diagonal = e / (1 + a)
            ci = int(diagonal.argmax()) if n else 0
            cs.append(float(diagonal[ci]) if n else 0.0)
            fs.append(best.cpu().numpy())
            ii = torch.cat([idx, torch.tensor([ci], device=idx.device)])
            indexes.append(ii.cpu().numpy())
            if audit and n:
                witnesses.append(torch.stack([ob[ii], tv[ii], sv[ii], bounds[ii]], -1).cpu().numpy())
        records.append(dict(output=name, shape=tuple(o.shape), f=np.stack(fs), c=np.asarray(cs),
                            index=np.stack(indexes), witness=np.stack(witnesses) if audit and n else None))
    return records


def aggregate(records, grid=OUTPUT_RTOL_GRID):
    """Backward-compatible per-run statistics on RTOL_GRID, derived from the same output records."""
    pos = np.searchsorted(grid, RTOL_GRID)
    assert np.array_equal(grid[pos], RTOL_GRID)
    return np.max([r['f'][:, pos] for r in records], axis=0), np.max([r['c'] for r in records], axis=0)


class OutputStatistics:
    def __init__(self):
        self.rows = []
        self.audit_rows = []
        self.witnesses = []

    def append(self, run_id, records):
        for rec in records:
            row = dict(rec, run_id=run_id)
            witness = row.pop('witness')
            if witness is not None:
                self.audit_rows.append(len(self.rows))
                self.witnesses.append(witness)
            self.rows.append(row)

    def save(self, path):
        n, g = len(self.rows), len(OUTPUT_RTOL_GRID)
        np.savez_compressed(
            path, schema_version=np.array(1), grid=OUTPUT_RTOL_GRID, refs=np.array(TOL_REFS),
            run_id=np.array([r['run_id'] for r in self.rows], dtype=np.int64),
            output=np.array([r['output'] for r in self.rows], dtype='U32'),
            shape=np.array(['x'.join(map(str, r['shape'])) for r in self.rows], dtype='U80'),
            f=np.stack([r['f'] for r in self.rows]) if n else np.empty((0, 2, g)),
            c=np.stack([r['c'] for r in self.rows]) if n else np.empty((0, 2)),
            index=np.stack([r['index'] for r in self.rows]) if n else np.empty((0, 2, g + 1), dtype=np.int64),
            audit_row=np.array(self.audit_rows, dtype=np.int64),
            witness=np.stack(self.witnesses) if self.witnesses else np.empty((0, 2, g + 1, 4)),
        )

"""T6: reproducible reference LOC and GPU timing, without changing oracle mathematics.

CPU: python -m experiments.cost --device cpu --out results/
GPU: python -m experiments.cost --device cuda --out <one fresh Liger campaign directory>
"""
import argparse
import ast
import csv
import io
import json
import signal
import statistics
import time
import tokenize
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def executable_lines(source):
    """Physical source lines with code tokens, excluding blank lines, comments and docstrings."""
    tree = ast.parse(source)
    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            expr = node.body[0]
            if isinstance(expr, ast.Expr) and isinstance(expr.value, ast.Constant) and isinstance(expr.value.value, str):
                doc.update(range(expr.lineno, expr.end_lineno + 1))
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    return {line for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type not in skip
            for line in range(t.start[0], t.end[0]+1) if line not in doc}


def function_loc(source, name):
    """Direct and transitive same-file helper LOC; no package/core propagation code is charged to references."""
    tree = ast.parse(source)
    funcs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    code = executable_lines(source)
    def lines(n): return set(range(n.lineno, n.end_lineno+1)) & code
    direct = lines(funcs[name])
    seen, pending, all_lines = set(), [name], set()
    while pending:
        current = pending.pop()
        if current in seen: continue
        seen.add(current)
        node = funcs[current]
        all_lines |= lines(node)
        pending += [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id in funcs and n.func.id not in seen]
    return len(direct), len(all_lines), sorted(seen-{name})


def write_loc(out):
    rows = []
    paths = sorted((ROOT/'numoracle/refs').glob('*.py')) + [ROOT/'experiments/liger_subjects.py', ROOT/'experiments/vllm_ssd_subjects.py']
    for path in paths:
        source = path.read_text()
        for node in ast.parse(source).body:
            if not isinstance(node, ast.FunctionDef): continue
            if path.parent.name == 'refs':
                if node.name.startswith('_') or node.name in ('rotate_half', 'causal_mask'): continue
                scope = 'generic'
            else:
                if not node.name.startswith('ref_'): continue
                scope = 'liger' if 'liger' in path.name else 'vllm_ssd'
            direct, total, helpers = function_loc(source, node.name)
            rows.append(dict(scope=scope, reference=node.name, file=str(path.relative_to(ROOT)),
                             direct_loc=direct, with_helpers_loc=total, helpers=';'.join(helpers)))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out/'t6_reference_loc.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    return rows


def summarize(out, loc, timing=None, status='GPU measurements pending'):
    out = Path(out)
    meta_path = out/'meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    session_path = out/'session.json'
    session = json.loads(session_path.read_text()) if session_path.exists() else {}
    done = meta.get('done', {})
    full_gpu = (meta.get('subject') == 'liger' and not meta.get('interpreter', True)
                and done.get('main') == meta.get('seeds') and meta.get('seeds', 0) >= 20
                and done.get('tune') == len(meta.get('tune_seeds', []))
                and (not meta.get('degen_ops') or done.get('degen') == meta.get('degen_seeds'))
                and meta.get('n_shapes') == 4 and set(meta.get('dtypes', [])) == {'bf16', 'fp16', 'fp32'}
                and set(meta.get('ops', [])) == {'rms_norm', 'layer_norm', 'swiglu', 'geglu', 'cross_entropy', 'rope'}
                and not meta.get('stopped'))
    lines = ['已生成每个 reference 的有效代码行数，注释、空行和文档字符串不计入。',
             '直接代码与含共享 helper 的代码分别计数，避免混淆实现成本。',
             'GPU 计时分开记录 kernel、reference 构建、逐输出检查和全部输出检查。',
             '当前 GPU 计时状态：' + status + '。',
             '完整实验时长只从同一次 GPU campaign 的原始元数据读取，CPU 时长不代替 GPU。', '',
             '# T6: reference complexity and measurement cost', '',
             'Source: `t6_reference_loc.csv`; when available, `t6_timing_runs.csv`, `t6_timing.csv`, `t6_audit.csv`, `meta.json`, `session.json`.',
             'LOC counts physical lines containing Python code tokens within each reference function, excluding',
             'comments, blank lines and docstrings. Function signatures count. Same-file helpers are counted transitively',
             'and uniquely within each reference; shared helpers can therefore appear in multiple per-reference totals.',
             'Global constants, input generators, adapters and core numoracle rule implementations are excluded.', '',
             '| scope | reference | direct LOC | with helpers |', '|---|---|---:|---:|']
    for r in loc: lines.append(f"| {r['scope']} | {r['reference']} | {r['direct_loc']} | {r['with_helpers_loc']} |")
    lines += ['', '## Timing protocol', '',
              'Warm up first. Prepare/reset mutable inputs outside the event interval. CUDA events measure the complete',
              'subject forward/backward invocation, including its internal reductions and dispatch gaps, excluding harness',
              'input copies. This is device elapsed time, not a sum of isolated kernel instructions.',
              'Check times are synchronized host wall latency: they include Python work, launches and readbacks required',
              'by the usable oracle. Reference construction is measured separately and excluded from check-only latency.',
              'For each output, divide its check wall time by the same full subject invocation; the `ALL` row measures',
              'checking all outputs together. Preserve every timing sample and report medians of paired ratios.',
              'No across-seed evidence is pooled into the statistical check. Timing medians are descriptive, not confidence intervals.', '']
    if timing:
        lines += ['| op | dtype | config | output | samples | median kernel µs | median check µs | median ratio |',
                  '|---|---|---|---|---:|---:|---:|---:|']
        for r in timing:
            lines.append(f"| {r['subject']} | {r['dtype']} | {r['config']} | {r['output']} | {r['samples']} | {r['kernel_us']:.5g} | {r['check_us']:.5g} | {r['check_over_kernel']:.5g} |")
    else:
        lines += ['GPU timings are pending; no estimate is substituted for measurements.']
    lines += ['', '## Full Liger campaign wall time', '']
    if full_gpu:
        lines.append(f"Campaign including result generation: {meta.get('campaign_wall_sec', 'not recorded')} seconds.")
        lines.append(f"Run phases before report generation: {meta.get('elapsed_min', 'not recorded')} minutes.")
        if session: lines.append(f"Whole session elapsed at latest checkpoint: {session.get('wall_sec', 'not recorded')} seconds.")
    else:
        lines.append('Pending a complete GPU run. This directory is absent, CPU-only, partial, or a smoke run.')
    (out/'T6_summary.md').write_text('\n'.join(lines)+'\n')


def benchmark(out, *, quick=False, repeats=5, budget_sec=240, liger_dir='third_party/Liger-Kernel'):
    import torch
    from experiments.liger_subjects import Liger
    from experiments.counterexample import save_witness
    from experiments.provenance import source_provenance
    from experiments.oracles import evaluate, ORACLES, unravel
    from numoracle.check import certified_bound, check_kernel, check_max, check_rounded, check_moment, check_flips
    if not torch.cuda.is_available(): raise RuntimeError('GPU timing requires CUDA; do not substitute CPU measurements')
    out = Path(out)
    if (out/'t6_timing_runs.csv').exists(): raise FileExistsError('Timing results already exist; choose a new directory')
    subj = Liger(SimpleNamespace(liger_dir=liger_dir, ce_reductions='mean,none'))
    lib_tol = subj.lib_tol()
    torch.cuda.synchronize()
    started = time.monotonic()
    rows, audit, stopped = [], [], ''
    def interrupted(signum, frame):
        raise TimeoutError('timing interrupted: incomplete timing grid')
    old_handler = signal.signal(signal.SIGTERM, interrupted)
    def wall(fn):
        torch.cuda.synchronize(); start = time.perf_counter_ns()
        fn(); torch.cuda.synchronize()
        return (time.perf_counter_ns()-start)/1000
    def clone(inp): return {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in inp.items()}
    try:
        for op in subj.ops:
            module = subj.load(op, None)
            for dt in (['bf16'] if quick else ['bf16', 'fp16', 'fp32']):
                for config in subj.configurations(op):
                    for shape0 in subj.shapes[op][:1 if quick else 4]:
                        shape = subj.configured_shape(op, shape0, config)
                        for seed in range(1 if quick else 3):
                            if time.monotonic()-started >= budget_sec:
                                raise TimeoutError('timing budget reached; incomplete timing grid')
                            inp = subj.make_inputs(op, shape, dt, 6000+seed, subj.kinds[seed%3], 'cuda')
                            subj.configure_inputs(op, inp, config)
                            torch.cuda.synchronize()
                            start = time.perf_counter_ns()
                            refs = subj.numoracle_ref(op, inp)
                            torch.cuda.synchronize()
                            setup_us = (time.perf_counter_ns()-start)/1000
                            outputs = subj.run_kernel(module, op, inp)
                            context = dict(subject=op, dtype=dt, shape='x'.join(map(str, shape)), config=config,
                                           seed=6000+seed, data=subj.kinds[seed%3], phase='cost', variant='correct')
                            flags, details = evaluate(dt, subj.reduction_length(op, shape), outputs,
                                                  subj.torch_ref(op, inp), refs, lib_tol.get(op, {}))
                            for name, detail in details.items():
                                for oracle in ORACLES:
                                    verdict = detail[oracle]
                                    if verdict is not None and not verdict[0]:
                                        idx = unravel(verdict[1], outputs[name].shape)
                                        audit.append(dict(**context, oracle=oracle, output=name, index=idx,
                                                          kernel=float(outputs[name][idx]),
                                                          torch_ref=float(detail['_ref'][idx]), exact=float(refs[name].v[idx]),
                                                          bound=float(certified_bound(refs[name], delta=detail['_nm']['delta'],
                                                                                     N=detail['_nm']['N_tot'])[idx]), score=verdict[2]))
                            if flags['numoracle']:
                                save_witness(out, dict(subject=op, dtype=dt, shape=shape, config=config, seed=6000+seed,
                                                       data=subj.kinds[seed%3], phase='cost', variant='correct'), inp, outputs, refs)
                                raise RuntimeError('STOP: correct-kernel certified failure during timing; reviewer audit required')
                            for _ in range(3):
                                subj.run_kernel_timed(module, op, clone(inp))
                                for k, o in outputs.items(): check(o.double(), refs[k])
                            for replicate in range(repeats):
                                prepared = clone(inp); torch.cuda.synchronize()
                                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                a.record(); subj.run_kernel_timed(module, op, prepared); b.record(); b.synchronize()
                                kernel_us = a.elapsed_time(b)*1000
                                common = dict(subject=op, dtype=dt, config=config, shape='x'.join(map(str, shape)), seed=6000+seed,
                                              replicate=replicate, kernel_us=kernel_us, reference_build_us=setup_us)
                                for name, output in list(outputs.items())+[('ALL', None)]:
                                    pairs = list(outputs.items()) if name == 'ALL' else [(name, output)]
                                    # ALL measures the actual whole-kernel API; individual rows isolate one output.
                                    all_check = lambda: check_kernel({k: (o.double(), refs[k]) for k, o in pairs})
                                    max_check = lambda: [check_max(o.double(), refs[k]) for k, o in pairs]
                                    rounded_check = lambda: [check_rounded(o.double(), refs[k]) for k, o in pairs if refs[k].pre is not None]
                                    statistical = lambda: [(check_moment(o.double(), refs[k]),
                                                           check_flips(o.double(), refs[k]) if refs[k].pre is not None else None)
                                                          for k, o in pairs]
                                    check_us = wall(all_check)
                                    rows.append(dict(**common, output=name, check_us=check_us,
                                                     check_max_us=wall(max_check), check_rounded_us=wall(rounded_check),
                                                     statistical_us=wall(statistical), check_over_kernel=check_us/kernel_us))
    except TimeoutError as error:
        stopped = str(error)
    except Exception as error:
        stopped = 'blocked: ' + str(error)
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        with open(out/'t6_audit.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(audit[0]) if audit else ['oracle'], lineterminator='\n')
            w.writeheader(); w.writerows(audit)
        if rows:
            with open(out/'t6_timing_runs.csv', 'w', newline='') as f:
                w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
        (out/'t6_timing_meta.json').write_text(json.dumps(dict(**source_provenance(), device=torch.cuda.get_device_name(),
            torch=torch.__version__, cuda=torch.version.cuda, repeats=repeats, quick=quick, stopped=stopped,
            elapsed_sec=time.monotonic()-started), indent=2)+'\n')
    grouped = defaultdict(list)
    for r in rows: grouped[tuple(r[k] for k in ('subject','dtype','config','output'))].append(r)
    summary = []
    for key, samples in sorted(grouped.items()):
        r = dict(zip(('subject','dtype','config','output'), key), samples=len(samples))
        r.update({k: statistics.median(s[k] for s in samples) for k in
                  ('kernel_us','check_us','check_max_us','check_rounded_us','statistical_us','check_over_kernel','reference_build_us')})
        summary.append(r)
    if summary:
        with open(out/'t6_timing.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n');w.writeheader();w.writerows(summary)
    return summary, stopped or 'measured'


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/')
    ap.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--budget-sec', type=float, default=240)
    a=ap.parse_args(argv)
    loc=write_loc(a.out)
    timing, status = benchmark(a.out, quick=a.quick, repeats=a.repeats, budget_sec=a.budget_sec) if a.device=='cuda' else (None, 'pending')
    summarize(a.out,loc,timing,status)
    print(f'[cost] wrote {a.out}/T6_summary.md; GPU timing: {status}')


if __name__=='__main__': main()

"""GPU batch and transparent reporting. Errors/skips are never counted as passes."""
import csv
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path
import time
import traceback
import numpy as np
import torch
import triton
import numoracle
import numoracle.shadow as no
from numoracle import formats
from . import subjects as sub, stats, upstream
from .loaders import load_pair
from .sources import ARCHIVE_SHA256
from experiments.counterexample import CampaignStop, save_witness
from experiments.provenance import source_provenance
from numoracle.check import certified_bound

CASES=['liger1329','liger1498','liger1433','unsloth10616','unsloth10617','liger986','liger92']
DELTA=1e-6


class BudgetExpired(BaseException):
    """A partial run is preserved and is never marked paper-ready."""
    pass


def serial(x):
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    if isinstance(x,torch.Tensor):return serial(x.detach().cpu().tolist())
    if isinstance(x,np.generic):return serial(x.item())
    if isinstance(x,float) and not math.isfinite(x):return str(x)
    if isinstance(x,(str,int,float,bool)) or x is None:return x
    return str(x)


def write_json(path,x):Path(path).write_text(json.dumps(serial(x),ensure_ascii=False,indent=2))


def append_json(path,x):
    with Path(path).open('a') as f:f.write(json.dumps(serial(x),ensure_ascii=False)+'\n')


def csv_write(path,rows):
    keys=sorted({k for r in rows for k in r})
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(serial(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def variant(spec):
    # Non-tuned hyperparameters: separate RMS contracts and JSD beta, pool CE stress caps/shapes.
    return ('gemma' if spec.get('gemma') else 'llama') if 'gemma' in spec else ('beta='+str(spec['beta']) if 'beta' in spec else 'default')


def group(record):return (record['case'],record['dtype'],record['mode'],record['variant'])


def input_hash(inp):
    h=hashlib.sha256()
    for k in sorted(inp):
        t=inp[k].detach().cpu().contiguous()
        h.update(k.encode());h.update(str((t.shape,t.dtype,inp[k].stride())).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def ce_bounds(spec,record,output,S,N_tot=None):
    """Use the complete call's N before indexing; distinguish B_math from B_impl."""
    N_tot = S.numel() if N_tot is None else N_tot
    inp_target=spec['_target'];nrows=len(inp_target)
    ix=(torch.arange(nrows,device=S.v.device),inp_target)
    out=output['grad'].double()[ix]
    layers=[('final',S)]
    if S.pre is not None:layers.append(('pre_store',S.pre))
    result=[]
    for layer,s in layers:
        D,W,R=s.D,s.Wt(),s.R()
        lam=no.lam_N(N_tot,DELTA)
        LR=lam*R
        B_math=s.bound(N=N_tot,delta=DELTA,fixed_inputs=record['fixed_inputs'])
        B=certified_bound(s,N=N_tot,delta=DELTA,fixed_inputs=record['fixed_inputs'])
        ev=(out-s.v[ix]).abs()
        ratio=torch.where(B[ix]>0,ev/B[ix],torch.where(ev==0,torch.zeros_like(ev),torch.full_like(ev,float('inf'))))
        if layer=='pre_store':
            lo=formats.rn(torch.nextafter(s.v-B,torch.full_like(s.v,-math.inf)),sub.fmt(output['grad'].dtype))[ix]
            hi=formats.rn(torch.nextafter(s.v+B,torch.full_like(s.v,math.inf)),sub.fmt(output['grad'].dtype))[ix]
        for i in range(nrows):
            r={k:record[k] for k in ('case','dtype','kind','seed','version','fixed_inputs','pair_id','numoracle_certified')}
            r.update(row=i,target=int(inp_target[i]),layer=layer,N=N_tot,lam=lam,
                     D=float(D[ix][i]),Wt=float(W[ix][i]),lambda_R=float(LR[ix][i]),
                     B=float(B[ix][i]),B_math=float(B_math[ix][i]),bound_name='B_impl',abs_error=float(ev[i]),error_over_B=float(ratio[i]),
                     v=float(s.v[ix][i]),o=float(out[i]),
                     missed_before=(record['version']=='before' and not record['numoracle_certified']),
                     selected_random_part='Wt' if record['fixed_inputs'] or W[ix][i]<=LR[ix][i] else 'lambda_R')
            if layer=='pre_store':r.update(rounded_lo=float(lo[i]),rounded_hi=float(hi[i]),outside_rounded_interval=bool(out[i]<lo[i] or out[i]>hi[i]))
            result.append(r)
    return result


def isolated_output(root,spec,outdir,expected_hash):
    """Old layout kernels may address outside a tensor; isolate their CUDA context."""
    tmp=outdir/('_worker_'+uuid.uuid4().hex)
    cfg=tmp.with_suffix('.json');dst=tmp.with_suffix('.pt');err=tmp.with_suffix('.error.json')
    write_json(cfg,spec)
    try:
        proc=subprocess.run([sys.executable,'-m','experiments.historical.worker','kernel',str(root),str(cfg),str(dst)],capture_output=True,text=True,timeout=180)
        if proc.returncode or not dst.exists():
            raise RuntimeError('isolated old layout kernel failed: '+(err.read_text() if err.exists() else proc.stderr[-4000:]))
        data=torch.load(dst,map_location='cpu',weights_only=True)
        if data['input_sha256']!=expected_hash:raise RuntimeError('Isolated worker input mismatch')
        return {k:v.cuda() for k,v in data['outputs'].items()}
    finally:
        for p in (cfg,dst,err):p.unlink(missing_ok=True)


def run_input(root,spec,mods,outdir,records,bounds,acc_mode):
    t0=time.perf_counter();inp=sub.inputs(spec)
    modes=['accuracy','parity'] if spec['case'] in ('liger92','liger986') else ['accuracy']
    # Only CE confident is evaluated under both assumptions on IDENTICAL outputs/inputs.
    fixed_modes=[True,False] if spec['case']=='liger1329' and spec['kind']=='confident' else [spec['kind']=='half_ulp']
    pid=json.dumps({k:spec[k] for k in sorted(spec)},sort_keys=True)
    base=dict(**spec,pair_id=pid,variant=variant(spec),input_sha256=input_hash(inp))
    same=sub.refs(spec,inp,same=True)
    projection_ref=upstream.jsd_projection_reference(spec,inp) if spec['case']=='liger1433' else None
    outputs={};errors={}
    for v in ('before','after'):
        try:
            if spec['case']=='unsloth10617' and v=='before' and spec['kind']!='gauss':
                outputs[v]=isolated_output(root,spec,outdir,base['input_sha256'])
            else:outputs[v]=sub.run_kernel(mods[v],v,spec,inp)
            torch.cuda.synchronize()
        except Exception:errors[v]=traceback.format_exc()
    for mode in modes:
        truth=sub.refs(spec,inp,mode)
        signatures={}
        witnesses={}
        for v,out in outputs.items():
            signatures[v]={name:stats.signature(out,ref) for name,ref in [('torch_same',same),('float64',truth)]}
            witnesses[v]=upstream.checks(spec,inp,out,same,projection_ref)
        for fixed in fixed_modes:
            try:
                with no.options(fixed_inputs=fixed,acc_mode=acc_mode):S=sub.shadows(spec,inp,mode)
                ref_error=None
            except Exception:ref_error=traceback.format_exc();S=None
            for v in ('before','after'):
                r=dict(**base,mode=mode,fixed_inputs=fixed,version=v,status='ok',
                       claim_role='specification_diagnostic_only' if spec['case']=='liger92' and mode=='parity' else 'bug_evaluation',
                       assumption='deterministic' if fixed else 'A1-dependent; randomized inputs are not a proof of A1')
                if v in errors or ref_error:
                    r.update(status='kernel_error' if v in errors else 'reference_error',error=errors.get(v,ref_error))
                    if v in signatures:r['signatures']=signatures[v]
                else:
                    try:
                        out=outputs[v]
                        with no.options(fixed_inputs=fixed,acc_mode=acc_mode):
                            kernel_report=numoracle.check_kernel({k:(o,S[k]) for k,o in out.items()},delta=DELTA,fixed_inputs=fixed)
                            reports=kernel_report['outputs']
                        r['N_tot']=kernel_report['certified']['details']['N_tot']
                        r['numoracle_certified']=any(p['certified']['verdict']=='fail' for p in reports.values())
                        r['numoracle_statistical']=any(p['statistical']['verdict']=='fail' for p in reports.values())
                        r['statistical_status']='fail' if r['numoracle_statistical'] else ('inconclusive' if any(p['statistical']['verdict']=='inconclusive' for p in reports.values()) else 'pass')
                        r['numoracle_combined']=r['numoracle_certified'] or r['numoracle_statistical']
                        r['signatures']=signatures[v]
                        r.update(witnesses[v][0])
                        r['outputs']={k:dict(ratio=p['ratio'],Z=p['Z'],
                             max_abs_error_fp64=float((out[k].double()-truth[k]).abs().max()),
                             max_abs_error_torch_same=float((out[k].double()-same[k].double()).abs().max())) for k,p in reports.items()}
                        append_json(outdir/'checks.jsonl',dict(pair_id=pid,version=v,mode=mode,fixed_inputs=fixed,checks=reports,
                            kernel_budget=kernel_report['certified']['details'],claim_role=r['claim_role'],historical=witnesses[v][1]))
                        # A failing certificate takes priority over optional diagnostics:
                        # their formatting/adapter errors must never mask the STOP.
                        if v=='after' and r['numoracle_certified'] and r['claim_role']!='specification_diagnostic_only':
                            records.append(r);append_json(outdir/'records.jsonl',r)
                            stem=save_witness(outdir.parent,dict(**spec,mode=mode,fixed_inputs=fixed),inp,out,S)
                            raise CampaignStop('Correct historical control failed certification: '+stem)
                        if spec['case']=='liger1329' and spec['split']=='eval':
                            br=ce_bounds(dict(**spec,_target=inp['target']),r,out,S['grad'],N_tot=r['N_tot'])
                            bounds.extend(br)
                            for b in br:append_json(outdir/'ce_target_bounds.jsonl',b)
                    except Exception:r.update(status='check_error',error=traceback.format_exc())
                r['elapsed_pair_seconds']=time.perf_counter()-t0
                records.append(r);append_json(outdir/'records.jsonl',r)
            del S
    print(spec['case'],spec['dtype'],spec['kind'],spec.get('beta',spec.get('gemma','')),
          spec['seed'],spec['split'],f'{time.perf_counter()-t0:.1f}s',
          ' | '.join(f"{r['version']}/{r['mode']}/fixed={r['fixed_inputs']}: {r['status']} cert={r.get('numoracle_certified','N/A')}" for r in records[-2*len(modes)*len(fixed_modes):]),flush=True)
    del outputs,inp,same,truth
    gc.collect();torch.cuda.empty_cache()


def calibrate(records):
    params={}
    # The CE two-assumption rows must not count twice in calibration/selection.
    unique={}
    for r in records:
        if 'signatures' in r:unique[(r['pair_id'],r['mode'],r['version'])]=r
    for g in sorted({group(r) for r in unique.values()}):
        rows=[r for r in unique.values() if group(r)==g]
        for ref in ('torch_same','float64'):
            correct=[r['signatures'][ref] for r in rows if r['version']=='after' and r['status']=='ok' and r['split']=='eval']
            fair=[r['signatures'][ref] for r in rows if r['version']=='after' and r['status']=='ok' and r['split']=='calibration' and r['kind']=='gauss']
            grid=stats.fit_grid(correct);tied=stats.fit_tied(correct);fg=stats.fit_grid(fair)
            if len(fair)!=10:
                fg=dict(status='incomplete_calibration',expected=10,observed=len(fair))
            # Explicitly retrospective optimum: feasible candidates ONLY from fixed runs;
            # old outputs choose the single most sensitive feasible candidate after the fact.
            hindsight=None
            if grid and grid['status']=='ok':
                old=[r['signatures'][ref] for r in rows if r['version']=='before' and r['status']=='ok' and r['split']=='eval']
                choice=min(grid['pareto'],key=lambda p:(-sum(s['frontier'][p['index']]>p['atol'] for s in old),p['atol']+p['rtol'],p['atol']))
                hindsight=dict(status='ok',**choice,selection='hindsight old-label selection among correct-run-zero-FA grid pairs; optimistic, not deployable')
            params[(g,ref)]={'post_grid':grid,'post_grid_hindsight':hindsight,'post_tied':tied,'fair_gauss_grid':fg,
                             'n_correct_eval':len(correct),'n_correct_fair':len(fair)}
    return params


def add_baselines(records,params):
    for r in records:
        if 'signatures' not in r:continue
        for ref,sig in r['signatures'].items():
            p=params.get((group(r),ref),{})
            for method in ('post_grid','post_grid_hindsight','post_tied','fair_gauss_grid'):
                r[method+'__'+ref]=stats.fails(sig,p.get(method))
            r['post_grid_envelope__'+ref]=stats.envelope_fails(sig,p.get('post_grid'))


def summarize(records):
    """CIs within fixed shape/family/dtype/mode, seed is the independent unit."""
    keys=('case','dtype','mode','variant','kind','shape','fixed_inputs')
    groups={}
    for r in records:
        if r['split']!='eval':continue
        key=tuple(str(r[k]) for k in keys)
        groups.setdefault(key,{}).setdefault(r['pair_id'],{})[r['version']]=r
    summaries=[];paired_tests=[]
    methods=['numoracle_certified','numoracle_statistical','numoracle_combined',
             'historical_before_tolerance','historical_after_tolerance','historical_regression']
    methods += [m+'__'+ref for m in ('post_grid','post_grid_hindsight','post_tied','fair_gauss_grid','post_grid_envelope') for ref in ('torch_same','float64')]
    for key,pairs in sorted(groups.items()):
        info=dict(zip(keys,key));det=info['kind']=='half_ulp'
        info['claim_role']=('specification_diagnostic_only'
                            if info['case']=='liger92' and info['mode']=='parity' else 'bug_evaluation')
        complete=[p for p in pairs.values() if set(p)=={'before','after'} and all(r['status']=='ok' for r in p.values())]
        for method in methods:
            eligible=[p for p in complete if all(isinstance(r.get(method),bool) for r in p.values())]
            n=len(eligible)
            old=sum(p['before'][method] for p in eligible)
            fa=sum(p['after'][method] for p in eligible)
            clean=sum(p['before'][method] and not p['after'][method] for p in eligible)
            summaries.append(dict(**info,method=method,n=n,old_fail=old,fixed_false_alarm=fa,clean_pairs=clean,
                clean_wilson95=None if det else stats.wilson(clean,n),fa_wilson95=None if det else stats.wilson(fa,n),
                old_fail_wilson95=None if det else stats.wilson(old,n),
                missing_or_error_pairs=len(pairs)-len(complete),
                ci_note='deterministic witness, no binomial CI' if det else 'conditional across independent seeds; not across kernels/elements',
                status='not_applicable_or_unavailable' if n==0 else 'observed'))
            if method!='numoracle_certified' and eligible:
                a=[p['before']['numoracle_certified'] and not p['after']['numoracle_certified'] for p in eligible]
                b=[p['before'][method] and not p['after'][method] for p in eligible]
                paired_tests.append(dict(**info,method=method,endpoint='old_fail_and_fixed_pass',n=n,
                                       **stats.mcnemar(a,b),p_note='exploratory, unadjusted; hindsight reuses evaluation data'))
                paired_tests.append(dict(**info,method=method,endpoint='fixed_false_alarm',n=n,
                    **stats.mcnemar([p['after']['numoracle_certified'] for p in eligible],[p['after'][method] for p in eligible]),
                    p_note='exploratory, unadjusted; hindsight reuses evaluation data'))
    return summaries,paired_tests


def finish(outdir,records,bounds):
    params=calibrate(records);add_baselines(records,params)
    audit=[]
    for r in records:
        if r['version']!='after' or 'signatures' not in r:continue
        for reference,sig in r['signatures'].items():
            pp=params.get((group(r),reference),{})
            for method in ('post_grid','post_grid_hindsight','post_tied','fair_gauss_grid','post_grid_envelope'):
                if not r.get(method+'__'+reference):continue
                p=pp.get('post_grid' if method=='post_grid_envelope' else method)
                if method=='post_grid_envelope':
                    p=max(p['pareto'],key=lambda a:sig['frontier'][a['index']]-a['atol'])
                witness=(sig.get('frontier_witness',[None]*len(stats.GRID))[p['index']]
                         if 'index' in p else sig.get('tied_witness'))
                audit.append(dict(case=r['case'],pair_id=r['pair_id'],mode=r['mode'],fixed_inputs=r['fixed_inputs'],
                    method=method,reference=reference,atol=p['atol'],rtol=p['rtol'],
                    witness=witness,scope='worst observed tolerance violation; diagnostics are not pooled'))
    csv_write(outdir/'baseline_false_alarm_audit.csv',audit)
    write_json(outdir/'tolerance_params.json',[dict(group=g,reference=ref,**p) for (g,ref),p in params.items()])
    compact=[{k:v for k,v in r.items() if k not in ('signatures','outputs','error')} for r in records]
    csv_write(outdir/'runs.csv',compact)
    csv_write(outdir/'ce_target_bounds.csv',bounds)
    summary,paired=summarize(records)
    csv_write(outdir/'paired_summary.csv',summary);csv_write(outdir/'mcnemar.csv',paired)
    ce=[]
    for fixed in (True,False):
        for layer in ('final','pre_store'):
            bs=[b for b in bounds if b['dtype']=='fp16' and b['kind']=='confident' and b['version']=='before' and b['fixed_inputs']==fixed and b['layer']==layer and b['missed_before']]
            if bs:
                ce.append(dict(fixed_inputs=fixed,layer=layer,missed_pairs=len({b['pair_id'] for b in bs}),target_elements=len(bs),
                 **{k+'_median':float(np.median([b[k] for b in bs])) for k in ('D','Wt','lambda_R','B','error_over_B')},
                 error_over_B_max=max(b['error_over_B'] for b in bs)))
    write_json(outdir/'ce_miss_diagnosis.json',ce)
    errors=[r for r in records if r['status']!='ok']
    write_json(outdir/'errors.json',errors)
    lines=['历史 bug 流水线使用本次固定的 numoracle 提交，旧 093a73a 结果不纳入论文。',
      'Liger #92 的 accuracy 模式可作为真实 bug 实验；严格 HF parity 仅为规格诊断。',
      '所有输出共用一次 check_kernel 的预算，逐输出统计不跨 seed 合并。',
      '原版执行错误不算检出；部分运行、未完成校准和 GPU 环境信息均保留。',
      '请先检查 meta.json 的完整性状态和全部误报，再解释旧版检出结果。','',
      '# Historical bug experiments: final candidate','',f'Records: {len(records)}; errors: {len(errors)}.',
      'Liger #92 parity rows are specification diagnostics/limitations, never successful bug-detection examples.',
      'Each physical input is counted once per reported specification/assumption; do not pool those rows.',
      'False means PASS; true means FAIL in method columns. N/A never means pass.',
      'Three requested calibrations: post_grid_hindsight, post_tied, fair_gauss_grid; each has Torch and FP64 references.',
      'post_grid is the extra correct-only deterministic grid choice. post_grid_envelope is an optimistic envelope, not one fixed pair.',
      'Post-grid hindsight selects the most sensitive feasible pair using old-version outcomes, so it is an explicitly retrospective ceiling.',
      'Fair grid uses only fixed Gaussian seeds 1000–1009 at one declared shape; evaluation uses disjoint seeds 0–19 (0–1 in quick mode).',
      'Wilson95 covers the displayed within-family seed proportion, not unseen kernels. Zero observed false alarms is not a population guarantee.',
      'A1-dependent results are conditional; deterministic CE results remain alongside them.',
      'JSD full-oracle shapes are reduced; original large upstream regression results are in native_tests.jsonl.',
      'JSD cuBLAS accumulation mode is recorded as an assumption, not borrowed from SSD tl.dot calibration.',
      '', '## CE FP16 confident missed true-class entries',json.dumps(serial(ce),ensure_ascii=False,indent=2),
      '', '## Primary observed pairs (separate families)',
      '| Case | Dtype | Mode | Variant | Family/shape | fixed | old fail → fixed pass | Fixed false alarms |',
      '|---|---|---|---|---|---|---|---|']
    for r in summary:
        if r['method']=='numoracle_certified' and r['claim_role']=='bug_evaluation':
            lines.append(f"|{r['case']}|{r['dtype']}|{r['mode']}|{r['variant']}|{r['kind']} {r['shape']}|{r['fixed_inputs']}|{r['clean_pairs']}/{r['n']} {r['clean_wilson95']}|{r['fixed_false_alarm']}/{r['n']} {r['fa_wilson95']}|")
    lines.extend(['', '## Separate Liger #92 strict HF parity diagnostics',
                  'These rows are retained in paired_summary.csv and checks.jsonl with '
                  'claim_role=specification_diagnostic_only. They are excluded from the primary table above.'])
    (outdir/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print(f"Saved {outdir}; records={len(records)}, errors={len(errors)}; full paired results in paired_summary.csv",flush=True)
    print('CE missed-entry diagnosis:',json.dumps(serial(ce),ensure_ascii=False),flush=True)
    return summary


def run_batch(root,outdir,quick=True,cases=None,run_native=True,acc_mode='rn',budget_sec=None):
    root,outdir=Path(root),Path(outdir)
    outdir.mkdir(parents=True,exist_ok=False)  # refuses to overwrite any previous experiment
    if not torch.cuda.is_available():raise RuntimeError('GPU execution requires a CUDA GPU; select Colab A100.')
    cc=torch.cuda.get_device_capability()
    if cc[0]<8:raise RuntimeError('A100 (sm80) or newer is required for BF16 and FP32 GEMM outputs.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.set_float32_matmul_precision('highest')
    cases=CASES if cases is None else cases
    metadata=dict(quick=quick,cases=cases,torch=torch.__version__,triton=triton.__version__,python=platform.python_version(),
       cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),compute_capability=cc,
       gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
       acc_mode=acc_mode,acc_mode_scope='Triton tl.dot accumulation in the references (the historical cases have none)',
       gemm_acc_mode=os.environ.get('NUMORACLE_GEMM_ACC_MODE'),gemm_acc_mode_scope=('bf16/fp16 cuBLAS GEMMs (#1433 only): '
       'alignment model with the tl.dot block from Step 0, an assumption; None = round-to-nearest model'),
       acc_mode_status='conditional hardware model, not an empirical proof',
       delta_per_kernel_check=DELTA,calibration_seeds=list(range(1000,1010)),eval_seeds=list(range(2 if quick else 20)),
       source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       frozen_upstream_archive_sha256=ARCHIVE_SHA256,**source_provenance())
    metadata.update(status='running',complete=False,paper_eligible=False,completed_cases=[],native_execution_errors=0)
    started=time.monotonic()
    def check_budget():
        if budget_sec is not None and time.monotonic()-started>=budget_sec:
            raise BudgetExpired('Historical campaign budget exhausted; partial results retained')
    write_json(outdir/'meta.json',metadata)
    if (root/'manifest.json').exists():(outdir/'manifest.json').write_bytes((root/'manifest.json').read_bytes())
    records,bounds=[],[]
    try:
        for case in cases:
            check_budget()
            mods=load_pair(root,case)
            for spec in sub.plans(case,quick):
                check_budget()
                try:run_input(root,spec,mods,outdir,records,bounds,acc_mode)
                except Exception:
                    err=traceback.format_exc()
                    for version in ('before','after'):
                        r=dict(**spec,version=version,status='input_or_reference_error',error=err,
                          pair_id=json.dumps(spec,sort_keys=True),mode='accuracy',variant=variant(spec),fixed_inputs=False)
                        records.append(r);append_json(outdir/'records.jsonl',r)
                    print('ERROR',case,spec['seed'],err,flush=True)
                    gc.collect();torch.cuda.empty_cache()
            finish(outdir,records,bounds)
            if run_native:
                for v in ('before','after'):
                    try:
                        for nr in upstream.run_native(root,case,v,quick):
                            check_budget()
                            append_json(outdir/'native_tests.jsonl',nr)
                            if nr['status'] in ('error','adapter_error','isolated_execution_error'):
                                metadata['native_execution_errors']+=1
                            print('UPSTREAM',case,v,nr['test'],nr['status'],flush=True)
                    except Exception:
                        metadata['native_execution_errors']+=1
                        append_json(outdir/'native_tests.jsonl',dict(case=case,version=v,status='adapter_error',error=traceback.format_exc()))
            metadata['completed_cases'].append(case)
        metadata.update(status='completed',complete=True,paper_eligible=not quick and
                        not metadata['native_execution_errors'] and not any(r['status']!='ok' for r in records))
    except BudgetExpired:
        metadata['status']='partial: time budget exhausted'
        raise
    except CampaignStop:
        metadata['status']='STOP: correct control exceeded certified bound'
        raise
    finally:
        metadata['wall_sec']=time.monotonic()-started
        write_json(outdir/'meta.json',metadata)
        finish(outdir,records,bounds)
    return records

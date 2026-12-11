"""Pinned, reproducible eleven-repository mining; mine.py is imported unchanged."""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime
from pathlib import Path

import mine
from experiments.t10.report import write_csv

REPOSITORIES = {
    'Liger-Kernel':'linkedin/Liger-Kernel', 'unsloth':'unslothai/unsloth',
    'vllm':'vllm-project/vllm', 'flash-attention':'Dao-AILab/flash-attention',
    'xformers':'facebookresearch/xformers', 'TransformerEngine':'NVIDIA/TransformerEngine',
    'flashinfer':'flashinfer-ai/flashinfer', 'sglang':'sgl-project/sglang',
    'torchao':'pytorch/ao', 'bitsandbytes':'bitsandbytes-foundation/bitsandbytes',
    'apex':'NVIDIA/apex',
}
CUTOFF = '2026-10-01T23:59:59Z'
SAMPLE_SEED = 20261006


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True,stderr=subprocess.PIPE).strip()


def clone_pin(item, root):
    name,repo=item; path=root/name
    if not (path/'.git').exists():
        result=subprocess.run(['git','clone','--quiet','--no-checkout','https://github.com/'+repo+'.git',str(path)],
                              capture_output=True,text=True,timeout=1800)
        if result.returncode:
            return dict(repo=name,url='https://github.com/'+repo,status='clone_failed',error=result.stderr[-500:])
    if git(path,'rev-parse','--is-shallow-repository')!='false':
        raise ValueError('Mining requires full reachable history: '+str(path))
    branch=git(path,'symbolic-ref','refs/remotes/origin/HEAD')
    tip=git(path,'rev-parse',branch)
    sha=git(path,'rev-list','-1','--first-parent','--before='+CUTOFF,tip)
    if not sha:raise ValueError('No pre-cutoff commit: '+name)
    git(path,'checkout','--quiet','--detach',sha)
    return dict(repo=name,url='https://github.com/'+repo,status='ok',sha=sha,
                commit_date=git(path,'show','-s','--format=%cI','HEAD'),
                observed_default_tip=tip,cutoff=CUTOFF,
                reachable_nonmerge_commits=int(git(path,'rev-list','--count','--no-merges','HEAD')))


def prepare(root,out,workers=3):
    root,out=Path(root),Path(out);root.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records=list(pool.map(lambda item:clone_pin(item,root),REPOSITORIES.items()))
    write_csv(out/'repositories.csv',records)
    failed=[r['repo'] for r in records if r['status']!='ok']
    if failed:raise RuntimeError('Repositories unavailable; replacements need explicit documentation: '+','.join(failed))
    return [root/r['repo'] for r in records]


def sample_diffs(root,out):
    root,out=Path(root),Path(out)
    changes=list(csv.DictReader(open(out/'tol_changes.csv')))
    rng=random.Random(SAMPLE_SEED);sample=[]
    directory=out/'sample_diffs';directory.mkdir(exist_ok=True)
    for direction,column in [('loosened','n_loosen'),('tightened','n_tighten')]:
        population=sorted([r for r in changes if int(r[column])>0],key=lambda r:(r['repo'],r['sha']))
        selected=rng.sample(population,min(40,len(population)))
        for r in selected:
            sha=git(root/r['repo'],'rev-parse',r['sha'])
            # No commit message/author is exposed to the labeler: diff-only protocol.
            diff=git(root/r['repo'],'show','--format=','--no-ext-diff','--no-color',sha,'--','*test*')
            name=f'{direction}_{r["repo"]}_{sha[:12]}.diff'
            (directory/name).write_text(diff+'\n')
            sample.append(dict(direction=direction,repo=r['repo'],sha=sha,
                diff_file='sample_diffs/'+name,diff_sha256=hashlib.sha256((diff+'\n').encode()).hexdigest(),
                label='',evidence='',population=len(population),sampling_seed=SAMPLE_SEED))
    write_csv(out/'manual_labels.csv',sample)


def report(out, destination):
    out,destination=Path(out),Path(destination)
    repos=list(csv.DictReader(open(out/'repositories.csv')))
    changes=list(csv.DictReader(open(out/'tol_changes.csv')))
    census=list(csv.DictReader(open(out/'census.csv')))
    labels=list(csv.DictReader(open(out/'manual_labels.csv')))
    assert len(repos)==11 and all(r['status']=='ok' for r in repos)
    assert all(datetime.fromisoformat(r['commit_date'].replace('Z','+00:00')) <=
               datetime.fromisoformat(CUTOFF.replace('Z','+00:00')) for r in repos)
    for r in labels:
        assert hashlib.sha256((out/r['diff_file']).read_bytes()).hexdigest()==r['diff_sha256']
    rng=random.Random(SAMPLE_SEED)
    for direction,column in [('loosened','n_loosen'),('tightened','n_tighten')]:
        pop=sorted([r for r in changes if int(r[column])>0],key=lambda r:(r['repo'],r['sha']))
        expected=[(r['repo'],r['sha']) for r in rng.sample(pop,min(40,len(pop)))]
        observed=[(r['repo'],r['sha'][:12]) for r in labels if r['direction']==direction]
        assert observed==expected, 'Random sample changed'
    counts=[]
    for repo in repos:
        rs=[r for r in changes if r['repo']==repo['repo']]
        counts.append(dict(repo=repo['repo'],commits=len(rs),loosened=sum(int(r['n_loosen'])>0 for r in rs),
            tightened=sum(int(r['n_tighten'])>0 for r in rs),to_formula=sum(int(r['n_to_formula'])>0 for r in rs),
            numeric_message_hits=sum(r['msg_num']=='True' for r in rs)))
    write_csv(out/'counts.csv',counts)
    total={key:sum(r[key] for r in counts) for key in counts[0] if key!='repo'}
    write_csv(out/'totals.csv',[total])
    bf16=[r for r in census if r['key']=='rtol' and mine.dtype_group(r['dtype'])=='bf16']
    write_csv(out/'bf16_rtol.csv',bf16)
    distribution=Counter(float(r['value']) for r in bf16)
    write_csv(out/'bf16_distribution.csv',[dict(value=v,occurrences=n) for v,n in sorted(distribution.items())])
    precision=[]
    for direction in ('loosened','tightened'):
        sample=[r for r in labels if r['direction']==direction]
        known=[r for r in sample if r['label'] in ('TP','FP')]
        tp=sum(r['label']=='TP' for r in known);n=len(known)
        # Wilson 95% interval; descriptive precision only (labels are not recall).
        if n:
            z=1.959963984540054;c=(tp/n+z*z/(2*n))/(1+z*z/n)
            h=z*((tp/n*(1-tp/n)+z*z/(4*n))/n)**.5/(1+z*z/n)
        precision.append(dict(direction=direction,sampled=len(sample),labeled=n,TP=tp,FP=n-tp,
                              precision=tp/n if n else '',ci_low=c-h if n else '',ci_high=c+h if n else ''))
    write_csv(out/'precision.csv',precision)
    lines=[f'十一库原始命中 {total["commits"]} 个容差变化 commit；放宽 {total["loosened"]}、收紧 {total["tightened"]}，可重叠。',
           '计数来自未修改的 mine.py；旧论文数字不作为事实沿用。',
           '固定种子各抽取 40 个，由 Codex 逐项只看 diff 复核；未作第二位人工审稿人的独立复核。',
           'bf16 分类来自临近代码的启发式，不能当作全部 bf16 测试的普查。',
           '数值原因关键词只是消息命中，不能直接声称为经人工确认的数值原因。','',
           '# T10.4 Mining statistics','',f'UTC cutoff: `{CUTOFF}`; sample seed: `{SAMPLE_SEED}`.',
           'Full history reachable from the first-parent default-branch commit at the cutoff. No repository replacement.',
           '`mine.py` is unchanged. `-G` selects tolerance/cosine-related edits in test paths; merge commits excluded.',
           'Commit changes inspect `*test*` paths and Python/C/C++/CUDA source extensions matching `TEST_PATH`.',
           'Within each hunk, same-kind lines are greedily matched by SequenceMatcher ratio >= 0.5;',
           'equal-length positive decimal/scientific literal lists are paired. Integer literals are skipped.',
           'Increasing tolerance is loosened; increasing cosine similarity is tightened. One commit may be both.',
           'The exact regexes are in `mine.py` (`TOLKEY`, `COSKEY`, `NUM`, `TEST_PATH`, `DTYPE`).',
           '', '| repository | pinned SHA | tolerance commits | loosened | tightened | numeric message hits |',
           '|---|---|---:|---:|---:|---:|']
    for r,c in zip(repos,counts):
        lines.append(f'| {r["repo"]} | `{r["sha"]}` | {c["commits"]} | {c["loosened"]} | {c["tightened"]} | {c["numeric_message_hits"]} |')
    lines.append(f'| Total | | {total["commits"]} | {total["loosened"]} | {total["tightened"]} | {total["numeric_message_hits"]} |')
    lines += ['', 'Source: [repositories.csv](T10_mining/repositories.csv), [counts.csv](T10_mining/counts.csv).', '',
              '| direction | TP / labeled | sampled | precision | Wilson 95% CI |','|---|---:|---:|---:|---:|']
    for r in precision:
        lines.append(f'| {r["direction"]} | {r["TP"]}/{r["labeled"]} | {r["sampled"]} | {r["precision"]} | {r["ci_low"]} – {r["ci_high"]} |')
    high=sum(float(r['value'])>=.016 for r in bf16)
    lines += ['', 'Sources: [precision.csv](T10_mining/precision.csv), [manual_labels.csv](T10_mining/manual_labels.csv).',
              '',f'bf16 rtol >= 1.6e-2: **{high}/{len(bf16)}** literals ({high/len(bf16):.6%}).' if bf16 else 'No bf16 rtol literals matched.',
              'Source: [bf16_rtol.csv](T10_mining/bf16_rtol.csv), [census.csv](T10_mining/census.csv).',
              'These are regex occurrences (including repeated/dtype-context matches), not deduplicated assertion counts.',
              'Python test files only. Inline atol/rtol literals use the most frequent dtype in three preceding lines,',
              'the current line and one following line; dtype-keyed containers use a six-line window.',
              'The regex does not parse Python or prove the inferred dtype. Comments, nearby unrelated code and',
              'values such as 30 or 10000 remain in the raw census: no post-hoc filtering to fit the paper claim.',
              'Full value distribution: [bf16_distribution.csv](T10_mining/bf16_distribution.csv).',
              '', 'A TP requires a changed numerical-error allowance on a corresponding enforced comparison,',
              'or a changed minimum cosine similarity. Components are judged individually (atol can tighten while rtol loosens).',
              'Input or comparison changes in the same commit are noted; TP does not imply monotonic whole-test strictness.',
              'New-only comparisons, commented-out checks, crossed dtype branches, performance/benchmark minimum scores,',
              'and significance thresholds are FP. Model-output discrepancy comparisons are included, not only kernel tests.',
              'Mixed commits are evaluated independently in the two strata; the same commit may be sampled twice.',
              'The 80 labels are Codex diff-only review, not independent human annotations. No recall estimate is available.',
              'Wilson intervals are descriptive binomial intervals without finite-population correction; labeling uncertainty is not included.',
              'Raw repository counts are detector hits, not precision-corrected population estimates.',
              '', 'Reproduce from the SHAs in repositories.csv (full history, detached checkout), then run unchanged mine.py;',
              '`python -m experiments.t10.mining --repos /path/to/clones --out results/T10_mining --report-only`',
              'rebuilds the report from stored CSVs and validates cutoff dates, random sample membership and every diff checksum.']
    destination.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--repos',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--report-only',action='store_true');args=ap.parse_args()
    if not args.report_only:
        paths=prepare(args.repos,args.out)
        mine.main(args.out,list(map(str,paths)))
        sample_diffs(args.repos,args.out)
    report(args.out,Path(args.out).parent/'T10_mining.md')

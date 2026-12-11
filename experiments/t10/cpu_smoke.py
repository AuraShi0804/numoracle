"""Run and verify every Colab PART at interpreter-sized shapes, without GPU claims."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--out',required=True)
    args=ap.parse_args();root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    rows=[]
    env=dict(os.environ,TRITON_INTERPRET='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    parts=[('ablation',x) for x in ('liger','unsloth','vllm_ssd')]+[('stress',f'S{i}') for i in range(1,5)]
    for mode,part in parts:
        out=root/(mode+'-'+part)
        command=[sys.executable,'-m','experiments.t10.campaign','--mode',mode,'--part',part,
                 '--out',str(out),'--device','cpu','--tiny','--budget-min','10']
        with open(root/(mode+'-'+part+'.log'),'w') as f:
            result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=620)
        if result.returncode:
            raise RuntimeError(f'{mode}/{part} failed: {out}; preserve witness and stop')
        meta=json.loads((out/'meta.json').read_text())
        assert meta['status']=='complete' and meta['completed']==meta['planned'], meta
        rows.append(dict(mode=mode,part=part,status=meta['status'],completed=meta['completed'],
                         planned=meta['planned'],wall_sec=meta['wall_sec'],paper_eligible=False))
        print(rows[-1],flush=True)
    with open(root/'cpu_part_smokes.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':main()

"""Fresh-process containment for original memory-layout bugs, no kernel patches."""
import json
from pathlib import Path
import sys
import traceback
import torch
from . import subjects
from .loaders import load_unsloth


def main():
    mode,root,arg,dst=sys.argv[1:]
    torch.backends.cuda.matmul.allow_tf32=False
    if mode=='native':
        from .upstream import run_native
        row=next(run_native(root,'unsloth10617','before',isolate=False,only_index=int(arg)))
        Path(dst).write_text(json.dumps(row))
        return
    from .runner import input_hash
    spec=json.loads(Path(arg).read_text())
    try:
        mod=load_unsloth(root,spec['case'],'before')
        inp=subjects.inputs(spec)
        sha=input_hash(inp)
        out=subjects.run_kernel(mod,'before',spec,inp)
        torch.cuda.synchronize()
        torch.save(dict(input_sha256=sha,outputs={k:v.detach().cpu() for k,v in out.items()}),dst)
    except Exception:
        Path(dst).with_suffix('.error.json').write_text(json.dumps(dict(error=traceback.format_exc())))
        raise


if __name__=='__main__':main()

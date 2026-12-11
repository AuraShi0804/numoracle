"""Mutation operators on Triton kernel source text (one edit per mutant), Task 2 spec.

Faults:
  M1 drop an upcast on load            .to(tl.float32) / .cast(tl.float32) on a loaded value removed
  M2 insert an extra rounding          name = (expr).to(<input dtype>).to(tl.float32)
  M3 downgrade an accumulator          tl.zeros(..., dtype=tl.float32) -> tl.bfloat16
  M4 truncating store                  stored value rounded toward zero (bitcast + mask) before the store's cast
  M5 epsilon misplacement              rsqrt(x + eps) -> rsqrt(x) + eps
  M6 tail mask off by one              offs < n -> offs < n - 1
  M7 low-precision constant/scale      constant or scale wrapped in a bf16 cast
Equivalent (must not be flagged):
  E-block  BLOCK_SIZE x2 at one launch          E-warps  num_warps halved at one launch
  E-stages num_stages=1 at one launch           E-comm   operands of a commutative * or + swapped
  E-assoc  (a + b) + c -> a + (b + c)           E-split  tl.sum over a 1-D block split into two halves
Only @triton.jit functions that the subject actually executes are mutated (KERNELS); sites are capped per operator.
"""
import ast
import re
from dataclasses import dataclass

KERNELS = {
    "rms_norm": ["_rms_norm_forward_kernel", "_rms_norm_backward_kernel"],
    "layer_norm": ["_layer_norm_forward_kernel", "_layer_norm_backward_kernel"],
    "swiglu": ["silu", "_swiglu_forward_kernel", "_swiglu_backward_kernel"],
    "geglu": ["_geglu_tanh_forward_kernel", "_geglu_tanh_backward_kernel"],
    "cross_entropy": ["liger_cross_entropy_kernel"],
    "rope": ["_triton_rope"],
}
LAUNCH = {   # kernel launch sites (Python wrappers) for the launch-parameter equivalents
    "rms_norm": ["_rms_norm_forward_kernel[", "_rms_norm_backward_kernel["],
    "layer_norm": ["_layer_norm_forward_kernel[", "_layer_norm_backward_kernel["],
    "swiglu": ["_swiglu_forward_kernel[", "_swiglu_backward_kernel["],
    "geglu": ["_geglu_tanh_forward_kernel[", "_geglu_tanh_backward_kernel["],
    "cross_entropy": ["liger_cross_entropy_kernel["],
    "rope": ["_triton_rope["],
}
IN_PTR = {"rms_norm": "X_ptr", "layer_norm": "X_ptr", "swiglu": "b_ptr", "geglu": "b",
          "cross_entropy": "X_ptr", "rope": "q_ptr"}
FAULTS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
EQUIVS = ("E-block", "E-warps", "E-stages", "E-comm", "E-assoc", "E-split")
RZ_HELPER = '''

@triton.jit
def _mut_rz(val, ptr):
    v = val.to(tl.float32)
    if ptr.dtype.element_ty == tl.bfloat16:
        v = (v.to(tl.int32, bitcast=True) & -65536).to(tl.float32, bitcast=True)
    elif ptr.dtype.element_ty == tl.float16:
        v = (v.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
    return v
'''
SCALE_NAMES = {"rstd", "rstd_row", "rstd_f32"}
CONSTEXPR_NAMES = {"LOG2_E"}
LIMIT_NAMES = {"n_cols", "n_rows", "n_qh", "n_kh"}
BAD_TARGET = re.compile(r"offset|mask|idx|ptr|start|end|base|stride|program|pid|cols$|^cols|BLOCK|^i$|^y$")
BAD_RHS = re.compile(r"tl\.load|tl\.arange|program_id|_ptr|stride|tl\.zeros|offsets|tl\.where\(.*<|tl\.max\(|tl\.min\(|argmax|"
                     r"float\(|label_smoothing")   # Python float constants have no .to(); label smoothing is off
ARITH_RHS = re.compile(r"[*/+-]|tl\.sum|rsqrt|sigmoid|tanh|exp2|tl\.log|silu")


@dataclass
class Mutant:
    op: str
    name: str            # e.g. "M2#1"
    operator: str        # M1..M7 or E-*
    kind: str            # "mutant" | "equivalent" | "realbug"
    kernel: str
    line: int
    desc: str
    source: str
    file: str = ""       # source file the edit applies to (subjects whose op spans several files)


class _Src:
    """Source text with (lineno, col_offset) [UTF-8 byte columns, as ast reports them] -> str index conversion."""

    def __init__(self, text):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        self.starts = [0]
        for ln in self.lines:
            self.starts.append(self.starts[-1] + len(ln))

    def idx(self, lineno, col):
        line = self.lines[lineno - 1]
        return self.starts[lineno - 1] + len(line.encode()[:col].decode(errors="ignore"))

    def span(self, node):
        return self.idx(node.lineno, node.col_offset), self.idx(node.end_lineno, node.end_col_offset)

    def seg(self, node):
        a, b = self.span(node)
        return self.text[a:b]

    def replace(self, node, new):
        a, b = self.span(node)
        return self.text[:a] + new + self.text[b:]


def _jit_functions(tree, names):
    out = []
    # Some upstream kernels use f = triton.jit(f), followed by triton.heuristics.
    assigned = {n.value.args[0].id for n in tree.body if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'triton.jit'
                and n.value.args and isinstance(n.value.args[0], ast.Name)}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            if node.name in assigned or any("jit" in ast.unparse(d) for d in node.decorator_list):
                out.append(node)
    return out


def _is_float32_attr(node):
    return isinstance(node, ast.Attribute) and node.attr == "float32" and isinstance(node.value, ast.Name) and node.value.id == "tl"


# constexpr branches that the subjects never take (casting_mode "llama", no class weight, no softcap, no label
# smoothing, no ignored targets, no extra outputs): sites inside them would be trivially equivalent mutants
DISABLED_BODY = re.compile(r"_CASTING_MODE_GEMMA|_CASTING_MODE_NONE|^HAS_WEIGHT$|^HAS_SOFTCAPPING$|label_smoothing > 0|"
                           r"^RETURN_|ignore_index|lse_square_scale")
DISABLED_ELSE = re.compile(r"_CASTING_MODE_GEMMA|^not HAS_WEIGHT$")


def _disabled_nodes(fn, S, body=DISABLED_BODY, orelse=DISABLED_ELSE):
    """Nodes inside branches that are never executed for the subjects' configuration."""
    out = set()

    def mark(stmts):
        for st in stmts:
            for n in ast.walk(st):
                out.add(id(n))
    for n in ast.walk(fn):
        if isinstance(n, ast.If):
            t = S.seg(n.test)
            if body.search(t):
                mark(n.body)
            if orelse.search(t):
                mark(n.orelse)
    return out


def _m3_loop_cast(S, fn, dtype_node, name):
    """M3 for an accumulator updated in place (acc += ..., or name = f(name)): start in bf16 and round every update
    back to bf16, so the accumulator really is bf16 (changing only the tl.zeros dtype would change the loop-carried
    type, which compiled Triton rejects). Returns the new source, or None if the accumulator is never updated."""
    edits = [(S.span(dtype_node), "tl.bfloat16")]
    for n in ast.walk(fn):
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == name:
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}.get(type(n.op))
            if op is None:
                return None
            edits.append((S.span(n), f"{name} = ({name} {op} ({S.seg(n.value)})).to(tl.bfloat16)"))
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and n.targets[0].id == name and not (isinstance(n.value, ast.Call) and S.seg(n.value.func) == "tl.zeros"):
            edits.append((S.span(n.value), f"({S.seg(n.value)}).to(tl.bfloat16)"))
    if len(edits) == 1:
        return None
    text = S.text
    for (a, b), new in sorted(edits, key=lambda e: -e[0][0]):
        text = text[:a] + new + text[b:]
    return text


def _cfg(op, cfg):
    cfg = dict(cfg or {})
    cfg.setdefault("kernels", KERNELS.get(op, []))
    cfg.setdefault("launch", LAUNCH.get(op, []))
    cfg.setdefault("in_ptr", IN_PTR.get(op, "X_ptr"))
    cfg.setdefault("limit_names", LIMIT_NAMES)
    cfg.setdefault("scale_names", SCALE_NAMES)
    cfg.setdefault("disabled_body", DISABLED_BODY)
    cfg.setdefault("disabled_else", DISABLED_ELSE)
    cfg.setdefault("skip_target", None)     # regex: M2 targets to skip (e.g. integer loop limits)
    cfg.setdefault("fp32_ptrs", {})         # {kernel: regex}: pointers to fp32 storage (M1 / M4 there are no-ops)
    cfg.setdefault("m3_loop_cast", False)   # M3 keeps the accumulator in bf16 across loop updates (else: dtype only)
    cfg.setdefault("equiv_skip", None)      # regex: E-comm / E-assoc sites to skip (e.g. integer index math)
    return cfg


def _sites(src, tree, op, cfg=None):
    """Yield (operator, kernel, node_or_None, new_source, desc)."""
    for item in _sites_all(src, tree, op, _cfg(op, cfg)):
        yield item


def _sites_all(src, tree, op, cfg):
    S = _Src(src)
    fns = _jit_functions(tree, cfg["kernels"])
    for fn in fns:
        dead = _disabled_nodes(fn, S, cfg["disabled_body"], cfg["disabled_else"])
        in_ptr = cfg["in_ptr"][fn.name] if isinstance(cfg["in_ptr"], dict) else cfg["in_ptr"]
        f32 = cfg["fp32_ptrs"].get(fn.name)
        loaded = {}                                  # name -> pointer expression of its tl.load
        zeros_target = {}                            # id(tl.zeros call) -> assigned name
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                if isinstance(n.value, ast.Call) and S.seg(n.value.func) == "tl.load" and n.value.args:
                    loaded[n.targets[0].id] = S.seg(n.value.args[0])
                elif "tl.load" in S.seg(n.value):
                    loaded[n.targets[0].id] = ""
                if isinstance(n.value, ast.Call) and S.seg(n.value.func) == "tl.zeros":
                    zeros_target[id(n.value)] = n.targets[0].id
        for n in ast.walk(fn):
            if id(n) in dead:
                continue
            # ---- M1: drop an upcast on load
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("to", "cast") \
                    and len(n.args) == 1 and _is_float32_attr(n.args[0]):
                base = n.func.value
                is_load = (isinstance(base, ast.Call) and S.seg(base.func) == "tl.load") or \
                          (isinstance(base, ast.Name) and base.id in loaded)
                ptr = (S.seg(base.args[0]) if isinstance(base, ast.Call) and base.args else
                       loaded.get(base.id, "") if isinstance(base, ast.Name) else "")
                if is_load and f32 and re.search(f32, ptr):
                    is_load = False                  # the stored data already is fp32: dropping the upcast is a no-op
                if is_load:
                    yield "M1", fn.name, n, S.replace(n, S.seg(base)), f"drop upcast: {S.seg(n)[:60]}"
            # ---- M3: downgrade accumulator
            if isinstance(n, ast.Call) and S.seg(n.func) == "tl.zeros":
                for kw in n.keywords:
                    if kw.arg == "dtype" and _is_float32_attr(kw.value):
                        if cfg["m3_loop_cast"] and id(n) in zeros_target:
                            new = _m3_loop_cast(S, fn, kw.value, zeros_target[id(n)])
                            if new is not None:
                                yield "M3", fn.name, kw.value, new, f"accumulator -> bf16: {zeros_target[id(n)]}"
                            continue
                        yield "M3", fn.name, kw.value, S.replace(kw.value, "tl.bfloat16"), f"accumulator -> bf16: {S.seg(n)[:60]}"
            # ---- M4: truncating store
            if isinstance(n, ast.Call) and S.seg(n.func) == "tl.store" and len(n.args) >= 2:
                ptr, val = n.args[0], n.args[1]
                ps, vs = S.seg(ptr), S.seg(val)
                if isinstance(val, ast.Constant) or re.search(r"rstd|mean|Mean|RSTD|DW|DB|dW_ptr|_dW|token|predicted|z_loss", ps):
                    continue
                if f32 and re.search(f32, ps):
                    continue                         # fp32 storage: no final cast to truncate
                # spec: replace the final .to(dtype) by round-toward-zero, so truncate the value *before* that cast
                # (wrapping an already rounded value would make the mutant a no-op)
                if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr in ("to", "cast") \
                        and len(val.args) == 1 and not val.keywords:
                    vs = S.seg(val.func.value)
                yield "M4", fn.name, val, S.replace(val, f"_mut_rz({vs}, {ps})") + RZ_HELPER, f"truncating store: {ps[:40]}"
            # ---- M5: epsilon misplacement
            if isinstance(n, ast.Call) and S.seg(n.func) in ("rsqrt", "tl.rsqrt", "tl.math.rsqrt") and len(n.args) == 1 \
                    and isinstance(n.args[0], ast.BinOp) and isinstance(n.args[0].op, ast.Add):
                a, b = n.args[0].left, n.args[0].right
                yield "M5", fn.name, n, S.replace(n, f"({S.seg(n.func)}({S.seg(a)}) + {S.seg(b)})"), f"eps misplaced: {S.seg(n)}"
            # ---- M6: tail mask off by one
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Lt):
                rhs = n.comparators[0]
                rs = S.seg(rhs)
                if rs in cfg["limit_names"] or rs == "rd // 2":
                    yield "M6", fn.name, rhs, S.replace(rhs, f"({rs} - 1)"), f"mask off by one: {S.seg(n)[:60]}"
            # ---- M7: low-precision constant / scale
            if isinstance(n, ast.Constant) and isinstance(n.value, float):
                v = n.value
                import torch
                if float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float()) != float(torch.tensor(v).float()):
                    yield "M7", fn.name, n, S.replace(n, f"tl.full([], {S.seg(n)}, tl.float32).to(tl.bfloat16).to(tl.float32)"), \
                        f"bf16 constant: {S.seg(n)}"
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
                for side in (n.left, n.right):
                    if isinstance(side, ast.Name) and side.id in cfg["scale_names"]:
                        yield "M7", fn.name, side, S.replace(side, f"{side.id}.to(tl.bfloat16).to(tl.float32)"), f"bf16 scale: {side.id}"
                    if isinstance(side, ast.Name) and side.id in CONSTEXPR_NAMES:
                        yield "M7", fn.name, side, S.replace(side, f"tl.full([], {side.id}, tl.float32).to(tl.bfloat16).to(tl.float32)"), \
                            f"bf16 constant: {side.id}"
            # ---- M2: insert an extra rounding after an intermediate
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                t, rhs = n.targets[0].id, S.seg(n.value)
                skip = cfg["skip_target"] is not None and re.search(cfg["skip_target"], t)
                if not skip and not BAD_TARGET.search(t) and not BAD_RHS.search(rhs) and ARITH_RHS.search(rhs):
                    new = f"({rhs}).to({in_ptr}.dtype.element_ty).to(tl.float32)"
                    yield "M2", fn.name, n.value, S.replace(n.value, new), f"extra rounding: {t} = ..."
            # ---- equivalents inside kernels
            if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Mult, ast.Add)) \
                    and not isinstance(n.left, ast.Constant) and not isinstance(n.right, ast.Constant):
                txt = S.seg(n)
                eskip = cfg["equiv_skip"] is not None and re.search(cfg["equiv_skip"], txt)
                if not eskip and not re.search(r"_ptr|offsets|stride|idx|tl\.arange|row_start|cols|pid|program", txt):
                    sym = "*" if isinstance(n.op, ast.Mult) else "+"
                    yield "E-comm", fn.name, n, S.replace(n, f"(({S.seg(n.right)}) {sym} ({S.seg(n.left)}))"), f"commute: {txt[:50]}"
                    if isinstance(n.op, ast.Add) and isinstance(n.left, ast.BinOp) and isinstance(n.left.op, ast.Add):
                        a, b, c = S.seg(n.left.left), S.seg(n.left.right), S.seg(n.right)
                        yield "E-assoc", fn.name, n, S.replace(n, f"({a} + ({b} + {c}))"), f"reassociate: {txt[:50]}"
            if isinstance(n, ast.Call) and S.seg(n.func) == "tl.sum" and len(n.args) == 1:
                axis = [kw for kw in n.keywords if kw.arg == "axis"]
                if not axis or S.seg(axis[0].value) == "0":
                    e = S.seg(n.args[0])
                    lo = f"tl.sum(tl.where(tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE // 2, {e}, 0.0), axis=0)"
                    hi = f"tl.sum(tl.where(tl.arange(0, BLOCK_SIZE) >= BLOCK_SIZE // 2, {e}, 0.0), axis=0)"
                    yield "E-split", fn.name, n, S.replace(n, f"({lo} + {hi})"), f"split reduction: {S.seg(n)[:50]}"


def _launch_sites(src, op, cfg=None):
    S = _Src(src)
    settings = _cfg(op, cfg)
    flexible = settings.get('flexible_launch_spacing', False)
    for launch in settings["launch"]:
        i = src.find(launch)
        if i < 0:
            continue
        j = src.find(")\n", i)                       # end of the launch call
        call = src[i:j]
        line = src.count("\n", 0, i) + 1
        block = re.search(r"BLOCK_SIZE\s*=\s*BLOCK_SIZE\b" if flexible else r"BLOCK_SIZE=BLOCK_SIZE", call)
        if block:
            k = i + block.start()
            yield "E-block", launch[:-1], line, src[:k] + "BLOCK_SIZE=2 * BLOCK_SIZE" + src[k + len(block.group(0)):], \
                f"BLOCK_SIZE x2 at {launch[:-1]}"
        m = re.search(r"num_warps\s*=\s*(\w+)" if flexible else r"num_warps=(\w+)", call)
        if m:
            k = i + m.start()
            new = f"num_warps=max(1, {m.group(1)} // 2)"
            yield "E-warps", launch[:-1], line, src[:k] + new + src[k + len(m.group(0)):], f"num_warps halved at {launch[:-1]}"
            yield "E-stages", launch[:-1], line, src[:k] + "num_stages=1, " + src[k:], f"num_stages=1 at {launch[:-1]}"
    del S


def generate(op, src, cap=3, cfg=None, file=""):
    """All mutants and equivalent mutants of one op module, capped per operator (round-robin over kernels).
    cfg = {"kernels": [...], "launch": [...], "in_ptr": "..."} overrides the Liger tables (other subjects)."""
    tree = ast.parse(src)
    by_op = {}
    for operator, kernel, node, new, desc in _sites(src, tree, op, cfg):
        line = getattr(node, "lineno", 0)
        by_op.setdefault(operator, []).append((kernel, line, new, desc))
    for operator, kernel, line, new, desc in _launch_sites(src, op, cfg):
        by_op.setdefault(operator, []).append((kernel, line, new, desc))
    out = []
    for operator in FAULTS + EQUIVS:
        cands = by_op.get(operator, [])
        seen, uniq = set(), []
        for c in cands:
            if c[2] not in seen:
                seen.add(c[2])
                uniq.append(c)
        kernels = list(dict.fromkeys(c[0] for c in uniq))
        picked, k = [], 0
        while len(picked) < min(cap, len(uniq)):
            for kn in kernels:
                rest = [c for c in uniq if c[0] == kn and c not in picked]
                if rest and len(picked) < cap:
                    picked.append(rest[0])
            k += 1
            if k > cap + len(uniq):
                break
        for i, (kernel, line, new, desc) in enumerate(picked):
            out.append(Mutant(op, f"{operator}#{i}", operator, "mutant" if operator in FAULTS else "equivalent",
                              kernel, line, desc, new, file))
    return out

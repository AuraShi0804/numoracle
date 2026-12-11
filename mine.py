"""Mine how ML-kernel libraries choose and change numerical test tolerances.
Outputs (in OUT dir): tol_changes.csv, keyword_commits.csv, masked_candidates.csv, census.csv, summary.txt
Usage: python mine.py OUT_DIR repo_dir1 repo_dir2 ...   (each repo_dir = a git clone with history)"""
import csv, difflib, os, re, statistics, subprocess, sys
from collections import Counter, defaultdict

NUM = r"[0-9][0-9_]*\.?[0-9_]*(?:[eE][-+]?[0-9]+)?"
TOLKEY = re.compile(r"(atol|rtol|abs_tol|rel_tol|tolerance|tol|threshold|thresh|max_diff|max_err)", re.I)
COSKEY = re.compile(r"(cos\w*_?sim\w*|cosine|similarity)", re.I)
LIT = re.compile(r"(?<![\w.])(" + NUM + r")(?![\w.])")
DTYPE = re.compile(r"(bfloat16|bf16|float16|fp16|half|float8\w*|fp8|e4m3\w*|e5m2\w*|nvfp4|mxfp\d|fp4|float4\w*|float32|fp32|tf32|int8|int4)", re.I)
TEST_PATH = re.compile(r"(^|/)(tests?|testing|benchmarks?/tests?)(/|$)|(^|/)test_[^/]+$|_test\.\w+$", re.I)
SRC_EXT = (".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp")

FLAKY = re.compile(r"\bflak", re.I)
TOLMSG = re.compile(r"toleran|\batol\b|\brtol\b|allclose|assert_close|\bulps?\b", re.I)
NUMMSG = re.compile(r"precision|numeric|accuracy|mismatch|\bnan\b|overflow|underflow|rounding|accumulat", re.I)
BUGMASK = re.compile(r"(tighten|stricter|stricten|strict)\w*.{0,50}(toleran|atol|rtol|threshold|check|test)"
                     r"|(toleran|threshold|atol|rtol)\w*.{0,40}too (loose|large|high|big)"
                     r"|(hid|mask|miss|slipp|undetect|silent)\w*.{0,40}(bug|error|issue|regress|wrong)", re.I)
FIXNUM = re.compile(r"\bfix\w*\b.{0,80}(precision|accuracy|numeric|overflow|\bnan\b|rounding|accumulat|\bscale|dtype|wrong (result|output)|incorrect)", re.I)
PRNUM = re.compile(r"\(#(\d+)\)|#(\d+)")


def sh(args, cwd):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, errors="replace").stdout


def lits(line):
    out = []
    for m in LIT.finditer(line):
        s = m.group(1).replace("_", "")
        if not any(c in s for c in ".eE"):          # skip plain integers (indices, sizes)
            continue
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def kind_of(line):
    body = line[1:]
    if COSKEY.search(body):
        return "cos"
    if TOLKEY.search(body):
        return "tol"
    return None


def compare_hunk(rem, add):
    """rem/add: lists of (kind, text). Pair similar lines; return list of (kind, old, new) and formula switches."""
    pairs, formula = [], 0
    used = set()
    for k, rt in rem:
        best, bj = 0.0, None
        for j, (k2, at) in enumerate(add):
            if j in used or k2 != k:
                continue
            r = difflib.SequenceMatcher(None, rt, at).ratio()
            if r > best:
                best, bj = r, j
        if bj is None or best < 0.5:
            continue
        used.add(bj)
        a, b = lits(rt), lits(add[bj][1])
        if a and not b:
            formula += 1
        elif a and len(a) == len(b):
            for x, y in zip(a, b):
                if x > 0 and y > 0 and x != y:
                    pairs.append((k, x, y))
    return pairs, formula


def mine_tol_changes(repo, name):
    out = sh(["git", "log", "--no-merges", "--date=short", "--format=@@@COMMIT %H|%ad|%s", "-p", "-U0", "--no-color",
              "-G", r"(atol|rtol|tol|toleran|threshold|cos.?sim|similarity)", "--", "*test*"], repo)
    rows, cur, path, rem, add = [], None, None, [], []

    def flush_hunk():
        nonlocal rem, add
        if cur is not None and (rem or add):
            p, f = compare_hunk(rem, add)
            cur["pairs"] += p; cur["formula"] += f
        rem, add = [], []

    def flush_commit():
        flush_hunk()
        if cur and (cur["pairs"] or cur["formula"]):
            lo = [y / x for k, x, y in cur["pairs"] if (k == "tol" and y > x) or (k == "cos" and y < x)]
            ti = [y / x for k, x, y in cur["pairs"] if (k == "tol" and y < x) or (k == "cos" and y > x)]
            m = PRNUM.search(cur["subj"])
            rows.append(dict(repo=name, sha=cur["sha"][:12], date=cur["date"], pr=(m.group(1) or m.group(2)) if m else "",
                             subject=cur["subj"][:160], n_loosen=len(lo), n_tighten=len(ti), n_to_formula=cur["formula"],
                             max_loosen_factor=round(max(lo, key=lambda r: r if r > 1 else 1 / r), 4) if lo else "",
                             max_tighten_factor=round(min(ti, key=lambda r: r if r < 1 else 1 / r), 4) if ti else "",
                             files=";".join(sorted(cur["files"]))[:300],
                             flaky=bool(FLAKY.search(cur["subj"])), msg_tol=bool(TOLMSG.search(cur["subj"])),
                             msg_num=bool(NUMMSG.search(cur["subj"])), msg_fix=bool(FIXNUM.search(cur["subj"]))))

    for line in out.splitlines():
        if line.startswith("@@@COMMIT "):
            flush_commit()
            sha, date, subj = (line[10:].split("|", 2) + ["", ""])[:3]
            cur = dict(sha=sha, date=date, subj=subj, pairs=[], formula=0, files=set())
            path = None
        elif line.startswith("diff --git "):
            flush_hunk()
            path = line.split(" b/", 1)[-1]
        elif line.startswith("@@"):
            flush_hunk()
        elif cur is not None and path and TEST_PATH.search(path) and path.endswith(SRC_EXT):
            if line.startswith("-") and not line.startswith("---"):
                k = kind_of(line)
                if k:
                    rem.append((k, line[1:].strip())); cur["files"].add(path)
            elif line.startswith("+") and not line.startswith("+++"):
                k = kind_of(line)
                if k:
                    add.append((k, line[1:].strip())); cur["files"].add(path)
    flush_commit()
    return rows


def mine_messages(repo, name):
    out = sh(["git", "log", "--no-merges", "--date=short", "--format=%H%x1f%ad%x1f%s%x1f%b%x1e"], repo)
    rows, total = [], 0
    for rec in out.split("\x1e"):
        parts = rec.strip("\n").split("\x1f")
        if len(parts) < 4:
            continue
        total += 1
        sha, date, subj, body = parts
        text = subj + "\n" + body[:2000]
        f = dict(flaky=bool(FLAKY.search(text)), tol=bool(TOLMSG.search(text)), num=bool(NUMMSG.search(text)),
                 bugmask=bool(BUGMASK.search(text)), fixnum=bool(FIXNUM.search(subj)))
        if f["tol"] or f["bugmask"] or (f["flaky"] and f["num"]) or f["fixnum"]:
            m = PRNUM.search(subj)
            rows.append(dict(repo=name, sha=sha[:12], date=date, pr=(m.group(1) or m.group(2)) if m else "",
                             subject=subj[:160], body_head=" ".join(body.split())[:300], **f))
    return rows, total


def census(repo, name):
    files = [p for p in sh(["git", "ls-tree", "-r", "--name-only", "HEAD"], repo).splitlines()
             if TEST_PATH.search(p) and p.endswith(".py")]
    rows = []
    for p in files:
        txt = sh(["git", "show", f"HEAD:{p}"], repo)
        L = txt.splitlines()
        for i, line in enumerate(L):
            low = line.lower()
            for key in ("atol", "rtol"):
                for m in re.finditer(key + r"\s*=\s*(" + NUM + r")", low):
                    try:
                        v = float(m.group(1).replace("_", ""))
                    except ValueError:
                        continue
                    ctx = " ".join(L[max(0, i - 3): i + 2])
                    d = DTYPE.findall(ctx)
                    rows.append(dict(repo=name, file=p, line=i + 1, key=key, value=v,
                                     dtype=Counter(x.lower() for x in d).most_common(1)[0][0] if d else ""))
            dm = re.search(r"\b\w*(atol|rtol)\w*\s*[:=]\s*[{(\[]", low)
            if dm:                                            # dict/tuple tolerances keyed by dtype, e.g. ATOL = {torch.bfloat16: 1e-2}
                key = dm.group(1)
                block = " ".join(L[i: i + 6])
                for mm in re.finditer(r"(bfloat16|bf16|float16|fp16|half|float8\w*|fp8|e4m3\w*|float32|fp32)\W*[:=,]\s*(" + NUM + r")", block, re.I):
                    try:
                        v = float(mm.group(2).replace("_", ""))
                    except ValueError:
                        continue
                    rows.append(dict(repo=name, file=p, line=i + 1, key=key, value=v, dtype=mm.group(1).lower()))
            if COSKEY.search(line):
                for v in lits(line):
                    if 0.5 < v < 1.0:
                        rows.append(dict(repo=name, file=p, line=i + 1, key="cos", value=v, dtype=""))
    return rows


def dtype_group(d):
    d = d.lower()
    if d in ("bfloat16", "bf16"): return "bf16"
    if d in ("float16", "fp16", "half"): return "fp16"
    if "8" in d and ("float8" in d or "fp8" in d or "e4m3" in d or "e5m2" in d): return "fp8"
    if "fp4" in d or "mxfp" in d or "float4" in d: return "fp4"
    if d in ("float32", "fp32", "tf32"): return "fp32"
    return "unknown"


def write(path, rows):
    if not rows:
        open(path, "w").close(); return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main(out_dir, repos):
    os.makedirs(out_dir, exist_ok=True)
    allc, allm, allcen, lines = [], [], [], []
    for repo in repos:
        name = os.path.basename(repo.rstrip("/"))
        c = mine_tol_changes(repo, name)
        m, total = mine_messages(repo, name)
        cen = census(repo, name)
        allc += c; allm += m; allcen += cen
        lo = [r for r in c if r["n_loosen"]]; ti = [r for r in c if r["n_tighten"]]
        lines.append(f"{name:28s} commits {total:6d} | tolerance-changing commits {len(c):4d} (loosen {len(lo):4d}, tighten {len(ti):4d}, "
                     f"literal->formula {sum(1 for r in c if r['n_to_formula'])}) | flaky+numeric msgs {sum(1 for r in m if r['flaky'] and r['num'])} "
                     f"| bug-mask msgs {sum(1 for r in m if r['bugmask'])} | census asserts {len(cen)}")
        print(lines[-1], flush=True)
    # masked-bug candidates: tightening + fix/bug wording, or explicit bug-mask wording
    cand = [dict(r, why="tightened + fix wording") for r in allc if r["n_tighten"] and (r["msg_fix"] or re.search(r"\bfix|bug|wrong|incorrect", r["subject"], re.I))]
    cand += [dict(repo=r["repo"], sha=r["sha"], date=r["date"], pr=r["pr"], subject=r["subject"], why="message: " + ("bug-mask" if r["bugmask"] else "fix-numeric"))
             for r in allm if r["bugmask"] or (r["fixnum"] and r["tol"])]
    seen, uniq = set(), []
    for r in cand:
        if (r["repo"], r["sha"]) not in seen:
            seen.add((r["repo"], r["sha"])); uniq.append(r)
    write(f"{out_dir}/tol_changes.csv", allc)
    write(f"{out_dir}/keyword_commits.csv", allm)
    write(f"{out_dir}/masked_candidates.csv", uniq)
    write(f"{out_dir}/census.csv", allcen)
    # census summary per dtype
    lines.append("\nCENSUS at HEAD (atol/rtol literals in test files), per dtype guessed from nearby code:")
    g = defaultdict(lambda: defaultdict(list))
    for r in allcen:
        g[dtype_group(r["dtype"])][r["key"]].append(r["value"])
    unit = dict(bf16=2 ** -8, fp16=2 ** -11, fp8=2 ** -4, fp32=2 ** -24)
    for dt in ("bf16", "fp16", "fp8", "fp4", "fp32", "unknown"):
        if dt not in g:
            continue
        for key in ("atol", "rtol", "cos"):
            v = g[dt].get(key, [])
            if not v:
                continue
            s = f"  {dt:7s} {key:4s} n={len(v):5d} median={statistics.median(v):.3g} min={min(v):.3g} max={max(v):.3g}"
            if key == "rtol" and dt in unit:
                s += f" | share rtol >= 4x unit roundoff ({4 * unit[dt]:.2g}): {sum(x >= 4 * unit[dt] for x in v) / len(v):.0%}"
            lines.append(s)
    lo = sorted([r for r in allc if r["n_loosen"]], key=lambda r: -float(r["max_loosen_factor"] or 1))
    lines.append(f"\nTOTAL: {len(allc)} tolerance-changing commits, {len(lo)} loosen, "
                 f"{sum(1 for r in allc if r['n_tighten'])} tighten, {len(uniq)} masked-bug candidates")
    lines.append("Top 40 loosening commits (factor = new/old tolerance):")
    for r in lo[:40]:
        lines.append(f"  {r['repo']:22s} {r['date']} x{r['max_loosen_factor']:<8} PR#{r['pr']:<6} {r['subject'][:90]}")
    open(f"{out_dir}/summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines[len(repos):]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

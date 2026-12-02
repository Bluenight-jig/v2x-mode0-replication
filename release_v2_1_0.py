#!/usr/bin/env python3
"""
release_v2_1_0.py -- prepares release v2.1.0 of github.com/Bluenight-jig/v2x-mode0-replication (second revision).
Run from the repository root, after the v2.1.0 patch has been applied. Nothing is committed or pushed by this script.

  python3 release_v2_1_0.py check    regenerates every round-2 output and the Section 7 tables and captions from the
                                     archived data, and checks them against the values verified for the manuscript;
                                     writes results/r2/REPORT.txt and results/r2/GEOMETRY.txt
  python3 release_v2_1_0.py stage    stages an EXPLICIT list of files (never `git add -A`); refuses any file over 50 MB
  python3 release_v2_1_0.py verify   after you commit: clones the local repository into a temporary directory and
                                     regenerates everything from the clone alone; checks it is identical to the commit

v2.1.0 adds the round-2 evaluations of Sections 7.9 and 7.10 (nothing trained); every result of Sections 7.2-7.8 is
unchanged from v2.0.1. See RELEASE_NOTES.md and r2/RUNBOOK.md.
"""
import csv, datetime, glob, hashlib, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
VERSION, TODAY = "2.1.0", datetime.date.today().isoformat()
MAX_BYTES = 50 * 1024 * 1024
PY = sys.executable

# sha256 of the text outputs verified against the manuscript (second revision, draft of 2 Dec 2026)
EXPECT = {
    "results/r2/REPORT.txt":    "5434d1a4accdb22e0780cdd2677dfc558c02de9c663b985efd68fdcb3b59619f",
    "GEOMETRY (body)":          "1c87bf1c26ec9defcd2e4aa61d765b3778552d92cbb11c6ea333892ec6d21a00",
    "tables/T_requirement.tex": "1eb6110c82f491f52c0fea5644b99fbc7c25f448da2049c71e3d0c262613a0bf",
    "tables/T1_critic.tex":     "df4b7595c15d5372e378fa539d8ae8db8731ebee4c4b8fc41718b4c25e745281",
    "tables/T_mode0b.tex":      "3765cb52c4fcdc55c52ff26c058e77b1e37d697db1e62af6c911efdf2b1d073a",
    "tables/T_rcu.tex":         "f9959bd0c1e5efe781bee07bf1b07359b2ac8cc104026a2055c649a63060485c",
    "tables/T_unseen.tex":      "4bf128cda055e39048e96a47bb3645cb4ad0e18cbd023213065dd423dc0d37e9",
    "figures/captions.md":      "3ef32238f0f92de192e96ee5d5519574b83f5488a743659266aeed992fea5821",
    "figures/captions_r2.md":   "997f4faffca843432bb3e74d1b6b3d31dac2a1e18aaaa09e5d553289393098b5",
}
FIGS_R1 = [f"figures/{n}.{e}" for n in ("fig7A_separation", "fig7B_ladder", "fig7C_partition", "fig7D_aoi") for e in ("pdf", "png")]
FIGS_R2 = ["figures/fig7E_rcu.pdf", "figures/fig7E_rcu.png"]
SUMMARY = ["results/_ci_summary_v2.csv", "results/_ci_summary_v2.json"]   # Sections 7.2-7.8: must not change

CHANGED = [".gitignore", ".zenodo.json", "CITATION.cff", "README.md", "RELEASE_NOTES.md", "REPRODUCE.md",
           "docs/REPRODUCIBILITY.md", "docs/SCHEMA.md", "make_figures.py", "ns3_bridge/v2x_bridge.cc",
           "figures/captions.md", "tables/T_requirement.tex", "tables/T1_critic.tex", "tables/T_mode0b.tex"] + FIGS_R1
NEW = ["release_v2_1_0.py", "r2/RUNBOOK.md", "r2/EVAL_REGISTER.csv", "r2/envs_r2.py", "r2/rcu_assign.py", "r2/r2_eval.py",
       "r2/run_grid.sh", "r2/run_extra.sh", "r2/make_r2_figures.py", "r2/geometry.py", "r2/time_assign.py",
       "scenarios/highway/highway_poisson.rou.xml", "figures/captions_r2.md", "tables/T_rcu.tex", "tables/T_unseen.tex",
       "results/r2/REPORT.txt", "results/r2/GEOMETRY.txt", "results/r2/TIMING.txt", "results/r2/CONTROL_console.txt"] + FIGS_R2
NEVER = ["checkpoints/", "train_d10_SMOKE", "results/r2smoke", "logs/r2smoke", "results/stage4b/"]   # stage4b JSON are already tracked


def fail(msg): sys.exit("STOPPED: " + msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd, cwd=REPO, out=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0: fail(f"{' '.join(cmd)} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    if out: Path(cwd, out).write_text(r.stdout)
    return r.stdout
def git(*a, cwd=REPO): return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)


def register():
    rows = list(csv.DictReader(open(REPO / "r2" / "EVAL_REGISTER.csv", encoding="utf-8")))
    if len(rows) != 137: fail(f"r2/EVAL_REGISTER.csv has {len(rows)} rows, expected 137 -- is the patch applied?")
    return rows


def data_files(rows):
    """Every result, array and log the register names; stops if any is missing or too large."""
    files, problems = [], []
    for r in rows:
        for k in ("result_json", "arrays_npz", "log"):
            p = REPO / r[k]
            if not p.exists(): problems.append(f"missing {r[k]}")
            elif r[k] not in files: files.append(r[k])
    labels = {r["label"] for r in rows}
    extra = [p.name for p in (REPO / "results" / "r2").glob("_*.json") if p.name[1:-5] not in labels] + \
            [p.name for p in (REPO / "results" / "r2").glob("*.npz") if p.name[:-4] not in labels]
    if extra: problems.append("results/r2 holds files the register does not list (smoke outputs?): " + ", ".join(sorted(extra)[:6]))
    if problems: fail("\n  " + "\n  ".join(problems))
    return files


def regenerate(cwd):
    """Every interval of Sections 7.2-7.8, the round-2 report and geometry, and every figure, table and caption,
    from the archived data in `cwd`."""
    run([PY, "stage4a_v2.py"], cwd=cwd)
    run([PY, "r2/r2_eval.py", "report"], cwd=cwd, out="results/r2/REPORT.txt")
    body = run([PY, "r2/geometry.py"], cwd=cwd)
    run([PY, "make_figures.py"], cwd=cwd)
    run([PY, "r2/make_r2_figures.py"], cwd=cwd)
    return body


def check():
    rows = register()
    if "archived evaluation (Stage 4b): the control" not in (REPO / "r2" / "r2_eval.py").read_text():
        fail("r2/r2_eval.py has no control comparator -- apply the v2.1.0 patch first")
    data_files(rows)
    keep = Path(tempfile.mkdtemp(prefix="v210_figs_"))                     # figures before regeneration
    for f in FIGS_R1 + FIGS_R2: shutil.copy2(REPO / f, keep / Path(f).name)
    print("regenerating (seconds) ...")
    body = regenerate(REPO)
    changed_figs = [f for f in FIGS_R1 + FIGS_R2 if sha(REPO / f) != sha(keep / Path(f).name)]
    for f in changed_figs: shutil.copy2(keep / Path(f).name, REPO / f)     # never release figures from another environment
    if git("diff", "--quiet", "--", *SUMMARY).returncode:
        git("checkout", "--", *SUMMARY)
        fail("stage4a_v2.py does not reproduce results/_ci_summary_v2.{csv,json} byte for byte in this environment "
             "(the committed files are restored). Run it with the environment of the README, or send the diff back.")
    bad = [k for k, v in EXPECT.items() if k != "GEOMETRY (body)" and sha(REPO / k) != v]
    if hashlib.sha256(body.encode()).hexdigest() != EXPECT["GEOMETRY (body)"]: bad.append("GEOMETRY (body)")
    (REPO / "results/r2/GEOMETRY.txt").write_text(f"# python3 r2/geometry.py -- archive machine, {TODAY}\n" + body)
    print(body)
    for k in EXPECT: print(f"  {'DIFFERS' if k in bad else 'ok     '}  {k}")
    for f in FIGS_R1 + FIGS_R2: print(f"  {'CHANGED' if f in changed_figs else 'same   '}  {f}")
    if bad:
        fail("these outputs differ from the verified ones: " + ", ".join(bad) +
             "\nSend them (and `pip list`) back before releasing; nothing has been staged.")
    if changed_figs:
        print("\nNOTE: the regenerated figures above differ byte-wise from the ones you had, so this environment is not the"
              " one in the README. The previous figures have been put back (the numbers and tables are verified);"
              f" the regenerated ones are not kept. Copies of the previous figures: {keep}")
    print(f"\nAll {len(EXPECT)} text outputs match. results/r2/REPORT.txt and results/r2/GEOMETRY.txt written. Next: stage.")


def stage():
    rows = register()
    files = CHANGED + NEW + data_files(rows)
    for f in files:
        if any(f.startswith(n) for n in NEVER): fail(f"{f} must not be released")
        p = REPO / f
        if not p.exists(): fail(f"missing {f}")
        if p.stat().st_size > MAX_BYTES: fail(f"{f} is over 50 MB")
    for f in ("r2/run_grid.sh", "r2/run_extra.sh"): (REPO / f).chmod(0o755)
    logs = [f for f in files if f.startswith("logs/")]                    # logs/ is ignored: add them by force
    other = [f for f in files if not f.startswith("logs/")]
    for chunk in range(0, len(other), 200):
        r = git("add", "--", *other[chunk:chunk + 200])
        if r.returncode: fail(r.stderr)
    r = git("add", "-f", "--", *logs)
    if r.returncode: fail(r.stderr)
    staged = git("diff", "--cached", "--name-status").stdout.split("\n")
    staged = [s for s in staged if s.strip()]
    stray = [s for s in staged if s.split("\t")[-1] not in files]
    print(f"staged {len(staged)} paths ({sum(s.startswith('A') for s in staged)} added, "
          f"{sum(s.startswith('M') for s in staged)} modified); results/r2: "
          f"{sum('results/r2/' in s for s in staged)}, logs/r2: {sum('logs/r2/' in s for s in staged)}")
    if stray: print("WARNING, staged but not in the release list:\n  " + "\n  ".join(stray))
    left = [l for l in git("status", "--porcelain").stdout.split("\n") if l.startswith("??") or l.startswith(" M")]
    if left: print(f"left unstaged ({len(left)}; expected: extra checkpoints, smoke files, Stage 4b arrays):\n  " +
                   "\n  ".join(left[:12]) + ("\n  ..." if len(left) > 12 else ""))
    print(f"\nNext: git commit -m \"Release v{VERSION}: round-2 evaluations (Sections 7.9, 7.10), no training\"; "
          "then python3 release_v2_1_0.py verify")


def verify():
    if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        fail("commit first: there are uncommitted changes to tracked files")
    tmp = Path(tempfile.mkdtemp(prefix="v210_verify_")) / "clone"
    r = git("clone", "--quiet", str(REPO), str(tmp), cwd=REPO.parent)
    if r.returncode: fail(r.stderr)
    print(f"cloned to {tmp}; regenerating from the clone alone ...")
    body = regenerate(tmp)
    committed = (tmp / "results/r2/GEOMETRY.txt").read_text().split("\n", 1)[1]
    diff = git("status", "--porcelain", cwd=tmp).stdout.rstrip()
    ok = not diff and body == committed
    print(diff or "  the clone regenerates every committed report, figure, table and caption byte for byte")
    if body != committed: print("  GEOMETRY.txt differs from r2/geometry.py's output")
    n = len(list((tmp / "results/r2").glob("*.npz")))
    print(f"  clone holds {n} round-2 arrays, {len(list((tmp / 'results/r2').glob('_*.json')))} summaries, "
          f"{len(list((tmp / 'logs/r2').glob('*.log')))} logs")
    if not ok: fail("the clone does not reproduce the commit. If only figures/*.pdf, figures/*.png and "
                    "results/_ci_summary_v2.* are listed, this Python environment is not the README's: rerun verify in it.")
    print(f"\nVerified. Next: git push, then publish the GitHub release v{VERSION} (Zenodo archives it).")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"check": check, "stage": stage, "verify": verify}.get(cmd, lambda: sys.exit(__doc__))()

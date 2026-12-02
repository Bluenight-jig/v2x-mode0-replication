#!/usr/bin/env python3
"""r2_eval.py -- round-2 revision experiments, EVALUATION ONLY (no training).

Run from the repository root.

S-A  unseen traffic realizations (archived policies and SB-SPS, unchanged):
  python3 r2/r2_eval.py sa --label A_mode0c_N10_seed1_gaefix_g05_ent01 --traffic seeded  --port 9406
  python3 r2/r2_eval.py sa --sbsps --N 10 --seed 1                      --traffic poisson --port 9416
  --traffic default | seeded | poisson   (see r2/envs_r2.py; 'default' is the archived realization: the control)

S-B  online rule-based RCU assignment (see r2/rcu_assign.py):
  python3 r2/r2_eval.py sb --N 10 --M 5 --seed 1 --port 9426
  python3 r2/r2_eval.py sb --N 10 --M 5 --seed 1 --stale 5   --port 9426
  python3 r2/r2_eval.py sb --N 10 --M 5 --seed 1 --loss 0.3  --port 9426
  python3 r2/r2_eval.py sb --N 10 --M 5 --seed 1 --noncomp 0.5 --port 9426
  python3 r2/r2_eval.py sb --N 10 --M 5 --seed 1 --outage 100 --port 9426

report:
  python3 r2/r2_eval.py report > results/r2/REPORT.txt
  Every configuration over its seeds; unseen-traffic runs next to the same policies on the archived
  realization; RCU runs next to their comparators; and the two control runs (default traffic, seed 1)
  next to the archived evaluation of the same policy and seed (Section 6.7).

Every evaluation: 100 episodes x 200 generation intervals, stochastic as in Stage 4b; it keeps every
vehicle's delivery probability, subchannel and position and writes
  results/r2/<label>.npz  and  results/r2/_<label>.json
with the Stage 4b metrics (stage4b_eval.compute_metrics, unchanged) in two windows -- the policy's own
(trained policies and pure RCU: from interval 0; anything with SB-SPS vehicles: from 40) and the common
window from interval 40 -- plus collision rates. Reads nothing it writes; never touches results/ outside r2/.
"""
import os, sys, re, json, time, pathlib, argparse, subprocess
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "r2"))
os.chdir(ROOT)
from stage4b_eval import compute_metrics          # the archived metric code, unchanged

OUT = ROOT / "results" / "r2"
LOCAL_BIN = ROOT / "ns3_bridge" / "v2x_bridge"
SB_WARMUP = 40


def bridge_binary(cfg):
    b = os.path.expanduser(cfg.get("bridge_binary", str(LOCAL_BIN)))
    return b if os.path.exists(b) else str(LOCAL_BIN)


def port_ok(p, binary):
    proc = subprocess.Popen([binary, f"--port={p}", "--fcGHz=5.9"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    alive = proc.poll() is None
    if alive:
        proc.terminate(); proc.wait(timeout=5)
    return alive


def collisions(sub, lengths, vc, warmup):
    """Safety within-class sharing, safety-with-M1 sharing, and any sharing for safety vehicles."""
    vc = np.asarray(vc); m0 = np.where(vc == 0)[0]; m1 = np.where(vc == 1)[0]
    w_in, w_x, any_ = [], [], []
    for e in range(len(lengths)):
        S = sub[e, warmup:int(lengths[e])]
        for row in S:
            for i in m0:
                same0 = any(row[j] == row[i] for j in m0 if j != i)
                same1 = any(row[j] == row[i] for j in m1)
                w_in.append(same0); w_x.append(same1); any_.append(same0 or same1)
    f = lambda x: float(np.mean(x)) if x else None
    return {"m0_within_class": f(w_in), "m0_with_m1": f(w_x), "m0_any": f(any_)}


def sbsps_factory(N, M, n_pwr, vc, seed):
    from sbsps_eval import SBSPSPolicy
    return lambda: SBSPSPolicy(N=N, M=M, n_pwr=n_pwr, vehicle_classes=vc, rule="rsrp", th0_dbm=-80.0,
                               demand_separation=False, M_m0=2, seed=seed, counter_lo=5, counter_hi=15)


def base_cfg(N, M, port):
    from sbsps_eval import load_cfg
    cfg = load_cfg()
    cfg.update({"n_vehicles": N, "n_subchannels": M, "demand_separation": False,
                "m0_subchannel_count": 2, "n_eval_episodes": 100, "ns3_port": port})
    return cfg


def run(args):
    import random
    from envs_r2 import V2XEnvR2
    if not port_ok(args.port, str(LOCAL_BIN)):
        sys.exit(f"Port {args.port} is not usable (a test bridge could not hold it). Choose another port; nothing was run.")
    passive = None
    if args.cmd == "sa" and args.sbsps:
        cfg = base_cfg(args.N, args.M, args.port)
        label = f"SA_{args.traffic}_SBSPS_rsrp80w40_N{args.N}" + (f"_M{args.M}" if args.M != 5 else "") + f"_seed{args.seed}"
        np.random.seed(args.seed)
        env = V2XEnvR2(dict(cfg, bridge_binary=bridge_binary(cfg)), traffic=args.traffic)
        obs, info = env.reset(); vc = env.vehicle_classes
        pol = sbsps_factory(args.N, args.M, env.n_pwr, vc, args.seed)()
        act = lambda o: pol.select_actions(o, vc, deterministic=False)[0]; reset_policy = pol.reset
        own_w = SB_WARMUP; kind = "sbsps"
    elif args.cmd == "sa":
        import torch
        from agents.mappo_mode0c import MAPPOTrainerMode0c
        ck = torch.load(f"checkpoints/{args.label}_actors.pt", map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"]); cfg["ns3_port"] = args.port; cfg["n_eval_episodes"] = 100
        cfg["bridge_binary"] = bridge_binary(cfg)
        seed = int(re.search(r"seed(\d+)", args.label).group(1))
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        label = f"SA_{args.traffic}_{args.label}"
        env = V2XEnvR2(cfg, traffic=args.traffic)
        obs, info = env.reset(); vc = env.vehicle_classes
        trainer = MAPPOTrainerMode0c(cfg, env.obs_dim, env.M * env.n_pwr, len(info["global_state"]))
        sds = ck["actor_state_dicts"]
        if len(sds) != len(trainer.actors):
            sys.exit(f"checkpoint has {len(sds)} actors, environment {len(trainer.actors)}")
        for a, sd in zip(trainer.actors, sds):
            a.load_state_dict(sd)
        if ck.get("architecture") == "mode_0b_hybrid_actors":
            from agents.mappo_mode0b import PASSIVE_DEFAULT
            v = [int(x) for x in vc]
            passive = {c: [i for i in range(len(v)) if v[i] == c][-PASSIVE_DEFAULT[c]:] for c in (0, 1)}
        act = lambda o: trainer.select_actions(o, vc, deterministic=False)[0]; reset_policy = lambda: None
        own_w = 0; kind = ck.get("architecture")
    else:  # sb
        from rcu_assign import RCUAssignPolicy
        cfg = base_cfg(args.N, args.M, args.port)
        tags = [f"stale{args.stale}" if args.stale else "", f"loss{args.loss:g}" if args.loss else "",
                f"noncomp{args.noncomp:g}" if args.noncomp else "", f"outage{args.outage}" if args.outage is not None else ""]
        variant = "_".join(t for t in tags if t) or "fresh"
        label = f"SB_{variant}_{args.traffic}_N{args.N}_M{args.M}_seed{args.seed}"
        np.random.seed(args.seed)
        env = V2XEnvR2(dict(cfg, bridge_binary=bridge_binary(cfg)), traffic=args.traffic)
        obs, info = env.reset(); vc = env.vehicle_classes
        pol = RCUAssignPolicy(args.N, args.M, env.n_pwr, vc, stale=args.stale, loss=args.loss, noncomp=args.noncomp,
                              outage_at=args.outage, seed=args.seed,
                              sbsps_factory=sbsps_factory(args.N, args.M, env.n_pwr, vc, args.seed + 1000))
        act = lambda o: pol.select_actions(o, vc)[0]; reset_policy = pol.reset
        own_w = SB_WARMUP if (args.noncomp or args.outage is not None) else 0
        kind = "rcu_assign"

    T, N, E = int(cfg["rollout_steps"]), int(cfg["n_vehicles"]), args.episodes
    M = int(cfg["n_subchannels"])
    pdr = np.full((E, T, N), np.nan, np.float32); sub = np.full((E, T, N), -1, np.int16)
    pos = np.zeros((E, T, N, 2), np.float32); lengths = np.zeros(E, np.int32)
    print(f"[R2] {label}: N={N} M={M} episodes={E} traffic={args.traffic} port={args.port}", flush=True)
    t0 = time.time()
    for e in range(E):
        env.realization = e
        obs, info = env.reset(); reset_policy()
        for t in range(T):
            a = act(obs)
            pos[e, t] = env._positions()
            obs, _, done, trunc, info = env.step(a)
            pdr[e, t] = info["pdr"]; sub[e, t] = info["subchannels"]; lengths[e] = t + 1
            if done or trunc:
                break
        if (e + 1) % 10 == 0 or e == 0:
            spe = (time.time() - t0) / (e + 1)
            print(f"  episode {e + 1:3d}/{E}   {spe:.1f} s/episode   about {spe * (E - e - 1) / 60:.0f} min left", flush=True)
    wall = time.time() - t0
    env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{label}.npz", pdr=pdr, subch=sub, pos=pos, lengths=lengths, classes=np.asarray(vc))
    rec = {"label": label, "kind": kind, "cmd": args.cmd, "traffic": args.traffic, "N": N, "M": M,
           "episodes": E, "own_warmup": own_w,
           "own_window": compute_metrics(pdr, sub, pos, lengths, vc, own_w, args.draws, passive=passive, M=M),
           "common_window_40": compute_metrics(pdr, sub, pos, lengths, vc, max(own_w, 40), args.draws, passive=passive, M=M),
           "collisions_common_40": collisions(sub, lengths, vc, 40),
           "wall_minutes": wall / 60}
    if args.cmd == "sb":
        rec["variant"] = {"stale": args.stale, "loss": args.loss, "noncomp": args.noncomp, "outage": args.outage,
                          "rule": pol.rule}
        rec["policy_stats"] = dict(pol.stats)
        if args.outage is not None:                      # before / after the RCU fails
            T0 = args.outage
            pre_len = np.minimum(lengths, T0)
            post = lambda a: a[:, T0:]
            rec["outage_split"] = {
                "before": compute_metrics(pdr[:, :T0], sub[:, :T0], pos[:, :T0], pre_len, vc, 40, args.draws, M=M),
                "after_all": compute_metrics(post(pdr), post(sub), post(pos), np.maximum(lengths - T0, 0), vc, 0, args.draws, M=M),
                "after_first_20": compute_metrics(pdr[:, T0:T0 + 20], sub[:, T0:T0 + 20], pos[:, T0:T0 + 20],
                                                  np.clip(lengths - T0, 0, 20), vc, 0, args.draws, M=M)}
    (OUT / f"_{label}.json").write_text(json.dumps(rec, indent=2))
    c = rec["common_window_40"]; k = rec["collisions_common_40"]
    print(f"\n  wall {wall / 60:.1f} min   [common window >= 40] safety {c['m0_pdr_mean']:.4f}  WIRC {c['wirc']:.4f}  "
          f"M1 {c['m1_pdr_mean']:.4f}  worst vehicle {c['worst_vehicle_delivery']:.4f}  peak AoI {c['aoi_peak']:.2f}  "
          f"safety within-class {k['m0_within_class']:.3f}  with-M1 {k['m0_with_m1']:.3f}")
    print(f"  saved {OUT / (label + '.npz')} and {OUT / ('_' + label + '.json')}")


# ------------------------------------------------------------------------------------------ report
def interval(xs):
    from ablation_stats import interval as iv
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m, lo, hi = iv(xs)
    return f"{m:.4f}" + (f" [{lo:.4f}, {hi:.4f}]" if lo is not None else f" (n={len(xs)})")


def _archived(labels):
    out = []
    for l in labels:
        for d in (ROOT / "results" / "stage4b", OUT):
            f = d / f"_{l}.json"
            if f.exists():
                out.append(json.loads(f.read_text())); break
    return out


# comparators for S-B, by operating point: (name, labels over seeds), looked up in Stage 4b and results/r2
COMPARATORS = {
    (4, 5):  [("Mode 0c (archived)", [f"A_mode0c_seed{k}_5000ep_gaefix_g05_ent01" for k in range(1, 6)]),
              ("SB-SPS (archived)", [f"SBSPS_rsrp80w40_N4_seed{k}" for k in range(1, 6)])],
    (10, 5): [("Mode 0c (archived)", [f"A_mode0c_N10_seed{k}_gaefix_g05_ent01" for k in range(1, 6)]),
              ("SB-SPS (archived)", [f"SBSPS_rsrp80w40_N10_seed{k}" for k in range(1, 6)])],
    (10, 7): [("Mode 0c shared pool (archived)", [f"A_mode0c_N10_M7_seed{k}_gaefix_g05_ent01" for k in (1, 2, 3)]),
              ("Mode 0c + partition pool 5 (archived)", [f"D_N10_M7_pool5_seed{k}_gaefix_g05_ent01" for k in (1, 2, 3)]),
              ("SB-SPS (new)", [f"SA_default_SBSPS_rsrp80w40_N10_M7_seed{k}" for k in range(1, 6)])],
    (20, 5): [("SB-SPS (new)", [f"SA_default_SBSPS_rsrp80w40_N20_seed{k}" for k in range(1, 6)])],
}


# comparators for S-B on unseen traffic: the S-A runs on the same realizations ({t} = seeded or poisson)
SAME_TRAFFIC = {
    (10, 5): [("Mode 0c", [f"SA_{{t}}_A_mode0c_N10_seed{k}_gaefix_g05_ent01" for k in range(1, 6)]),
              ("SB-SPS", [f"SA_{{t}}_SBSPS_rsrp80w40_N10_seed{k}" for k in range(1, 6)])],
}


def _print_block(name, rs, indent="   "):
    c = [r["common_window_40"] for r in rs]
    g = lambda f, src=c: interval([x.get(f) for x in src])
    print(f"{indent}{name} (n = {len(rs)}): safety {g('m0_pdr_mean')}   WIRC {g('wirc')}   M1 {g('m1_pdr_mean')}")
    print(f"{indent}   worst vehicle {g('worst_vehicle_delivery')}   share meeting 0.95 {g('share_vehicles_meeting_095')}   peak AoI {g('aoi_peak')}")
    k = [r.get("collisions_common_40") for r in rs if r.get("collisions_common_40")]
    if k:
        print(f"{indent}   safety within-class {g('m0_within_class', k)}   safety with M1 {g('m0_with_m1', k)}")


def run_report(_a):
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("_*.json"))]
    groups = {}
    for r in recs:
        groups.setdefault(re.sub(r"_seed\d+", "", r["label"]), []).append(r)
    print("R2 report -- common window (intervals >= 40); mean [95% t-interval over seeds]; judge with the rule of Section 6.7\n")
    for key, rs in sorted(groups.items()):
        print(f"== {key}")
        _print_block("this evaluation", rs)
        r0 = rs[0]
        if r0.get("outage_split"):
            for part in ("before", "after_first_20", "after_all"):
                o = [r["outage_split"][part] for r in rs]
                print(f"      outage {part:15s} safety {interval([x['m0_pdr_mean'] for x in o])}   WIRC {interval([x['wirc'] for x in o])}   M1 {interval([x['m1_pdr_mean'] for x in o])}")
        if r0["cmd"] == "sa":
            base = _archived([re.sub(r"^SA_[a-z]+_", "", r["label"]) for r in rs])
            if base:                                   # default traffic: the control against its archived seed
                _print_block("same policies and seeds, archived evaluation (Stage 4b): the control"
                             if r0["traffic"] == "default" else "same policies, archived realization (Stage 4b)", base)
        if r0["cmd"] == "sb" and r0["traffic"] == "default":
            for name, labels in COMPARATORS.get((r0["N"], r0["M"]), []):
                base = _archived(labels)
                if base:
                    _print_block(name + ", default traffic", base)
        elif r0["cmd"] == "sb":                        # compare on the same unseen realizations (S-A)
            for name, labels in SAME_TRAFFIC.get((r0["N"], r0["M"]), []):
                base = _archived([l.format(t=r0["traffic"]) for l in labels])
                if base:
                    _print_block(f"{name}, same {r0['traffic']} traffic (S-A)", base)
        print()


def main():
    ap = argparse.ArgumentParser(description="Round-2 evaluation-only experiments (S-A, S-B)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("sa"); a.add_argument("--label"); a.add_argument("--sbsps", action="store_true")
    a.add_argument("--N", type=int); a.add_argument("--M", type=int, default=5); a.add_argument("--seed", type=int)
    b = sp.add_parser("sb"); b.add_argument("--N", type=int, required=True); b.add_argument("--M", type=int, default=5)
    b.add_argument("--seed", type=int, required=True); b.add_argument("--stale", type=int, default=0)
    b.add_argument("--loss", type=float, default=0.0); b.add_argument("--noncomp", type=float, default=0.0)
    b.add_argument("--outage", type=int, default=None)
    for p in (a, b):
        p.add_argument("--traffic", default="default", choices=("default", "seeded", "poisson"))
        p.add_argument("--port", type=int, required=True); p.add_argument("--episodes", type=int, default=100)
        p.add_argument("--draws", type=int, default=20)
    sp.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "report":
        return run_report(args)
    if args.cmd == "sa" and not args.sbsps and not args.label:
        sys.exit("sa: give --label (a checkpoint) or --sbsps --N --seed")
    if args.cmd == "sa" and args.sbsps and (args.N is None or args.seed is None):
        sys.exit("sa --sbsps needs --N and --seed")
    run(args)


if __name__ == "__main__":
    main()

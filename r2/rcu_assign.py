"""rcu_assign.py -- round-2 revision, S-B: an online, rule-based RCU assignment (no learning).

Each generation interval the RCU assigns every compliant vehicle a subchannel from the
vehicle positions it holds (its zone model) and sends the assignment as an advisory.
Nothing is trained: the policy is a fixed rule, so whatever it achieves comes from
online zone-level information, not from privileged information used in training.

The rule (one conflict-graph colouring per interval, safety first)
-----------------------------------------------------------------
  * receiver of vehicle i: its nearest other vehicle, as the PHY scores it (Section 6.4);
  * the RCU PREDICTS each vehicle's delivery probability from the positions it holds and
    the channel STATISTICS of Section 6.4 (it cannot know the realized fading):
    mean received powers at 23 dBm with the TR 37.885 LOS path loss, noise -114 dBm,
    Rayleigh fading, and the link curve's 50% point (1.5 dB) as the decoding threshold:
        p_i = exp(-theta N0 / S_i) * prod_k 1 / (1 + theta I_k,i / S_i),  theta = 10^0.15,
    the standard outage probability of a Rayleigh-faded link with independently faded
    interferers. Shadowing is ignored. A co-channel transmitter that is itself i's
    receiver sits at the 1 m floor, so i's message is predicted lost (the half-duplex
    loss of Section 6.4);
  * each vehicle in turn is placed on the subchannel that is best for the whole zone's
    prediction, compared lexicographically: (1) the WORST predicted safety delivery,
    higher is better; (2) the total predicted safety delivery; (3) the total predicted M1
    delivery; then its previous subchannel, the fewest occupants, the lowest index.
    In (1) and (2), differences within TOL = 0.005 count as ties -- the minimum meaningful
    difference of the paper's lexicographic rule (Section 6.7). Protecting the worst
    safety vehicle first matches the paper's tail metrics; ranking by total safety alone
    would pile every M1 vehicle onto the one safety vehicle it disturbs least;
  * greedy placement, safety vehicles first, then single-vehicle improvement passes until
    nothing changes (at most 10). TOL and the order were fixed after a single-seed pilot at
    the critical load, which removed two defects of earlier drafts (r2/RUNBOOK.md); nothing
    was changed once the formal runs began.
  No partition is configured. Whether an M1 vehicle shares a safety vehicle's subchannel,
  and whether two safety vehicles share one, is decided by the prediction alone. What that
  produced in the runs (Section 7.9 of the manuscript; r2/RUNBOOK.md): on the archived
  traffic at the critical load, no two safety vehicles share and the five M1 vehicles end up
  on two of the five safety subchannels; with M = 7, 35% of safety vehicles share with a
  distant M1 vehicle; under random arrivals, safety vehicles sometimes share with each
  other where the prediction allows it.

Imperfections (R5-2c: delay, loss, stale state, non-compliance, fallback)
--------------------------------------------------------------------------
  stale   K   the RCU uses positions K intervals older than the decision (K x 100 ms);
              K = 0 is already one interval behind the PHY, which scores positions after
              the mobility step
  loss    p   each compliant vehicle misses the advisory with probability p in each
              interval and keeps its last subchannel (an advisory remains valid until
              replaced)
  noncomp q   round(q x N) vehicles, drawn per episode, ignore the RCU and run SB-SPS;
              the RCU hears their reservations and treats their subchannels as fixed
  outage  T   the RCU fails at interval T; from then on every vehicle runs SB-SPS,
              starting from the subchannel it holds, with a fresh reselection counter
"""
import collections
import numpy as np

POWER_IDX_23DBM = 4          # V2XEnv.POWER_DBM = [-10, 0, 10, 16, 23]


FC_GHZ, TX_DBM, NOISE_DBM = 5.9, 23.0, -114.0
TOL = 0.005


def _gain_mw(D):
    """Mean received power in mW at 23 dBm over distance D (metres; floored at 1 m)."""
    pl = 32.4 + 20.0 * np.log10(FC_GHZ) + 20.0 * np.log10(np.maximum(D, 1.0))
    return 10.0 ** ((TX_DBM - pl) / 10.0)


THETA = 10.0 ** 0.15                                        # the link curve's 50% point, 1.5 dB


class ZoneModel:
    """The RCU's prediction from positions: receivers, mean powers, predicted delivery."""

    def __init__(self, P):
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        Dn = D.copy(); np.fill_diagonal(Dn, np.inf)
        self.rx = Dn.argmin(axis=1)
        G = _gain_mw(D)                                     # G[k, r]: k's power at r
        self.S = G[np.arange(len(P)), self.rx]               # own signal at own receiver
        R = THETA * G[:, self.rx] / self.S[None, :]          # R[k, i] = theta I_k,i / S_i
        np.fill_diagonal(R, 0.0)
        self.logq = -np.log1p(R)                             # log of 1 / (1 + R)
        self.lognoise = -THETA * (10.0 ** (NOISE_DBM / 10.0)) / self.S

    def predict(self, ch):
        """Predicted delivery of every placed vehicle (ch >= 0) under assignment ch."""
        placed = ch >= 0
        same = (ch[:, None] == ch[None, :]) & placed[:, None] & placed[None, :]
        return np.exp(self.lognoise + (self.logq * same).sum(axis=0))


def assign(P, vc, M, prev=None, fixed=None, pools=None, passes=10):
    """Return a subchannel per vehicle. fixed: {i: ch} for vehicles the RCU cannot steer."""
    N = len(P); vc = np.asarray(vc)
    fixed = fixed or {}
    prev = np.full(N, -1, int) if prev is None else np.asarray(prev, int)
    pools = pools or [np.arange(M)] * N
    Z = ZoneModel(np.asarray(P, float))
    ch = np.full(N, -1, int)
    for i, k in fixed.items():
        ch[i] = k
    free = [i for i in range(N) if i not in fixed]
    crowd = (-Z.logq).sum(axis=1)                           # how much a vehicle disturbs others
    order = sorted([i for i in free if vc[i] == 0], key=lambda i: -crowd[i]) + \
            sorted([i for i in free if vc[i] == 1], key=lambda i: -crowd[i])
    is_s = vc == 0

    def best(i):
        cands = []
        for k in pools[i]:
            trial = ch.copy(); trial[i] = k
            p = Z.predict(trial); placed = trial >= 0
            ps, p1 = p[placed & is_s], p[placed & ~is_s]
            cands.append((float(ps.min()) if ps.size else 1.0, float(ps.sum()), float(p1.sum()),
                          0 if k == prev[i] else 1, int((ch == k).sum() - (ch[i] == k)), int(k)))
        top = max(c[0] for c in cands)
        c1 = [c for c in cands if c[0] >= top - TOL]
        top2 = max(c[1] for c in c1)
        c2 = [c for c in c1 if c[1] >= top2 - TOL]
        return min(c2, key=lambda c: (-c[2], c[3], c[4], c[5]))[5]

    for i in order:
        ch[i] = best(i)
    for _ in range(passes):
        changed = False
        for i in order:
            k = best(i)
            if k != ch[i]:
                ch[i] = k; changed = True
        if not changed:
            break
    return ch


class RCUAssignPolicy:
    """Same select_actions signature as the trainers and SBSPSPolicy."""

    def __init__(self, N, M, n_pwr, vehicle_classes, stale=0, loss=0.0, noncomp=0.0,
                 outage_at=None, seed=0, sbsps_factory=None):
        self.N, self.M, self.n_pwr = int(N), int(M), int(n_pwr)
        self.vc = np.asarray(vehicle_classes, int)
        self.stale, self.loss, self.noncomp_q = int(stale), float(loss), float(noncomp)
        self.outage_at = outage_at
        self.rule = f"predicted-delivery colouring, safety first, TOL={TOL}"
        self.rng = np.random.default_rng(seed)
        self.sbsps_factory = sbsps_factory                  # builds an SBSPSPolicy for all N
        self.stats = collections.Counter()
        self.reset()

    def reset(self):
        self.t = 0
        self.hist = collections.deque(maxlen=self.stale + 1)
        self.actual = None                                  # subchannels used last interval
        k = int(round(self.noncomp_q * self.N))
        self.noncompliant = set(self.rng.choice(self.N, size=k, replace=False).tolist()) if k else set()
        self.sb = self.sbsps_factory() if (self.noncompliant or self.outage_at is not None) else None
        self.in_outage = False

    def _sbsps_step(self, obs):
        a, _ = self.sb.select_actions(obs, self.vc, deterministic=False)
        return a // self.n_pwr

    def select_actions(self, obs, vc=None, deterministic=False):
        obs = np.asarray(obs, np.float64)
        P_now = obs[:, :2] * 1000.0
        self.hist.append(P_now.copy())
        P_known = self.hist[0]                              # K intervals old (or the oldest kept)
        prev = self.actual if self.actual is not None else np.full(self.N, -1, int)

        if self.outage_at is not None and self.t >= self.outage_at:
            if not self.in_outage:                          # fall back: keep what you hold
                self.sb.subch = prev.copy()
                self.sb.counter = self.sb.rng.integers(self.sb.counter_lo, self.sb.counter_hi + 1, size=self.N)
                self.sb.hist.clear(); self.sb.hist.append(prev.copy())
                self.in_outage = True
            ch = self._sbsps_step(obs)
            self.stats["outage_intervals"] += 1
        else:
            fixed = {}
            if self.noncompliant:
                sb_ch = self._sbsps_step(obs)
                for i in self.noncompliant:
                    fixed[i] = int(sb_ch[i])                # the RCU hears their reservations
            rcu = assign(P_known, self.vc, self.M, prev=prev, fixed=fixed)
            ch = rcu.copy()
            if self.loss > 0 and self.actual is not None:
                missed = (self.rng.random(self.N) < self.loss)
                for i in range(self.N):
                    if missed[i] and i not in self.noncompliant:
                        ch[i] = prev[i]; self.stats["advisory_missed"] += 1
            if self.sb is not None:                         # SB-SPS senses what was actually used
                self.sb.subch = ch.copy()
                if self.sb.hist: self.sb.hist[-1] = ch.copy()
        if self.sb is not None and self.in_outage and self.sb.hist:
            self.sb.hist[-1] = ch.copy()
        self.actual = np.asarray(ch, int).copy()
        self.t += 1
        return (self.actual * self.n_pwr + POWER_IDX_23DBM).astype(np.int64), None

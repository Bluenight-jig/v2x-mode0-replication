"""envs_r2.py -- round-2 revision: traffic realizations for S-A (evaluation only).

V2XEnvR2 is the archived V2XEnv with one change: before each reset, the caller may set
`env.realization = e`, and SUMO is then started with that realization's seed (and, for
'poisson', the random-arrival route file). Everything else -- reset warm-up, observation,
PHY bridge, reward -- is inherited unchanged.

traffic = 'default'  SUMO's built-in seed, i.e. the archived realization (the control:
                     identical to --seed 23423, checked 26 Nov 2026)
          'seeded'   archived route file (regular 1200 veh/h); SUMO seed = seed_base + e, so
                     SUMO's random driver behaviour differs per episode: the speed fluctuations
                     of the Krauss model (sigma stays 0.5) and, with them, the lane changes
          'poisson'  random arrivals at the same mean rate (highway_poisson.rou.xml);
                     SUMO seed = seed_base + e, so gaps and driving both differ per episode
"""
import pathlib
import traci
from envs.v2x_env import V2XEnv

ROOT = pathlib.Path(__file__).resolve().parent.parent
POISSON_ROUTES = str(ROOT / "scenarios" / "highway" / "highway_poisson.rou.xml")
TRAFFIC = ("default", "seeded", "poisson")


class V2XEnvR2(V2XEnv):
    def __init__(self, cfg, traffic="default", seed_base=10000):
        if traffic not in TRAFFIC:
            raise ValueError(f"traffic must be one of {TRAFFIC}")
        super().__init__(cfg)
        self.traffic, self.seed_base, self.realization = traffic, int(seed_base), 0

    def sumo_extra_args(self):
        if self.traffic == "default":
            return []
        extra = ["--seed", str(self.seed_base + int(self.realization))]
        if self.traffic == "poisson":
            extra += ["--route-files", POISSON_ROUTES]
        return extra

    def reset(self, seed=None, options=None):
        extra = self.sumo_extra_args()
        if not extra:
            return super().reset(seed=seed, options=options)
        orig = traci.start

        def start(cmd, *a, **k):              # append the realization's arguments
            return orig(list(cmd) + extra, *a, **k)

        traci.start = start
        try:
            return super().reset(seed=seed, options=options)
        finally:
            traci.start = orig

"""Emit the MEM-01 job list (one line per process) for run_all.sh."""
SWEEP = {"fa": 60000, "fa_kda": 30000, "fa_swa": 100000}
# 0.5 x / 0.8 x the cold peak in-use blocks from results/calib (identical in all arms)
CAP = {"fa": 9220, "fa_kda": 898, "fa_swa": 9411}
CHURN = {"fa": 1544, "fa_kda": 168, "fa_swa": 1892}
ARMS = [("base", "native"), ("cand", "block"), ("cand", "auto")]
HEAD = [("head", "block"), ("head", "auto")]
jobs = []
for L in ["fa", "fa_kda", "fa_swa"]:
    for t, m in ARMS:
        a = f"{t} {m} {L}"
        jobs += [f"{a} static tm 0 0 r1",
                 f"{a} branches tm {SWEEP[L]} 0 r1", f"{a} branches rss {SWEEP[L]} 0 r1",
                 f"{a} branches rss {SWEEP[L]} 0 r2",
                 f"{a} turns tm {SWEEP[L]} 0 r1", f"{a} turns rss {SWEEP[L]} 0 r1",
                 f"{a} prefix tm {SWEEP[L]} 0 r1",
                 f"{a} capacity rss {CAP[L]} 0 r1", f"{a} capacity rss {CAP[L]} 1 r1",
                 f"{a} churn tm {CHURN[L]} 0 r1", f"{a} churn rss {CHURN[L]} 0 r1"]
    for t, m in HEAD:
        a = f"{t} {m} {L}"
        jobs += [f"{a} churn tm {CHURN[L]} 0 r1", f"{a} branches tm {SWEEP[L]} 0 r1"]
# longest first
order = {"churn": 0, "turns": 1, "branches": 2, "prefix": 3, "static": 4, "capacity": 5}
jobs.sort(key=lambda j: (order[j.split()[3]], j.split()[4] != "tm"))
print("\n".join(jobs))

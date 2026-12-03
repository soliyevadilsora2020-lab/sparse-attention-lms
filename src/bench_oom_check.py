"""Re-runs the configurations at 4096 steps and records the process exit code.
Exit code -9 means the process was killed by the operating system (out of memory)."""
import subprocess, sys, json, datetime
from bench_memory import CHILD
log = []
for attn in ["full", "sparse"]:
    r = subprocess.run([sys.executable, "-c", CHILD, attn, "4096", "8", "32"], capture_output=True, text=True)
    log.append({"attn": attn, "L": 4096, "returncode": r.returncode,
                "stdout": r.stdout.strip()[-300:], "stderr_tail": r.stderr.strip()[-300:]})
    print(log[-1], flush=True)
import os
mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
json.dump({"date": str(datetime.date.today()), "physical_memory_gb": round(mem_gb, 2), "runs": log},
          open("../results/bench_4096_oom_check.json", "w"), indent=1)

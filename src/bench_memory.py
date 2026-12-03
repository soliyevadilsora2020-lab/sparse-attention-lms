"""Peak memory and time of one training step (forward + backward), CPU.

Each configuration runs in a fresh subprocess; peak resident memory
(ru_maxrss) is measured after a warm-up baseline, so the reported value is
the additional memory of the step.  Time: median of 5 steps after 2 warm-ups.
"""
import json, subprocess, sys

CHILD = r"""
import resource, time, json, sys, torch
torch.manual_seed(0); torch.set_num_threads(2)
sys.path.insert(0, '.')
from models import HeteroTransformer
attn, L, B, blk = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
m = HeteroTransformer(6, 3, L, d=32, h=4, layers=2, attn=attn, block=blk, drop=0.0)
opt = torch.optim.AdamW(m.parameters(), 1e-3)
tab, seq, y = torch.randn(B, 6), torch.rand(B, L, 3), torch.randint(0, 2, (B,)).float()
# tiny warm-up to load kernels, then baseline memory
m2 = HeteroTransformer(6, 3, 16, d=32, h=4, layers=2, attn=attn, block=blk)
m2(torch.randn(1, 6), torch.rand(1, 16, 3)).sum().backward()
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
ts = []
for i in range(7):
    t0 = time.perf_counter()
    opt.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(m(tab, seq), y)
    loss.backward(); opt.step()
    ts.append(time.perf_counter() - t0)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
ts = sorted(ts[2:])
print(json.dumps({"attn": attn, "L": L, "B": B, "block": blk,
                  "mem_mb": (peak - base) / 1024, "time_s": ts[len(ts)//2]}))
"""

if __name__ == "__main__":
    res = []
    for L in [256, 512, 1024, 2048, 4096]:
        for attn in ["full", "sparse"]:
            out = subprocess.run([sys.executable, "-c", CHILD, attn, str(L), "8", "32"],
                                 capture_output=True, text=True, timeout=1800)
            if out.returncode != 0:
                print("FAIL", attn, L, out.stderr[-300:]); continue
            r = json.loads(out.stdout.strip().splitlines()[-1]); res.append(r); print(r, flush=True)
    json.dump(res, open("results_memory.json", "w"), indent=1)

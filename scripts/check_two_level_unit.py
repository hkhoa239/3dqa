"""
CPU unit checks of llava/model/two_level.py (no model, no data):
  U1 compute_M matches CORA Eq. 1 (n_L = 28, L = 16, r = 1/2 -> M = 28K/22) and the compute is matched.
  U2 (P1) tau below every pairwise squared distance: the solver started at the top-B by a returns it unchanged, and
     the top-B by a has the smallest J_tau among 2,000 random B-sets.
  U3 (P3) Lloyd never increases J_tau of the centres (trace monotone), and J_tau(output) <= J_tau(init), for random
     data, masses, inits and tau in {0.3, 1, 3, 10} x NN scale.
  U4 (P2) tau = inf: the centres equal a plain weighted Lloyd from the same init.
  U5 exactly B distinct indices in every case; tau = 0 returns the init.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "LLaVA-NeXT"))
from llava.model import two_level as tl  # noqa: E402

torch.manual_seed(0)
ok = {}

# U1
M, B = tl.compute_M(787, 28, 16, 0.5)
ok["U1"] = (M == round(28 * 787 / 22)) and abs((16 * M + 12 * B) - 28 * 787) <= 16
print("U1", M, B, 16 * M + 12 * B, 28 * 787, ok["U1"])

# U2
n, d, B = 60, 5, 12
Z = torch.randn(n, d)
a = torch.rand(n) + 0.1
D = torch.cdist(Z, Z).pow(2)
D.fill_diagonal_(float("inf"))
tau = float(D.min()) * 0.5
top = torch.topk(a, B).indices
out = tl.jtau_select(Z, a, B, top, tau)
same = set(out.tolist()) == set(top.tolist())
jt = tl.j_tau(Z, a, top, tau)
rand_best = min(tl.j_tau(Z, a, torch.randperm(n)[:B], tau) for _ in range(2000))
ok["U2"] = same and jt <= rand_best + 1e-9
print("U2 solver keeps top-B:", same, "| J(top-B) %.5f <= best random %.5f" % (jt, rand_best), ok["U2"])

# U3, U5
mono, better, exact = True, True, True
for trial in range(40):
    n = int(torch.randint(40, 400, (1,)))
    d = int(torch.randint(3, 40, (1,)))
    B = int(torch.randint(2, n // 2, (1,)))
    Z = torch.randn(n, d) * torch.rand(1, d) * 3
    a = torch.rand(n).pow(3) + 1e-3
    s = tl.nn_scale(Z, a)
    for c in (0.3, 1.0, 3.0, 10.0):
        init = torch.randperm(n)[:B]
        tr = []
        out = tl.jtau_select(Z, a, B, init, c * s, T=15, trace=tr)
        mono &= all(tr[i + 1] <= tr[i] * (1 + 1e-6) + 1e-9 for i in range(len(tr) - 1))
        better &= tl.j_tau(Z, a, out, c * s) <= tl.j_tau(Z, a, init, c * s) * (1 + 1e-6) + 1e-9
        exact &= out.numel() == B and int(out.unique().numel()) == B
    out0 = tl.jtau_select(Z, a, B, init, 0.0)
    exact &= torch.equal(out0, init)
ok["U3"] = mono and better
ok["U5"] = exact
print("U3 monotone:", mono, "| J(out) <= J(init):", better, ok["U3"])
print("U5 exactly B distinct, tau=0 -> init:", exact)

# U4: centres under tau = inf equal a plain weighted Lloyd
n, d, B = 200, 8, 20
Z = torch.randn(n, d)
a = torch.rand(n) + 0.05
init = torch.randperm(n)[:B]
C = Z[init].clone()
for _ in range(10):
    asg = torch.cdist(Z, C).argmin(1)
    W = torch.zeros(B).index_add_(0, asg, a)
    S = torch.zeros(B, d).index_add_(0, asg, a[:, None] * Z)
    C = torch.where((W > 0)[:, None], S / W.clamp_min(1e-30)[:, None], C)
ref_J = float((a * torch.cdist(Z, C).pow(2).min(1).values).sum())
tr = []
tl.jtau_select(Z, a, B, init, float("inf"), T=10, trace=tr)
ok["U4"] = abs(tr[-1] - ref_J) <= 1e-4 * ref_J
print("U4 tau=inf J of centres %.6f vs plain weighted Lloyd %.6f" % (tr[-1], ref_J), ok["U4"])
print("ALL PASS" if all(ok.values()) else f"FAIL {ok}")

# ---------------------------------------------------------------- round 2: greedy facility-location solver
import itertools, math  # noqa: E401,E402
ok2 = {}
# U6: tau below every pairwise squared distance -> greedy = top-B by a
n, d, B = 50, 4, 10
Z = torch.randn(n, d); a = torch.rand(n) + 0.1
D = torch.cdist(Z, Z).pow(2); D.fill_diagonal_(float("inf"))
g = tl.fl_greedy_select(Z, a, B, float(D.min()) * 0.5)
ok2["U6"] = set(g.tolist()) == set(torch.topk(a, B).indices.tolist())
# U7: greedy gain >= (1 - 1/e) x brute-force optimum (tiny instances, exhaustive)
worst = 1.0
for trial in range(30):
    n, B = 12, 3
    Z = torch.randn(n, 3); a = torch.rand(n) + 0.05
    for tau in (0.5, 2.0, float("inf")):
        t_ = float(torch.cdist(Z, Z).pow(2).max()) if math.isinf(tau) else tau
        G = lambda S: float(t_ * a.sum()) - tl.j_tau(Z, a, torch.tensor(S), t_)
        opt = max(G(list(S)) for S in itertools.combinations(range(n), B))
        gr = G(tl.fl_greedy_select(Z, a, B, tau).tolist())
        worst = min(worst, gr / opt if opt > 0 else 1.0)
ok2["U7"] = worst >= 1 - 1 / math.e
# U8: guard -> J(output) <= J(guard); exactly B distinct
fine = True
for trial in range(20):
    n = int(torch.randint(30, 200, (1,))); B = int(torch.randint(2, n // 2, (1,)))
    Z = torch.randn(n, 6); a = torch.rand(n).pow(2) + 1e-3
    s = tl.nn_scale(Z, a)
    for c in (1.0, 4.0, float("inf")):
        tau = c * s
        gd = torch.randperm(n)[:B]
        out = tl.fl_greedy_select(Z, a, B, tau, guard=gd)
        t_ = float(torch.cdist(Z, Z).pow(2).max()) if math.isinf(tau) else tau
        fine &= tl.j_tau(Z, a, out, t_) <= tl.j_tau(Z, a, gd, t_) + 1e-6 and out.numel() == B and int(out.unique().numel()) == B
ok2["U8"] = fine
print("U6 greedy tau->0 = top-B:", ok2["U6"], "| U7 worst greedy/opt %.3f >= %.3f:" % (worst, 1 - 1 / math.e), ok2["U7"],
      "| U8 guard + exact B:", ok2["U8"])
print("ROUND2 ALL PASS" if all(ok2.values()) else f"ROUND2 FAIL {ok2}")

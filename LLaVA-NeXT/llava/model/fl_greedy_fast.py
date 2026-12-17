"""
Fast exact greedy for the truncated transport cut of the two-level track (two_level.fl_greedy_select, question-free).

G(S) = sum_t a_t max_{j in S} s_tj with s_tj = max(0, tau - ||z_t - z_j||^2). For tau = c x NN scale the matrix s is
sparse (each token has few neighbours within tau), and s is symmetric. Lazy greedy (Minoux 1978): a max-heap of
upper bounds on the marginal gains; pop the top, recompute its exact gain sum_{t in col j} a_t max(0, s_tj - cur_t)
in float64; select it if it still beats the next entry (ties: lowest index, as torch.argmax in the reference),
otherwise push it back. Submodularity makes stored gains valid upper bounds, so the output is the exact greedy
sequence (same as the dense reference up to float32 rounding of near-ties).
GPU part: one cdist (shared with the tau scale), threshold, nonzero; CPU part: the heap loop (C++, torch extension).
"""
import math

import torch
from torch.utils.cpp_extension import load_inline

_CPP = r"""
#include <torch/extension.h>
#include <queue>
#include <vector>
#include <algorithm>

struct E { double g; int64_t j; };
struct Cmp { bool operator()(const E& x, const E& y) const {      // max-heap on g, then lowest j
  return x.g < y.g || (x.g == y.g && x.j > y.j); } };

torch::Tensor fl_lazy_greedy(torch::Tensor indptr, torch::Tensor indices, torch::Tensor data, torch::Tensor a, int64_t B) {
  auto ip = indptr.accessor<int64_t, 1>();
  auto ix = indices.accessor<int64_t, 1>();
  auto dv = data.accessor<double, 1>();
  auto av = a.accessor<double, 1>();
  const int64_t n = a.size(0);
  std::vector<double> cur(n, 0.0);
  std::vector<char> taken(n, 0);
  std::priority_queue<E, std::vector<E>, Cmp> pq;
  for (int64_t j = 0; j < n; ++j) {                 // s symmetric: column j = row j
    double g = 0.0;
    for (int64_t p = ip[j]; p < ip[j + 1]; ++p) g += av[ix[p]] * dv[p];
    pq.push({g, j});
  }
  std::vector<int64_t> out;
  out.reserve(B);
  while ((int64_t)out.size() < B && !pq.empty()) {
    E top = pq.top(); pq.pop();
    if (taken[top.j]) continue;
    double g = 0.0;
    for (int64_t p = ip[top.j]; p < ip[top.j + 1]; ++p) g += av[ix[p]] * std::max(0.0, dv[p] - cur[ix[p]]);
    if (!pq.empty()) {
      const E& nx = pq.top();
      if (g < nx.g || (g == nx.g && top.j > nx.j)) { pq.push({g, top.j}); continue; }
    }
    taken[top.j] = 1;
    out.push_back(top.j);
    for (int64_t p = ip[top.j]; p < ip[top.j + 1]; ++p) {
      const int64_t t = ix[p];
      if (dv[p] > cur[t]) cur[t] = dv[p];
    }
  }
  return torch::tensor(out, torch::dtype(torch::kInt64));
}

// rectangular facility location: clients t (mass a_t), facilities j (columns); colptr / rowidx / data = CSC of
// s_tj > 0. Same lazy greedy (exact float64 gain recomputation, ties -> lowest facility index).
torch::Tensor fl_lazy_greedy_csc(torch::Tensor colptr, torch::Tensor rowidx, torch::Tensor data, torch::Tensor a, int64_t B) {
  auto cp = colptr.accessor<int64_t, 1>();
  auto ri = rowidx.accessor<int64_t, 1>();
  auto dv = data.accessor<double, 1>();
  auto av = a.accessor<double, 1>();
  const int64_t nf = colptr.size(0) - 1;
  const int64_t nc = a.size(0);
  std::vector<double> cur(nc, 0.0);
  std::vector<char> taken(nf, 0);
  std::priority_queue<E, std::vector<E>, Cmp> pq;
  for (int64_t j = 0; j < nf; ++j) {
    double g = 0.0;
    for (int64_t p = cp[j]; p < cp[j + 1]; ++p) g += av[ri[p]] * dv[p];
    pq.push({g, j});
  }
  std::vector<int64_t> out;
  out.reserve(B);
  while ((int64_t)out.size() < B && !pq.empty()) {
    E top = pq.top(); pq.pop();
    if (taken[top.j]) continue;
    double g = 0.0;
    for (int64_t p = cp[top.j]; p < cp[top.j + 1]; ++p) g += av[ri[p]] * std::max(0.0, dv[p] - cur[ri[p]]);
    if (!pq.empty()) {
      const E& nx = pq.top();
      if (g < nx.g || (g == nx.g && top.j > nx.j)) { pq.push({g, top.j}); continue; }
    }
    taken[top.j] = 1;
    out.push_back(top.j);
    for (int64_t p = cp[top.j]; p < cp[top.j + 1]; ++p) {
      const int64_t t = ri[p];
      if (dv[p] > cur[t]) cur[t] = dv[p];
    }
  }
  return torch::tensor(out, torch::dtype(torch::kInt64));
}
"""

_ext = None


def _load():
    global _ext
    if _ext is None:
        _ext = load_inline(name="fl_lazy_greedy_ext2", cpp_sources=_CPP, functions=["fl_lazy_greedy", "fl_lazy_greedy_csc"],
                           extra_cflags=["-O3"], verbose=False)
    return _ext


@torch.no_grad()
def fl_greedy_rect(Zc, a, Zf, B, tau):
    """exactly B distinct facility indices (rows of Zf) by greedy maximization of
    G(S) = sum_t a_t max_{j in S} max(0, tau - ||zc_t - zf_j||^2)  (clients Zc, masses a; facility location,
    monotone submodular: greedy >= (1 - 1/e) max G)"""
    nf = Zf.shape[0]
    if B >= nf:
        return torch.arange(nf, device=Zf.device)
    S = (tau - torch.cdist(Zc, Zf).pow(2)).clamp_min(0)
    nz = (S > 0).nonzero()
    rows, cols = nz[:, 0], nz[:, 1]
    order = torch.sort(cols, stable=True).indices
    rows, cols = rows[order], cols[order]
    vals = S[rows, cols].double().cpu()
    colptr = torch.zeros(nf + 1, dtype=torch.long)
    colptr[1:] = torch.cumsum(torch.bincount(cols, minlength=nf).cpu(), 0)
    sel = _load().fl_lazy_greedy_csc(colptr, rows.cpu(), vals, a.double().cpu(), int(B))
    assert sel.numel() == B and int(sel.unique().numel()) == B, (sel.numel(), B)
    return sel.to(Zf.device)


def nn_scale_from_D(D, a):
    """two_level.nn_scale computed from a given squared-distance matrix (same arithmetic)"""
    D = D.clone()
    D.fill_diagonal_(float("inf"))
    d = D.min(1).values
    o = torch.argsort(d)
    cw = torch.cumsum(a[o], 0)
    return float(d[o][int(torch.searchsorted(cw, cw[-1] * 0.5).clamp_max(d.numel() - 1))])


@torch.no_grad()
def fl_greedy_fast(Z, a, B, c=1.0):
    """exactly B distinct indices: greedy maximization of G with tau = c x nn_scale(Z, a) (finite c only)"""
    assert not math.isinf(c)
    n = Z.shape[0]
    if B >= n:
        return torch.arange(n, device=Z.device)
    D = torch.cdist(Z, Z).pow(2)
    tau = c * nn_scale_from_D(D, a)
    S = (tau - D).clamp_min(0)
    nz = (S > 0).nonzero()                                   # row-major order
    rows, cols = nz[:, 0], nz[:, 1]
    vals = S[rows, cols].double().cpu()
    indptr = torch.zeros(n + 1, dtype=torch.long)
    indptr[1:] = torch.cumsum(torch.bincount(rows, minlength=n).cpu(), 0)
    sel = _load().fl_lazy_greedy(indptr, cols.cpu(), vals, a.double().cpu(), int(B))
    assert sel.numel() == B and int(sel.unique().numel()) == B, (sel.numel(), B)
    return sel.to(Z.device)

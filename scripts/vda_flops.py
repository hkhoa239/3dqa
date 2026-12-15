"""FLOPs model (MACs) for Qwen2-7B prefill: active rows, frozen-visible rows (K/V projection only), causal attention."""
D, DKV, DFF, H, HD, NL = 3584, 512, 18944, 28, 128, 28
LIN = D*D + 2*D*DKV + D*D + 3*D*DFF          # q, k, v, o, gate/up/down per active row
KVP = 2*D*DKV                                # frozen row: k, v projections only
ATT = 2*H*HD                                 # q.k and a.v per (query, key) pair
def layer(act, frz, extra):                  # extra = system + newline + text rows (always active)
    q = act + extra; k = act + frz + extra
    return q*LIN + frz*KVP + ATT*q*k/2       # causal ~ half the pairs
def cost(stages, extra):                     # stages: list of (n_layers, active_visual, frozen_visual)
    return sum(n*layer(a, f, extra) for n, a, f in stages)
def kv(stages, extra):
    return sum(n*(a+f+extra) for n, a, f in stages)
print(f"active row/layer {LIN/1e6:.1f}M MACs, frozen row/layer {KVP/1e6:.2f}M (+attention) -> c_lin = {KVP/LIN:.4f}")
for name, K, txt in (("ScanQA 4.5%", 394, 30+27), ("ScanQA 9%", 787, 30+27), ("SQA3D 4%", 350, 47+27), ("SQA3D 8%", 700, 47+27)):
    M = round(28*K/22); cora = [(16, M, 0), (12, M//2, 0)]; C = cost(cora, txt)
    single = cost([(28, K, 0)], txt)
    out = [f"{name}: K={K} CORA-matched M={M} B={M//2} (FLOPs/single {C/single:.3f})"]
    for e, d, rho, b3 in ((8, 20, .25, 0), (8, 28, .25, 1), (8, 28, .5, 1), (4, 20, .25, 0), (16, 28, .5, 1)):
        lo, hi = 1, 9000
        while lo < hi:                       # largest W with cost <= CORA's
            W = (lo+hi+1)//2; R = round(rho*W)
            st = [(e, W, 0), (d-e, R, W-R), (28-d, R if b3 else 0, 0)]
            lo, hi = (W, hi) if cost(st, txt) <= C else (lo, W-1)
        W = lo; R = round(rho*W); st = [(e, W, 0), (d-e, R, W-R), (28-d, R if b3 else 0, 0)]
        out.append(f"   e={e:2d} d={d} R={rho:.2f}W after-d={'R' if b3 else '0'}: W={W:5d} ({100*W/8748:4.1f}%, {W/M:.2f}x CORA pool) R={R:4d}  KV {kv(st,txt)/kv(cora,txt):.2f}x CORA")
    print("\n".join(out))

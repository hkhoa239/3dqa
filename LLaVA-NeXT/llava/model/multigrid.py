"""
Question-guided multigrid prefill (user-approved in-LLM track; math: docs/multigrid_math.md).

Coarse grid: LLaVA-OneVision's own video pooling (get_2dPool, bilinear 27x27 -> 14x14) of each view's projected
tokens, so a coarse token is in the model's training distribution. Cells are stored in an anchor-slot layout (V, 729)
(the fine slot nearest each coarse sampling centre) so the report's selection code (Lab.space / diem_space / quantize)
runs on them unchanged. Every fine patch belongs to the coarse cell whose sampling centre is nearest on each axis.

At decoder layer ell (inside the answer's forward pass) the late token set is chosen among {coarse cells of the early
set} U {their valid fine members} by facility location on the clients = fine members with mass = relevance of their
cell (mean question attention at layer ell), in the joint space [3D point; layer-0 decoder feature]:
    G(S) = sum_i a_i max_{j in S} max(0, tau - ||z_i - z_j||^2),  tau = c x median_i ||z_i - z_parent(i)||^2.
A selected fine member enters at layer ell by prolongation (ToMe-style unmerge with residual):
    h_i = h_c + (e_i - e_c)      e: the layer-0 inputs (projected features), h_c: its cell's state at layer ell,
with its cell's RoPE position. Exact when the member equals its cell (e_i = e_c), and h_i = e_i at ell = 0.
"""
import torch

G, GC = 27, 14


def axis_map():
    centres = (torch.arange(GC, dtype=torch.float64) + 0.5) * (G / GC) - 0.5     # bilinear, align_corners=False
    anchor = centres.round().long().clamp(0, G - 1)
    assert anchor.unique().numel() == GC
    owner = (torch.arange(G, dtype=torch.float64)[:, None] - centres[None]).abs().argmin(1)
    return anchor, owner


def layout(device):
    anchor, owner = axis_map()
    a_slot = (anchor[:, None] * G + anchor[None, :]).reshape(-1).to(device)       # coarse cell -> anchor fine slot
    f_owner = (owner[:, None] * GC + owner[None, :]).reshape(-1).to(device)       # fine slot -> coarse cell
    return a_slot, f_owner


@torch.no_grad()
def coarse_scene(lab, sc, min_valid=0.5):
    """coarse cells of every view in the anchor-slot layout, for Lab.space / diem_space / quantize"""
    V, dev = sc["V"], sc["proj"].device
    a_slot, f_owner = layout(dev)
    NT = G * G
    pc = lab.model.get_2dPool(sc["proj"], 2)                     # (V, 196, D): OV's own video pooling
    pv = lab.model.get_2dPool(sc["vt"], 2)
    xyz, valid = sc["geo"][1]
    nmem = torch.bincount(f_owner, minlength=GC * GC).float()
    cnt = torch.zeros(V, GC * GC, device=dev).index_add_(1, f_owner, valid.float())
    s = torch.zeros(V, GC * GC, 3, device=dev).index_add_(1, f_owner, xyz.float() * valid[..., None].float())
    cxyz = s / cnt.clamp_min(1)[..., None]
    cvalid = cnt / nmem[None] >= min_valid
    proj_c = torch.zeros(V, NT, pc.shape[-1], device=dev, dtype=pc.dtype)
    proj_c[:, a_slot] = pc
    vt_c = torch.zeros(V, NT, pv.shape[-1], device=dev, dtype=pv.dtype)
    vt_c[:, a_slot] = pv
    xyz_c = torch.zeros(V, NT, 3, device=dev)
    xyz_c[:, a_slot] = cxyz
    valid_c = torch.zeros(V, NT, dtype=torch.bool, device=dev)
    valid_c[:, a_slot] = cvalid
    return dict(V=V, vt=vt_c, proj=proj_c, geo={1: (xyz_c, valid_c)}, spaces={}, pc=pc, cxyz=cxyz, cvalid=cvalid,
                a_slot=a_slot, f_owner=f_owner)


def coarse_blocks(lab, scc, cmask):
    """visual block of the selected coarse cells: per view, cells in raster order, then image_newline (OV layout).
    cmask (V, 196) bool. Returns (emb (nv, D), meta (nv, 2) long: (view, cell) or (view, -1) for the newline)"""
    out, meta = [], []
    nl = lab.newline[None].to(scc["pc"].dtype)
    for v in range(scc["V"]):
        idx = torch.where(cmask[v])[0]
        out += [scc["pc"][v, idx], nl]
        meta += [torch.stack([torch.full_like(idx, v), idx], 1),
                 torch.tensor([[v, -1]], device=idx.device, dtype=torch.long)]
    return torch.cat(out, 0), torch.cat(meta, 0)


def members(sc, scc, cells):
    """valid fine members of coarse cells; cells (m, 2) (view, cell). Returns (parent index into cells, view,
    fine slot) for every valid member, in cell order then raster order"""
    _, valid = sc["geo"][1]
    f_owner = scc["f_owner"]
    par, vv, ff = [], [], []
    by_cell = {}
    for f in range(G * G):
        by_cell.setdefault(int(f_owner[f]), []).append(f)
    for j in range(cells.shape[0]):
        v, c = int(cells[j, 0]), int(cells[j, 1])
        for f in by_cell[c]:
            if bool(valid[v, f]):
                par.append(j)
                vv.append(v)
                ff.append(f)
    dev = cells.device
    return (torch.tensor(par, device=dev, dtype=torch.long), torch.tensor(vv, device=dev, dtype=torch.long),
            torch.tensor(ff, device=dev, dtype=torch.long))

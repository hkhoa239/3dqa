"""
[HM3D] The rendered-episode layout through our own loader (run with .venv/bin/python). Loads a rendered episode with
Lab.load_scene (the code path of every accuracy run: resize-and-pad to 384, eval_scanqa.build_intrinsic, depth in mm,
OpenCV camera-to-world) and checks multi-view consistency on the 384 grid the selectors use: every depth pixel of view a
is back-projected with the loader's intrinsic and pose (model.compute_projection) and projected into view b; its depth
must match b's loaded depth. Negative control: the same with the poses left in habitat's OpenGL axes.
Also reports padding / valid-token counts.  usage: python scripts/hm3d_check_loader.py [episode_dir]
Default: consecutive views of a smooth-path episode (scripts/hm3d_make_traj_test.py); --all_pairs for every pair.
-> results/hm3d_loader_check.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EP = sys.argv[1] if len(sys.argv) > 1 else "data/openeqa/hm3d_test/001-test-apartment_1-path"
NEIGHBOURS = "--all_pairs" not in sys.argv      # default: consecutive views only (little occlusion on a smooth path)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0", "--dataset", "openeqa"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import emq_lab as L  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
ev = lab.ev
sc = lab.load_scene(EP)
cps = ev.list_first_n_frames(os.path.join(EP, "color"))
dps = ev.list_first_n_frames(os.path.join(EP, "depth"))
pps = ev.list_first_n_frames(os.path.join(EP, "pose"))
K = ev.build_intrinsic(EP, Image.open(cps[0]).size)
D = [ev.load_depth(p) for p in dps]
P = [ev.load_pose(p) for p in pps]
flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], device=K.device))


def consistency(poses):
    rels = []
    for i in range(len(D)):
        Xw = lab.model.compute_projection(K, D[i], poses[i]).reshape(-1, 3)[::7]
        ok = D[i].reshape(-1)[::7] > 0
        Xw = Xw[ok]
        for j in range(len(D)):
            if j == i or (NEIGHBOURS and abs(j - i) != 1):
                continue
            Ti = torch.linalg.inv(poses[j])
            Xc = Xw @ Ti[:3, :3].T + Ti[:3, 3]
            z = Xc[:, 2]
            f = z > 1e-3
            u = torch.round(K[0, 0] * Xc[f, 0] / z[f] + K[0, 2]).long()
            v = torch.round(K[1, 1] * Xc[f, 1] / z[f] + K[1, 2]).long()
            ins = (u >= 0) & (u < 384) & (v >= 0) & (v < 384)
            if ins.sum() < 200:
                continue
            zb = D[j][v[ins], u[ins]]
            zp = z[f][ins]
            m = zb > 0
            rels.append(((zp[m] - zb[m]).abs() / zb[m]))
    r = torch.cat(rels)
    return dict(pairs_with_overlap=len(rels), median_rel=float(r.median()), frac_lt_2pct=float((r < 0.02).float().mean()))


xyz, valid = sc["geo"][1]
res = dict(episode=EP, views=len(cps), frame_size=list(Image.open(cps[0]).size), intrinsic_384=K[:3, :3].tolist(),
           padding_tokens=int(sc["is_pad"].sum()), valid_tokens=int(valid.sum()), total_tokens=int(valid.numel()),
           loader=consistency(P), control_opengl_axes=consistency([p @ flip for p in P]))
json.dump(res, open("results/hm3d_loader_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))

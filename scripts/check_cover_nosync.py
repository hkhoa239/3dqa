"""
[EMQ] check that the sync-free CoVeR selector (emq_lab.fps_nosync, used with --cover_nosync) returns
exactly the released selector's tokens (llava_arch.voxel_fps_select). CoVeR's selection depends only on
the scene and the budget, so checking every scene at every budget covers every question.

  python scripts/check_cover_nosync.py --dataset sqa --budgets 787,1225,3499,4724

Needs depth, pose and intrinsic only; the language model is not loaded.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402  (sets cwd to the repo root)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from llava.model.llava_arch import LlavaMetaForCausalLM as M  # noqa: E402


class Geo:
    """The geometry and CoVeR methods of the model class, without the model."""
    compute_projection = M.compute_projection
    patch_word = M.patch_word
    patch_xyz = M.patch_xyz
    voxel_skeletons = staticmethod(M.voxel_skeletons)
    voxel_fps_select = M.voxel_fps_select


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sqa", choices=["scanqa", "sqa"])
    p.add_argument("--budgets", default="787,1225,3499,4724")
    a = p.parse_args()
    js, root = (("data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12") if a.dataset == "sqa"
                else ("data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12"))
    import eval_scanqa as ev
    ev.device = "cuda"
    geo = Geo()
    scenes = sorted({x["scene_id"] for x in json.load(open(js))})
    budgets = [int(x) for x in a.budgets.split(",")]
    same = total = 0
    for sid in scenes:
        d = os.path.join(root, sid)
        cps = ev.list_first_n_frames(os.path.join(d, "color"))
        depths = [ev.load_depth(f) for f in ev.list_first_n_frames(os.path.join(d, "depth"))]
        poses = [ev.load_pose(f) for f in ev.list_first_n_frames(os.path.join(d, "pose"))]
        intrinsic = ev.build_intrinsic(d, Image.open(cps[0]).size)
        allx = geo.patch_xyz(intrinsic, L.PATCH, depths, poses).to("cuda").reshape(-1, 3)
        ok = torch.isfinite(allx).all(-1) & (allx.abs().sum(-1) > 1e-6)
        vi = torch.where(ok)[0]
        for K in budgets:
            if vi.numel() <= K:
                s_rel = s_ns = vi
            else:
                s_rel = vi[geo.voxel_fps_select(allx[vi], K, voxel_ratio=0.4)]
                s_ns = vi[L.fps_nosync(geo, allx[vi], K, 0.4)]
            eq = torch.equal(torch.sort(s_rel).values, torch.sort(s_ns).values)
            same += int(eq)
            total += 1
            if not eq:
                print(f"DIFFERENT: {sid} K={K}", flush=True)
    print(f"{a.dataset}: identical selections in {same}/{total} (scene, budget) pairs over {len(scenes)} scenes")


if __name__ == "__main__":
    main()

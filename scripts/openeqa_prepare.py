"""
[EMQ] OpenEQA ScanNet episodes -> the 12 views used by the CoVeR / EMQ pipelines, without a full extraction.

Official route (CoVeR README): open-eqa's data/scannet/extract-frames.py exports frames 0..min(N,600)-1 of
each .sens (SensorData, frame_skip=1, num_frames=600), and scripts/image_sampling.py keeps
frames[round(i*(n-1)/12)], i = 0..11, of those n frames. This script reads only those 12 frames from the
.sens (same file layout as SensorData) and decodes them with the same calls: imageio JPEG -> PNG for color,
zlib -> uint16 -> 16-bit PNG via pypng for depth, poses and the depth intrinsic with "%f" rows. Output, in the
layout of data/scannetv2/ScanQA_uniform12 (so scripts/emq_lab.py reads it unchanged):

  data/openeqa/uniform12/<episode>/{color/<f>.png, depth/<f>.png, pose/<f>.txt, intrinsic_depth.txt}

  python scripts/openeqa_prepare.py            # every ScanNet episode whose .sens is on disk; resumable
"""
import argparse
import json
import os
import struct
import zlib

import imageio
import numpy as np
import png

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K_VIEWS, MAX_FRAMES = 12, 600


def save_mat(matrix, filename):          # SensorData.save_mat_to_file
    with open(filename, "w") as f:
        for line in matrix:
            np.savetxt(f, line[np.newaxis], fmt="%f")


def sample_indices(n, k=K_VIEWS):         # scripts/image_sampling.py: sample_images over frames 0..n-1
    return list(range(n)) if n <= k else [round(i * (n - 1) / k) for i in range(k)]


def read_selected(sens_path, max_frames=MAX_FRAMES):
    """Parse the .sens header and return (header, {frame_index: (pose, color_bytes, depth_bytes)}) for the
    sampled frames only; other frames are skipped with seek()."""
    with open(sens_path, "rb") as f:
        version = struct.unpack("I", f.read(4))[0]
        assert version == 4, version
        strlen = struct.unpack("Q", f.read(8))[0]
        f.read(strlen)
        mats = [np.asarray(struct.unpack("f" * 16, f.read(64)), dtype=np.float32).reshape(4, 4) for _ in range(4)]
        color_comp, depth_comp = struct.unpack("i", f.read(4))[0], struct.unpack("i", f.read(4))[0]
        assert color_comp == 2 and depth_comp == 1, (color_comp, depth_comp)  # jpeg, zlib_ushort
        cw, ch, dw, dh = (struct.unpack("I", f.read(4))[0] for _ in range(4))
        f.read(4)                                             # depth_shift
        num_frames = struct.unpack("Q", f.read(8))[0]
        sel = sample_indices(min(num_frames, max_frames))
        want, out = set(sel), {}
        for i in range(max(sel) + 1):
            pose = np.asarray(struct.unpack("f" * 16, f.read(64)), dtype=np.float32).reshape(4, 4)
            f.read(16)                                        # timestamps
            csz, dsz = struct.unpack("Q", f.read(8))[0], struct.unpack("Q", f.read(8))[0]
            if i in want:
                out[i] = (pose, f.read(csz), f.read(dsz))
            else:
                f.seek(csz + dsz, 1)
    header = dict(intrinsic_depth=mats[2], depth_w=dw, depth_h=dh, color_w=cw, color_h=ch, num_frames=num_frames)
    return header, sel, out


def write_episode(sens_path, out_dir):
    header, sel, frames = read_selected(sens_path)
    for sub in ("color", "depth", "pose"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for i in sel:
        pose, cbytes, dbytes = frames[i]
        imageio.imwrite(os.path.join(out_dir, "color", f"{i:06d}.png"), imageio.imread(cbytes))
        depth = np.frombuffer(zlib.decompress(dbytes), dtype=np.uint16).reshape(header["depth_h"], header["depth_w"])
        with open(os.path.join(out_dir, "depth", f"{i:06d}.png"), "wb") as fh:
            png.Writer(width=depth.shape[1], height=depth.shape[0], bitdepth=16, greyscale=True).write(
                fh, depth.reshape(-1, depth.shape[1]).tolist())
        save_mat(pose, os.path.join(out_dir, "pose", f"{i:06d}.txt"))
    save_mat(header["intrinsic_depth"], os.path.join(out_dir, "intrinsic_depth.txt"))
    with open(os.path.join(out_dir, ".done"), "w") as fh:
        json.dump(dict(frames=sel, num_frames=header["num_frames"], sens=sens_path), fh)
    return sel, header["num_frames"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=os.path.join(ROOT, "third_party/open-eqa/data/open-eqa-v0.json"))
    p.add_argument("--scannet_root", default=os.path.join(ROOT, "data/scannetv2"))
    p.add_argument("--out", default=os.path.join(ROOT, "data/openeqa/uniform12"))
    a = p.parse_args()
    episodes = sorted({x["episode_history"] for x in json.load(open(a.dataset)) if "scannet" in x["episode_history"]})
    done = waiting = 0
    for ep in episodes:
        name = ep.split("/")[-1]
        scene = name.split("-")[-1]
        out_dir = os.path.join(a.out, name)
        if os.path.exists(os.path.join(out_dir, ".done")):
            done += 1
            continue
        sens = next((s for s in (os.path.join(a.scannet_root, d, scene, scene + ".sens") for d in ("scans", "scans_test"))
                     if os.path.exists(s)), None)
        if sens is None:
            waiting += 1
            continue
        sel, n = write_episode(sens, out_dir)
        done += 1
        print(f"{name}: {n} frames in .sens, kept {sel}", flush=True)
    print(f"READY={done} WAITING={waiting} (of {len(episodes)} ScanNet episodes)", flush=True)


if __name__ == "__main__":
    main()

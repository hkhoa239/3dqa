import glob
import shutil
import os

ROOT = "scannetv2/frames_square"
OUT = "scannetv2/ScanQA_uniform12"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
txt_path = os.path.join(REPO, "files/unique_scene_ids_scanqa.txt")

scene_list = sorted([line.rstrip() for line in open(txt_path)])
k = 12

os.makedirs(OUT, exist_ok=True)

def sample_images(imgs, k):
    n = len(imgs)
    if n <= k:
        return imgs
    # follow SegPruner 12 views
    return [imgs[round(i*(n-1)/k)] for i in range(k)]

def process_openeqa(scene, scene_dir):
    imgs = sorted(
        glob.glob(os.path.join(scene_dir, "*-rgb.png")),
        key=lambda p: int(os.path.basename(p).split("-")[0])
    )

    if len(imgs) == 0:
        print(f"{scene} no rgb skip")
        return

    sel = sample_images(imgs, k)

    out_color = os.path.join(OUT, scene, "color")
    out_depth = os.path.join(OUT, scene, "depth")
    out_pose  = os.path.join(OUT, scene, "pose")

    os.makedirs(out_color, exist_ok=True)
    os.makedirs(out_depth, exist_ok=True)
    os.makedirs(out_pose, exist_ok=True)

    for src in sel:
        fname = os.path.basename(src)
        stem = fname.split("-")[0]

        shutil.copy2(src, os.path.join(out_color, fname))

        depth_src = os.path.join(scene_dir, f"{stem}-depth.png")
        if os.path.exists(depth_src):
            shutil.copy2(depth_src, os.path.join(out_depth, f"{stem}-depth.png"))

        pose_src = os.path.join(scene_dir, f"{stem}.txt")
        if os.path.exists(pose_src):
            shutil.copy2(pose_src, os.path.join(out_pose, f"{stem}.txt"))


def process_scanqa(scene, scene_dir):
    color_dir = os.path.join(scene_dir, "color")
    depth_dir = os.path.join(scene_dir, "depth")
    pose_dir  = os.path.join(scene_dir, "pose")
    
    imgs = sorted(
        glob.glob(os.path.join(color_dir, "*.jpg")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
    )

    if len(imgs) == 0:
        print(f"{scene} no color skip")
        return

    sel = sample_images(imgs, k)

    out_color = os.path.join(OUT, scene, "color")
    out_depth = os.path.join(OUT, scene, "depth")
    out_pose  = os.path.join(OUT, scene, "pose")

    os.makedirs(out_color, exist_ok=True)
    os.makedirs(out_depth, exist_ok=True)
    os.makedirs(out_pose, exist_ok=True)

    for src in sel:
        fname = os.path.basename(src)
        stem = os.path.splitext(fname)[0]

        shutil.copy2(src, os.path.join(out_color, fname))

        depth_src = os.path.join(depth_dir, stem + ".png")
        if os.path.exists(depth_src):
            shutil.copy2(depth_src, os.path.join(out_depth, stem + ".png"))

        pose_src = os.path.join(pose_dir, stem + ".txt")
        if os.path.exists(pose_src):
            shutil.copy2(pose_src, os.path.join(out_pose, stem + ".txt"))


def main():
    for scene in scene_list:
        full_path = os.path.join(ROOT, scene)   
        scene = os.path.basename(scene)  
        
        if os.path.exists(os.path.join(full_path, "color")):
            process_scanqa(scene, full_path)
        else:
            process_openeqa(scene, full_path)

if __name__ == "__main__":
    main()
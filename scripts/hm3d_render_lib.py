"""
[HM3D] Rendering helpers for the OpenEQA HM3D episodes (runs in .venv-habitat: habitat-sim 0.3.x, numpy 2).

Output layout = data/openeqa/uniform12/<episode>/ as written by scripts/openeqa_prepare.py for ScanNet, so
scripts/emq_lab.py (and CoVeR inside it) read HM3D episodes unchanged:
  color/<f>.png        8-bit RGB, W x H
  depth/<f>.png        16-bit, millimetres (0 = no depth), planar z-depth (verified: scripts/hm3d_check_conventions.py)
  pose/<f>.txt         4x4 camera-to-world, OpenCV camera axes (x right, y down, z forward), "%f" rows
  intrinsic_depth.txt  the pinhole intrinsic expressed for a 640-pixel-wide frame of the same aspect, because
                       eval_scanqa.build_intrinsic scales the stored intrinsic by (frame width / 640)

Camera model (habitat-sim pinhole, square pixels): fx = fy = (W / 2) / tan(hfov / 2), cx = W / 2, cy = H / 2.
Square 90-degree frames by default, the HM3D convention of CoVeR's released OpenEQA code (intrinsic 192 at 384).
Habitat's camera frame is OpenGL (x right, y up, looking along -z); T_cv = T_gl @ diag(1, -1, -1, 1).
"""
import math
import os

import numpy as np
from PIL import Image

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
import habitat_sim  # noqa: E402
import quaternion  # noqa: E402,F401  (numpy-quaternion, habitat's rotation type)

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def make_sim(scene, width=1080, height=1080, hfov=90.0, sensor_height=1.5, gpu=0):
    """Simulator with one agent carrying co-located rgb and depth cameras at `sensor_height` above the agent
    base, pitch 0 (as OpenEQA's hm3d/config.py)."""
    sc = habitat_sim.SimulatorConfiguration()
    sc.scene_id = str(scene)
    sc.gpu_device_id = gpu
    sc.enable_physics = False
    specs = []
    for uuid, st in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type = uuid, st
        s.resolution = [height, width]
        s.hfov = float(hfov)
        s.position = [0.0, float(sensor_height), 0.0]
        s.orientation = [0.0, 0.0, 0.0]
        specs.append(s)
    ac = habitat_sim.agent.AgentConfiguration()
    ac.sensor_specifications = specs
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ac]))
    sim.initialize_agent(0)
    return sim


def yaw_quat(yaw):
    """rotation about +y (habitat's up axis) by `yaw` radians"""
    return quaternion.from_rotation_vector(np.array([0.0, yaw, 0.0]))


def set_agent(sim, position, rotation):
    st = habitat_sim.AgentState()
    st.position = np.asarray(position, dtype=np.float32)
    st.rotation = rotation
    sim.get_agent(0).set_state(st)


def cam_to_world_gl(sim, uuid="rgb"):
    """4x4 camera-to-world of sensor `uuid` in habitat's (OpenGL) camera axes, from the public agent state"""
    ss = sim.get_agent(0).get_state().sensor_states[uuid]
    T = np.eye(4)
    T[:3, :3] = quaternion.as_rotation_matrix(ss.rotation)
    T[:3, 3] = np.asarray(ss.position, dtype=np.float64)
    return T


def cam_to_world_cv(sim, uuid="rgb"):
    return cam_to_world_gl(sim, uuid) @ GL_TO_CV


def render(sim):
    obs = sim.get_sensor_observations()
    return np.asarray(obs["rgb"])[..., :3].copy(), np.asarray(obs["depth"], dtype=np.float32).copy()


def intrinsic(width, height, hfov):
    f = (width / 2.0) / math.tan(math.radians(hfov) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def write_view(out_dir, name, rgb, depth, T_cv):
    for sub in ("color", "depth", "pose"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    Image.fromarray(rgb).save(os.path.join(out_dir, "color", f"{name}.png"))
    d_mm = np.round(np.nan_to_num(depth, nan=0.0, posinf=0.0) * 1000.0).clip(0, 65535).astype(np.uint16)
    Image.fromarray(d_mm).save(os.path.join(out_dir, "depth", f"{name}.png"))
    with open(os.path.join(out_dir, "pose", f"{name}.txt"), "w") as f:
        for row in T_cv:
            np.savetxt(f, row[None], fmt="%f")


def write_intrinsic(out_dir, width, height, hfov):
    """the intrinsic for a 640-wide frame of the same aspect (eval_scanqa.build_intrinsic multiplies by W/640)"""
    K = intrinsic(width, height, hfov) * (640.0 / width)
    K[2, 2] = 1.0
    K4 = np.eye(4)
    K4[:3, :3] = K
    with open(os.path.join(out_dir, "intrinsic_depth.txt"), "w") as f:
        for row in K4:
            np.savetxt(f, row[None], fmt="%f")

"""
[HM3D] A 12-view test episode along a smooth path (each view 0.3 m further along the navmesh and turned 15 degrees),
apartment_1, square 1080, hfov 90, in the layout of data/openeqa/uniform12; consecutive views overlap with little
occlusion, so the loader check can test consistency between neighbours. Run with .venv-habitat/bin/python.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import hm3d_render_lib as R  # noqa: E402

out = "data/openeqa/hm3d_test/001-test-apartment_1-path"
sim = R.make_sim("data/habitat_data/scene_datasets/habitat-test-scenes/apartment_1.glb", 1080, 1080, 90.0, 1.5)
pf = sim.pathfinder
rng = np.random.default_rng(3)
p = np.asarray(pf.get_random_navigable_point())
yaw = rng.uniform(0, 2 * math.pi)
for i in range(12):
    R.set_agent(sim, p, R.yaw_quat(yaw))
    rgb, D = R.render(sim)
    R.write_view(out, f"{i:06d}", rgb, D, R.cam_to_world_cv(sim))
    fwd = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])      # habitat: yaw about +y, camera looks along -z
    p = np.asarray(pf.try_step(p, p + 0.3 * fwd))
    yaw += math.radians(15)
R.write_intrinsic(out, 1080, 1080, 90.0)
sim.close()
print("wrote", out)

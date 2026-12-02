"""Check the common wrist convention v1 (docs/wrist_convention.md) in the simulator, through the code that
records datasets (lerobot_spool) and the code that turns a policy output into env actions (ee_action_decoder).

One hand per process (closing an Isaac env hangs on shared GPUs):

  for h in shadow allegro inspire leap sharpa wuji; do
    python scripts/env_tools/check_wrist_convention.py --hand $h --out wrist_$h.json --headless
  done
  python scripts/env_tools/check_wrist_convention.py --compare wrist_*.json     # no simulator

Per hand, in the real task environment:
  1. encode   random wrist joint values set in the simulator: the recorded wrist value (lerobot_spool, from the joint
              values) must equal the pose of the wrist frame W read from the simulated body (mm / deg).
  2. decode   random wrist values -> EEActionDecoder -> env action -> joint targets set in the simulator: W must be
              at the requested pose.
  3. common   a fixed list of wrist values (the same numbers for every hand) -> decoder -> simulator: world pose of
              W, fingertip direction and palm side, written to --out. --compare checks that all hands agree.
  4. drive    env.step with the decoded action of one wrist value: W after the drives settle vs the request.
"""

import argparse
import json
import sys

HANDS = ["shadow", "allegro", "inspire", "leap", "sharpa", "wuji"]
parser = argparse.ArgumentParser()
parser.add_argument("--hand", choices=HANDS)
parser.add_argument("--task", default="Dexverse-GraspKettle-v0")
parser.add_argument("--out")
parser.add_argument("--compare", nargs="+", help="per-hand --out files: check that the hands agree (no simulator)")
parser.add_argument("--steps", type=int, default=200, help="env steps for the drive check")

COMMON = [  # wrist values [x, y, z, rx, ry, rz] (m, rotation vector rad), relative to the home pose
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.05, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.05, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.05, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.3, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.3, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.3],
    [-0.2, 0.1, 0.15, 0.4, -0.3, 0.5],
]


def compare(files):
    import numpy as np
    from scipy.spatial.transform import Rotation

    reps = {}
    for f in files:
        reps.update(json.load(open(f)))
    hands = list(reps)
    ref = reps[hands[0]]
    print(f"{'hand':8s} {'encode mm/deg':>16s} {'decode mm/deg':>16s} {'drive mm/deg':>16s} {'tips vs W x':>11s} {'palm vs W z':>11s}"
          f" {'common: max diff vs ' + hands[0] + ' mm/deg':>34s}")
    worst = 0.0
    for h in hands:
        r = reps[h]
        dp = max(float(np.linalg.norm(np.array(a["pos"]) - np.array(b["pos"]))) for a, b in zip(r["common"], ref["common"])) * 1000
        dr = max(float(np.degrees((Rotation.from_quat(a["quat_xyzw"]).inv() * Rotation.from_quat(b["quat_xyzw"])).magnitude()))
                 for a, b in zip(r["common"], ref["common"]))
        worst = max(worst, dp, dr)
        print(f"{h:8s} {r['encode_mm']:8.4f}/{r['encode_deg']:6.4f} {r['decode_mm']:8.4f}/{r['decode_deg']:6.4f} "
              f"{r['drive_mm']:8.3f}/{r['drive_deg']:6.3f} {r['tips_vs_wx_deg']:10.2f} {r['palm_vs_wz_deg']:10.2f} {dp:22.4f}/{dr:.4f}")
    print("wrist value 0 -> W world pose:", {h: [round(x, 5) for x in reps[h]["common"][0]["pos"]] for h in hands})
    for k, name in enumerate(["0", "x+0.05", "y+0.05", "z+0.05", "rx 0.3", "ry 0.3", "rz 0.3", "mixed"]):
        p = np.array(ref["common"][k]["pos"]) - np.array(ref["common"][0]["pos"])
        print(f"  {name:7s} W moved (mm) {np.round(p * 1000, 3).tolist()}")
    print("ALL HANDS AGREE" if worst < 0.05 else f"HANDS DIFFER (max {worst:.4f})")


args, _ = parser.parse_known_args()
if args.compare:
    compare(args.compare)
    sys.exit(0)

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
args.enable_cameras = True   # the task scenes spawn cameras
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import gymnasium as gym  # noqa: E402

import dexverse.tasks  # noqa: E402, F401
from dexverse.data_collection import ee_action_decoder as D  # noqa: E402
from dexverse.data_collection import lerobot_spool as S  # noqa: E402
from dexverse.robot_agents import wrist_convention as WC  # noqa: E402
from dexverse.tasks.utils import parse_env_cfg  # noqa: E402

robot_type = f"floating_{args.hand}_right"
cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
cfg = type(cfg)(robot_type=robot_type)
cfg.sim.device = args.device
cfg.scene.num_envs = 1
cfg.seed = 0
cfg.recorders = {}
cfg.episode_length_s = 1.0e6
env = gym.make(args.task, cfg=cfg)
env.reset()
base = env.unwrapped
robot, sim = base.scene["robot"], base.sim
origin = base.scene.env_origins[0].detach().cpu().numpy().astype(np.float64)

# the recorder's own layout / measurement code, without opening a dataset
rec = object.__new__(S.LeRobotSpoolRecorder)
rec.env, rec.robot, rec.robot_type = base, robot, robot_type
rec.action_names = rec._action_names()
rec.action_joint_ids = [e[0] for e in rec._action_entries()]
rec.ee_hands = rec._ee_layout()
rec.palm_ids, rec.palm_names = rec._palm_bodies(cfg)
rec._measure_wrist_axes()
hand = rec.ee_hands[0]
assert S.has_wrist_v1(rec.ee_hands), "no wrist_v1 data for this hand"
n_action = base.action_manager.total_action_dim
entry = WC.HAND_WRISTS[robot_type]
lb = robot.body_names.index(entry.last_body)
lp, lq = WC.last_body_to_wrist(entry)
home_p, home_r = np.array(WC.WRIST_HOME_POS), Rotation.from_quat(S._xyzw(WC.WRIST_HOME_ROT))
wrist_ids = [j["joint_id"] for j in hand["trans"] + hand["rot"]]
q_reset = robot.data.joint_pos.clone()


def set_wrist(q6):
    q = q_reset.clone()
    for i, v in zip(wrist_ids, q6):
        q[0, i] = float(v)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    sim.forward()
    robot.update(0.0)


def w_sim():
    """wrist value of the simulated hand: W from the last_body pose"""
    tf = robot.root_physx_view.get_link_transforms()[0, lb].detach().cpu().numpy().astype(np.float64)
    r_lb = Rotation.from_quat(tf[3:7])
    p_w = tf[:3] - origin + r_lb.apply(lp)
    r_w = r_lb * Rotation.from_quat(S._xyzw(lq))
    return p_w - home_p, home_r.inv() * r_w, p_w, r_w


def joints_of_action(a):
    return [a[j["idx"]] * j["scale"] + j["offset"] for j in hand["trans"] + hand["rot"]]


rng = np.random.default_rng(0)
rep = {}
# 1. encode
e_mm = e_deg = 0.0
samples = []
for _ in range(25):
    q6 = np.concatenate([rng.uniform(-0.3, 0.3, 3), rng.uniform(-1.0, 1.0, 3)])
    set_wrist(q6)
    q_all = robot.data.joint_pos[0].detach().cpu().numpy()[None]
    p, rot = S.wrist_state_poses(q_all, hand)
    pos, rel = S.ee_to_wrist_v1(p, rot, hand)
    sp, sr, _, _ = w_sim()
    e_mm = max(e_mm, float(np.linalg.norm(pos[0] - sp)) * 1000)
    e_deg = max(e_deg, float(np.degrees((rel[0].inv() * sr).magnitude())))
    samples.append(np.concatenate([sp, S.rot6d(Rotation.from_quat(sr.as_quat()[None]))[0]]))
rep["encode_mm"], rep["encode_deg"] = e_mm, e_deg
print(f"[{args.hand}] encode: max error {e_mm:.5f} mm, {e_deg:.5f} deg", flush=True)


def decode_and_set(dec, value):
    """wrist value (6 or 9) -> env action -> joint targets -> simulator; returns the simulated wrist pose"""
    row = np.zeros(len(dec.items) + dec.width - 1)
    k = 0
    for kind, i in dec.items:
        if kind == "wrist":
            row[k:k + dec.width] = value
            k += dec.width
        else:
            row[k] = 0.0
            k += 1
    a = dec(row)[0]
    set_wrist(joints_of_action(a))
    return a, w_sim()


# 2. decode (6D rotation, as a policy would output)
dec = D.EEActionDecoder(rec.ee_hands, n_action, "action.wrist_v1_rot6d")
d_mm = d_deg = 0.0
for s in samples:
    dec.reset()
    _, (sp, sr, _, _) = decode_and_set(dec, s)
    want = D.rot6d_to_rotation(s[3:9])[0]
    d_mm = max(d_mm, float(np.linalg.norm(sp - s[:3])) * 1000)
    d_deg = max(d_deg, float(np.degrees((want.inv() * sr).magnitude())))
rep["decode_mm"], rep["decode_deg"] = d_mm, d_deg
print(f"[{args.hand}] decode: max error {d_mm:.5f} mm, {d_deg:.5f} deg", flush=True)

# 3. common wrist values: world pose of W + hand direction
tips = [i for i, n in enumerate(robot.body_names) if any(k in n.lower() for k in ("tip", "distal")) and "th" not in n.lower()[:8]]
dec6 = D.EEActionDecoder(rec.ee_hands, n_action, "action.wrist_v1")
rep["common"] = []
for v in COMMON:
    dec6.reset()
    _, (_, _, p_w, r_w) = decode_and_set(dec6, np.array(v))
    rep["common"].append({"value": v, "pos": p_w.tolist(), "quat_xyzw": r_w.as_quat().tolist()})
dec6.reset()
_, (_, _, p_w, r_w) = decode_and_set(dec6, np.zeros(6))
bp = robot.root_physx_view.get_link_transforms()[0].detach().cpu().numpy().astype(np.float64)[:, :3] - origin
tip_dir = bp[tips].mean(0) - p_w
rep["tips_vs_wx_deg"] = float(np.degrees(np.arccos(np.clip(tip_dir @ r_w.apply([1, 0, 0]) / np.linalg.norm(tip_dir), -1, 1))))
# palm side: where the non-thumb fingertips go when the finger joints move toward mid range
q = robot.data.joint_pos.clone()
lim = robot.data.soft_joint_pos_limits[0]
for i in range(robot.num_joints):
    if i not in wrist_ids:
        q[0, i] = lim[i, 0] + 0.6 * (lim[i, 1] - lim[i, 0])
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
sim.forward()
bp2 = robot.root_physx_view.get_link_transforms()[0].detach().cpu().numpy().astype(np.float64)[:, :3] - origin
move = (bp2[tips] - bp[tips]).mean(0)
xw = r_w.apply([1, 0, 0])
move = move - (move @ xw) * xw
rep["palm_vs_wz_deg"] = float(np.degrees(np.arccos(np.clip(move @ r_w.apply([0, 0, 1]) / np.linalg.norm(move), -1, 1))))
rep["tip_bodies"] = [robot.body_names[i] for i in tips]
print(f"[{args.hand}] W at wrist value 0: pos {np.round(p_w, 5).tolist()}, fingertips vs W x {rep['tips_vs_wx_deg']:.2f} deg, "
      f"palm side vs W z {rep['palm_vs_wz_deg']:.2f} deg ({len(tips)} tip bodies)", flush=True)

# 4. drive: the decoded action through env.step, away from the task objects
robot.write_joint_state_to_sim(q_reset, torch.zeros_like(q_reset))
sim.forward()
env.reset()
target = np.array([-0.3, 0.0, 0.25, 0.0, 0.0, 0.3])
dec6.reset()
row = np.zeros(len(dec6.items) + 5)
k = 0
fing = robot.data.joint_pos[0].detach().cpu().numpy()
for kind, i in dec6.items:
    if kind == "wrist":
        row[k:k + 6] = target
        k += 6
    else:
        row[k] = fing[rec.action_joint_ids[i]]   # hold the fingers at the reset pose
        k += 1
a = torch.as_tensor(dec6(row), device=base.device)
for _ in range(args.steps):
    env.step(a)
sp, sr, _, _ = w_sim()
rep["drive_mm"] = float(np.linalg.norm(sp - target[:3])) * 1000
rep["drive_deg"] = float(np.degrees((Rotation.from_rotvec(target[3:]).inv() * sr).magnitude()))
print(f"[{args.hand}] drive: after {args.steps} env steps W is {rep['drive_mm']:.3f} mm / {rep['drive_deg']:.3f} deg from the request", flush=True)
rep["wrist_v1"] = hand["wrist_v1"]
json.dump({args.hand: rep}, open(args.out, "w"), indent=1)
print("WROTE", args.out, flush=True)
import os  # noqa: E402

os._exit(0)

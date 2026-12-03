"""Check the common wrist convention v1 (docs/wrist_convention.md) in the simulator, through the code that
records datasets (lerobot_spool) and the code that turns a policy output into env actions (ee_action_decoder).

One robot per process (closing an Isaac env hangs on shared GPUs):

  for h in shadow allegro inspire leap sharpa wuji; do
    python scripts/env_tools/check_wrist_convention.py --hand $h --out wrist_$h.json --headless
    python scripts/env_tools/check_wrist_convention.py --robot_type floating_${h}_bimanual \
        --task Dexverse-BimanualLiftTray-v0 --out wrist_${h}_bimanual.json --headless
  done
  python scripts/env_tools/check_wrist_convention.py --compare wrist_*.json     # no simulator

Every hand of the robot is checked (a bimanual robot gives two report entries, ``<robot_type>:<side>``).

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
parser.add_argument("--hand", choices=HANDS, help="right single hand (short for --robot_type floating_<hand>_right)")
parser.add_argument("--robot_type", help="any robot type with a table entry (left single / bimanual)")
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
    hands = sorted(reps, key=lambda k: (":" in k or "left" in k, k))
    ref = reps[hands[0]]
    print(f"{'hand':34s} {'encode mm/deg':>16s} {'decode mm/deg':>16s} {'drive mm/deg':>16s} {'tips vs W x':>11s} {'palm vs W z':>11s} {'thumb y':>7s}"
          f" {'common: max diff vs ' + hands[0] + ' mm/deg':>34s}")
    worst = 0.0
    for h in hands:
        r = reps[h]
        dp = max(float(np.linalg.norm(np.array(a["pos"]) - np.array(b["pos"]))) for a, b in zip(r["common"], ref["common"])) * 1000
        dr = max(float(np.degrees((Rotation.from_quat(a["quat_xyzw"]).inv() * Rotation.from_quat(b["quat_xyzw"])).magnitude()))
                 for a, b in zip(r["common"], ref["common"]))
        worst = max(worst, dp, dr)
        print(f"{h:34s} {r['encode_mm']:8.4f}/{r['encode_deg']:6.4f} {r['decode_mm']:8.4f}/{r['decode_deg']:6.4f} "
              f"{r['drive_mm']:8.3f}/{r['drive_deg']:6.3f} {r['tips_vs_wx_deg']:10.2f} {r['palm_vs_wz_deg']:10.2f} {r.get('thumb_side_y', 0):+7.0f} {dp:22.4f}/{dr:.4f}")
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

robot_type = args.robot_type or f"floating_{args.hand}_right"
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
hands = rec.ee_hands
nh = len(hands)
assert S.has_wrist_v1(hands), "no wrist_v1 data for this robot"
n_action = base.action_manager.total_action_dim
entries = [WC.hand_wrist(robot_type, h["side"], nh) for h in hands]
labels = [robot_type if nh == 1 else f"{robot_type}:{h['side']}" for h in hands]
if args.hand and not args.robot_type:
    labels = [args.hand]
lbs = [robot.body_names.index(e.last_body) for e in entries]
lws = [WC.last_body_to_wrist(e) for e in entries]
home_p, home_r = np.array(WC.WRIST_HOME_POS), Rotation.from_quat(S._xyzw(WC.WRIST_HOME_ROT))
wrist_ids = [[j["joint_id"] for j in h["trans"] + h["rot"]] for h in hands]
all_wrist_ids = {i for ids in wrist_ids for i in ids}
q_reset = robot.data.joint_pos.clone()


def set_wrists(q6s):
    """q6s: six wrist joint values per hand"""
    q = q_reset.clone()
    for ids, q6 in zip(wrist_ids, q6s):
        for i, v in zip(ids, q6):
            q[0, i] = float(v)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    sim.forward()
    robot.update(0.0)


def w_sim(k):
    """wrist value of simulated hand k: W from its last_body pose"""
    tf = robot.root_physx_view.get_link_transforms()[0, lbs[k]].detach().cpu().numpy().astype(np.float64)
    r_lb = Rotation.from_quat(tf[3:7])
    p_w = tf[:3] - origin + r_lb.apply(lws[k][0])
    r_w = r_lb * Rotation.from_quat(S._xyzw(lws[k][1]))
    return p_w - home_p, home_r.inv() * r_w, p_w, r_w


def joints_of_action(a, hand):
    return [a[j["idx"]] * j["scale"] + j["offset"] for j in hand["trans"] + hand["rot"]]


def row_of(dec, values, finger=lambda c: 0.0):
    """EE-layout row with wrist block values[k] for hand k"""
    row = np.zeros(len(dec.items) + (dec.width - 1) * nh)
    k = 0
    for kind, i in dec.items:
        if kind == "wrist":
            row[k:k + dec.width] = values[i]
            k += dec.width
        else:
            row[k] = finger(i)
            k += 1
    return row


def decode_and_set(dec, values):
    """wrist values (6 or 9) per hand -> env action -> joint targets -> simulator"""
    a = dec(row_of(dec, values))[0]
    set_wrists([joints_of_action(a, h) for h in hands])
    return a


rng = np.random.default_rng(0)
reps = [{} for _ in hands]
# 1. encode
samples = []
enc = np.zeros((nh, 2))
for _ in range(25):
    set_wrists([np.concatenate([rng.uniform(-0.3, 0.3, 3), rng.uniform(-1.0, 1.0, 3)]) for _ in hands])
    q_all = robot.data.joint_pos[0].detach().cpu().numpy()[None]
    smp = []
    for k, h in enumerate(hands):
        p, rot = S.wrist_state_poses(q_all, h)
        pos, rel = S.ee_to_wrist_v1(p, rot, h)
        sp, sr, _, _ = w_sim(k)
        enc[k] = np.maximum(enc[k], [float(np.linalg.norm(pos[0] - sp)) * 1000, float(np.degrees((rel[0].inv() * sr).magnitude()))])
        smp.append(np.concatenate([sp, S.rot6d(Rotation.from_quat(sr.as_quat()[None]))[0]]))
    samples.append(smp)
for k in range(nh):
    reps[k]["encode_mm"], reps[k]["encode_deg"] = float(enc[k, 0]), float(enc[k, 1])
    print(f"[{labels[k]}] encode: max error {enc[k, 0]:.5f} mm, {enc[k, 1]:.5f} deg", flush=True)

# 2. decode (6D rotation, as a policy would output)
dec = D.EEActionDecoder(hands, n_action, "action.wrist_v1_rot6d")
de = np.zeros((nh, 2))
for smp in samples:
    dec.reset()
    decode_and_set(dec, smp)
    for k in range(nh):
        sp, sr, _, _ = w_sim(k)
        want = D.rot6d_to_rotation(smp[k][3:9])[0]
        de[k] = np.maximum(de[k], [float(np.linalg.norm(sp - smp[k][:3])) * 1000, float(np.degrees((want.inv() * sr).magnitude()))])
for k in range(nh):
    reps[k]["decode_mm"], reps[k]["decode_deg"] = float(de[k, 0]), float(de[k, 1])
    print(f"[{labels[k]}] decode: max error {de[k, 0]:.5f} mm, {de[k, 1]:.5f} deg", flush=True)

# 3. common wrist values: world pose of W + hand direction (kinematic: both hands of a bimanual robot get the
#    same value, so they overlap; no physics step is taken)
dec6 = D.EEActionDecoder(hands, n_action, "action.wrist_v1")
for r in reps:
    r["common"] = []
for v in COMMON:
    dec6.reset()
    decode_and_set(dec6, [np.array(v)] * nh)
    for k in range(nh):
        _, _, p_w, r_w = w_sim(k)
        reps[k]["common"].append({"value": v, "pos": p_w.tolist(), "quat_xyzw": r_w.as_quat().tolist()})
dec6.reset()
decode_and_set(dec6, [np.zeros(6)] * nh)
q_now = robot.data.joint_pos.clone()
W0 = [w_sim(k)[2:] for k in range(nh)]
bp = robot.root_physx_view.get_link_transforms()[0].detach().cpu().numpy().astype(np.float64)[:, :3] - origin
# palm side: where the non-thumb fingertips go when the finger joints move toward mid range
lim = robot.data.soft_joint_pos_limits[0]
for i in range(robot.num_joints):
    if i not in all_wrist_ids:
        q_now[0, i] = lim[i, 0] + 0.6 * (lim[i, 1] - lim[i, 0])
robot.write_joint_state_to_sim(q_now, torch.zeros_like(q_now))
sim.forward()
bp2 = robot.root_physx_view.get_link_transforms()[0].detach().cpu().numpy().astype(np.float64)[:, :3] - origin
view = robot.root_physx_view
for k, h in enumerate(hands):
    # bodies of this hand = bodies below its last_body: those that move with its last rotation joint
    q1 = q_reset.clone()
    robot.write_joint_state_to_sim(q1, torch.zeros_like(q1)); sim.forward()
    a0 = view.get_link_transforms()[0].detach().cpu().numpy().copy()
    q1[0, h["rot"][-1]["joint_id"]] += 0.3
    robot.write_joint_state_to_sim(q1, torch.zeros_like(q1)); sim.forward()
    a1 = view.get_link_transforms()[0].detach().cpu().numpy()
    mine = {i for i in range(len(a0)) if np.abs(a1[i] - a0[i]).max() > 1e-6}
    tips = [i for i, n in enumerate(robot.body_names) if i in mine and any(t in n.lower() for t in ("tip", "distal"))
            and not any(t in n.lower() for t in ("thumb", "thtip", "thdistal", "finger1_", "link_15_"))]
    p_w, r_w = W0[k]
    tip_dir = bp[tips].mean(0) - p_w
    reps[k]["tips_vs_wx_deg"] = float(np.degrees(np.arccos(np.clip(tip_dir @ r_w.apply([1, 0, 0]) / np.linalg.norm(tip_dir), -1, 1))))
    move = (bp2[tips] - bp[tips]).mean(0)
    xw = r_w.apply([1, 0, 0])
    move = move - (move @ xw) * xw
    reps[k]["palm_vs_wz_deg"] = float(np.degrees(np.arccos(np.clip(move @ r_w.apply([0, 0, 1]) / np.linalg.norm(move), -1, 1))))
    # thumb side: +1 when the thumb is on W's +y side (differs between a right and a left hand; W is not mirrored)
    th = [i for i, n in enumerate(robot.body_names) if i in mine and any(t in n.lower() for t in ("thumb", "thtip", "thdistal", "finger1_tip", "link_15_0_tip"))]
    reps[k]["thumb_side_y"] = float(np.sign((bp[th].mean(0) - bp[tips].mean(0)) @ r_w.apply([0, 1, 0]))) if th else 0.0
    reps[k]["tip_bodies"] = [robot.body_names[i] for i in tips]
    print(f"[{labels[k]}] W at wrist value 0: pos {np.round(p_w, 5).tolist()}, fingertips vs W x {reps[k]['tips_vs_wx_deg']:.2f} deg, "
          f"palm side vs W z {reps[k]['palm_vs_wz_deg']:.2f} deg ({len(tips)} tip bodies), thumb on W y {reps[k]['thumb_side_y']:+.0f}", flush=True)

# 4. drive: the decoded action through env.step, away from the task objects (hands 0.4 m apart on a bimanual robot)
robot.write_joint_state_to_sim(q_reset, torch.zeros_like(q_reset))
sim.forward()
env.reset()
targets = []
for h in hands:
    y = 0.0 if nh == 1 else (-0.2 if h["side"] == "right" else 0.2)
    targets.append(np.array([-0.3, y, 0.25, 0.0, 0.0, 0.3]))
dec6.reset()
fing = robot.data.joint_pos[0].detach().cpu().numpy()
row = row_of(dec6, targets, finger=lambda c: fing[rec.action_joint_ids[c]])   # hold the fingers at the reset pose
a = torch.as_tensor(dec6(row), device=base.device)
for _ in range(args.steps):
    env.step(a)
for k in range(nh):
    sp, sr, _, _ = w_sim(k)
    reps[k]["drive_mm"] = float(np.linalg.norm(sp - targets[k][:3])) * 1000
    reps[k]["drive_deg"] = float(np.degrees((Rotation.from_rotvec(targets[k][3:]).inv() * sr).magnitude()))
    print(f"[{labels[k]}] drive: after {args.steps} env steps W is {reps[k]['drive_mm']:.3f} mm / {reps[k]['drive_deg']:.3f} deg from the request", flush=True)
    reps[k]["wrist_v1"] = hands[k]["wrist_v1"]
json.dump(dict(zip(labels, reps)), open(args.out, "w"), indent=1)
print("WROTE", args.out, flush=True)
import os  # noqa: E402

os._exit(0)

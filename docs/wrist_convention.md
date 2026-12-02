# Floating-hand wrist convention (v1, 2026-12)

**Status:** this convention is fixed. Every dataset recorded from DexVerse and every policy trained on one uses it for the wrist. The simulator itself is not changed.

## Why

The six virtual wrist joints of the floating hands mean different things for each hand:

- The root-link axes differ. Shadow and LEAP have the fingertips along +x; Allegro, Inspire, Sharpa and Wuji have them along +z.
- Sharpa and Wuji have their base rotated by +90° about Y, so their first "translation" action moves the hand along world −z.
- The home pose and the action offsets differ per hand and per task.
- The rotation orders differ: [z, y, x], [x, y, z] or [yaw, pitch, roll].
- The rotations turn about each hand's root-link origin instead of the arm mounting face. For Shadow that point is 247 mm from the mount.

As a result, the same physical wrist pose gives different numbers for different hands, so the raw wrist joint values cannot be shared across hands. The convention below makes the recorded wrist values behave as if every hand were mounted on the same robot arm, as in DexJoCo-X, where all seven hands hang off one arm attachment site.

## What changes and what does not

| part | changed? |
|---|---|
| simulator: hand USDs, virtual wrist joints, drives, env action space, teleoperation, retargeting | **no** |
| recorded demonstrations (teleop pickles) | **no**: they replay exactly as before |
| LeRobot datasets written from a replay | **yes**: new `wrist_v1` columns |
| policy input / output | **yes**: a policy reads and predicts `wrist_v1` |
| evaluation | **yes**: the policy's `wrist_v1` output is converted to the hand's joint targets before `env.step` |

An earlier attempt changed the wrist joints in the simulator itself (branch tag `wrist-unify-actuation-attempt`). It was dropped: old demonstrations would have needed conversion, and the changed joints altered the physics. LEAP drifted 7 mm while holding still.

## Wrist frame W

| item | definition (same for the left and right hand; not mirrored) |
|---|---|
| origin | the hand's arm mounting face: a fixed point of the hand root link, from the manufacturer's mounting interface (`robot_agents/wrist_convention.py`) |
| x | fingertip direction of the open hand |
| z | palm-facing direction |
| y | z × x (right-handed) |

This matches the DexJoCo-X arm attachment site, where the fingertips point along +x and the palm faces +z.

## Wrist value

The wrist value is the pose of W in the world (environment) frame, relative to one home pose that is the same for every hand and task:

| item | definition |
|---|---|
| position | `p_W − home_pos`, in metres along world x, y, z; `home_pos = (−0.25, 0, 0.8)` |
| rotation | `home_rot⁻¹ · R_W`; `home_rot` = fingertips along world +x, palm facing world −z (palm down) |
| value 0 | W at the home pose |

The value has no hand-specific part. The joint order, the axes, the base pose and the distance from the old pivot to the mounting face stay inside the conversion.

## Dataset columns

`data_collection/lerobot_spool.py` writes these next to the unchanged `action` / `observation.state`. Each has the layout of `action`, with the six wrist columns replaced by the wrist block; the finger columns are unchanged.

| column | wrist block |
|---|---|
| `action.wrist_v1` | `[x, y, z, rx, ry, rz]`: commanded pose, rotation as a rotation vector (rad) |
| `action.wrist_v1_rot6d` | `[x, y, z, r6d_0..5]`: same pose, rotation as the first two columns of the matrix |
| `observation.state.wrist_v1` | measured pose, rotation vector |
| `observation.state.wrist_v1_rot6d` | measured pose, 6D rotation |

`meta/isaac_tasks.json` carries `wrist_convention: "v1"` and, per hand, the data the conversion needs (`ee_hands[*].wrist_v1`). A dataset without that tag has no `wrist_v1` columns; its raw wrist columns must not be mixed across hands.

## Evaluation

`data_collection/ee_action_decoder.EEActionDecoder(hands, n_action, "action.wrist_v1_rot6d")` turns policy output rows into env actions for the hand being evaluated. `hands` is `ee_hands` from the dataset meta of that hand.

## Coverage

Single right hands: Shadow, Allegro, Inspire, LEAP, Sharpa, Wuji. Left and bimanual hands have no table entry yet and get no `wrist_v1` columns.

## Verification

`scripts/env_tools/check_wrist_convention.py` checks every hand in the real task environment (GraspKettle). It uses the recorder's own measurement code and the evaluation decoder.

1. **Encode:** for random wrist joint values, the recorded wrist value equals the pose of W read from the simulated hand.
2. **Decode:** for random wrist values, the decoded env action puts W at the requested pose.
3. **Common:** the same wrist values give the same world pose of W for every hand.
4. **Drive:** through `env.step`, the hand reaches the requested wrist value.

Results (2026-12-02, six right hands, 25 random poses each):

| hand | encode error | decode error | same value, difference between hands | drive error after 200 steps |
|---|---|---|---|---|
| shadow | 0.0002 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.171 mm, 0.053° |
| allegro | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | reference | 0.021 mm, 0.028° |
| inspire | 0.0001 mm, 0.0002° | 0.0001 mm, 0.0002° | 0.0000 mm, 0.0001° | 0.022 mm, 0.036° |
| leap | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0000 mm, 0.0000° | 0.023 mm, 0.013° |
| sharpa | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0002 mm, 0.0000° | 0.023 mm, 0.003° |
| wuji | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0000° | 0.034 mm, 0.214° |

- Wrist value 0 puts W at world (−0.25, 0, 0.8) for all six hands.
- Adding 0.05 to x, y or z moves W by exactly 50.0 mm along that world axis.
- A rotation of 0.3 rad about x, y or z leaves the W origin in place (0.0 mm).

W's axes are the hand root frame's axes nearest to the open hand's fingertip and palm directions. The open-hand fingertip direction is within 0° to 5.7° of W's x axis (largest for Wuji, whose open fingers lean about 5° off its palm link).

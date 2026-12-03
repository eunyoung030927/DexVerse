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

| robots | hands |
|---|---|
| right single hands (`floating_<hand>_right`) | Shadow, Allegro, Inspire, LEAP, Sharpa, Wuji |
| left single hands (`floating_<hand>_left`) | Shadow, Allegro, Inspire, Sharpa, Wuji (there is no left single LEAP) |
| bimanual robots (`floating_<hand>_bimanual`), both hands | Shadow, Allegro, Inspire, LEAP, Sharpa, Wuji |

A robot without a table entry gets no `wrist_v1` columns.

### Left hands and bimanual robots

- Both hands use the same definition of W: x = fingertips, z = palm side, y = z × x. W is not mirrored. As a result the thumb is on W's −y side on a right hand and on its +y side on a left hand.
- Both hands of a bimanual robot use the same home pose as a single hand. The wrist value 0 puts either hand's W at world (−0.25, 0, 0.8), so the two hands differ only by their wrist values (in a demonstration, mostly in y).
- In a bimanual dataset each `wrist_v1` column holds two wrist blocks, named `right_wrist_*` and `left_wrist_*`, at the positions of that hand's six wrist action columns.
- The right hand of a bimanual robot has the same links as the single right hand (body origins match to 0.000 mm), so it has the same W.
- A left hand's mounting point is the mirror image of the right hand's. The mirror was found by matching the body origins of the two hands in the simulator: Shadow 0.000 mm, Sharpa 0.001 mm, Wuji 0.3 mm, Inspire 2.7 mm.
- Allegro: the left hand keeps the right hand's finger numbering on the same side, so its links do not match by name. Its mounting point lies on the mirror plane and is the same point of the palm link.
- LEAP: the left palm part has its own frame, and the left virtual wrist chain is not at the mirrored place. The mirror was fitted on the palm attachment points (thumb base and the three finger bases, 0.4 mm).

## Verification

`scripts/env_tools/check_wrist_convention.py` checks every hand of a robot in a real task environment (GraspKettle for single hands, BimanualLiftTray for bimanual robots). It uses the recorder's own measurement code and the evaluation decoder.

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

Results for the left single hands (GraspKettle) and the bimanual robots (BimanualLiftTray), 2026-12-03, same checks. "Same value" is the difference from the right single Allegro hand. In the drive check the two hands of a bimanual robot are sent 0.4 m apart.

| robot, hand | encode error | decode error | same value, difference | drive error after 200 steps | fingertips vs W x | palm side vs W z | thumb on W |
|---|---|---|---|---|---|---|---|
| shadow left | 0.0002 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.180 mm, 0.050° | 1.35° | 5.89° | +y |
| allegro left | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.0000 mm, 0.0000° | 0.009 mm, 0.004° | 0.00° | 5.37° | +y |
| inspire left | 0.0001 mm, 0.0002° | 0.0001 mm, 0.0002° | 0.0000 mm, 0.0000° | 0.022 mm, 0.031° | 1.32° | 1.69° | +y |
| sharpa left | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.023 mm, 0.003° | 0.35° | 0.68° | +y |
| wuji left | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0000° | 0.034 mm, 0.310° | 5.41° | 0.81° | +y |
| shadow bimanual, right | 0.0002 mm, 0.0000° | 0.0003 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.172 mm, 0.053° | 1.35° | 5.89° | −y |
| shadow bimanual, left | 0.0002 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.171 mm, 0.048° | 1.35° | 5.89° | +y |
| allegro bimanual, right | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.013 mm, 0.028° | 0.00° | 5.37° | −y |
| allegro bimanual, left | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.013 mm, 0.026° | 0.00° | 5.37° | +y |
| inspire bimanual, right | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.014 mm, 0.026° | 1.32° | 1.69° | −y |
| inspire bimanual, left | 0.0001 mm, 0.0002° | 0.0001 mm, 0.0002° | 0.0001 mm, 0.0000° | 0.014 mm, 0.023° | 1.32° | 1.69° | +y |
| leap bimanual, right | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.014 mm, 0.017° | 5.86° | 4.12° | −y |
| leap bimanual, left | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.0001 mm, 0.0000° | 0.017 mm, 0.026° | 5.66° | 4.12° | +y |
| sharpa bimanual, right | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0002 mm, 0.0000° | 0.024 mm, 0.003° | 0.35° | 0.68° | −y |
| sharpa bimanual, left | 0.0001 mm, 0.0001° | 0.0002 mm, 0.0000° | 0.0002 mm, 0.0000° | 0.025 mm, 0.003° | 0.35° | 0.68° | +y |
| wuji bimanual, right | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0001° | 0.0001 mm, 0.0000° | 0.038 mm, 0.232° | 5.41° | 5.36° | −y |
| wuji bimanual, left | 0.0002 mm, 0.0001° | 0.0002 mm, 0.0001° | 0.0003 mm, 0.0000° | 0.033 mm, 0.307° | 5.41° | 0.81° | +y |

All six right single hands have the thumb on W's −y side.

### Recorded datasets

Real teleoperation pickles were replayed into LeRobot datasets with the `wrist_v1` columns, and the columns were recomputed independently from the raw wrist joints (cross_dex `dexverse_xlvla.check_wrist_v1` / `check_wrist_v1_bimanual`):

| dataset | episodes reproduced | columns vs independent computation |
|---|---|---|
| GraspKettle, Sharpa right | 50/50 | 0.001 mm |
| GraspKettle, Shadow right | 50/50 | 0.001 mm |
| BimanualLiftTray, Sharpa bimanual | 50/50 | 0.0009 mm, both hands |
| BimanualLiftTray, Wuji bimanual | 50/50 | 0.0010 mm, both hands |
| BimanualLiftTray, Shadow bimanual | 49/50 | 0.0016 mm, both hands |

W's world position differs between hands at the start of a task, because each task places the hands by their released wrist joints and the mounting face sits at a different distance from that pivot (BimanualLiftTray start x: Shadow −0.247, Sharpa −0.029, Wuji −0.009).

# G1 SONIC apple-to-plate on two tables: datasets, policies and simulation results

December 2026. Simulation only: the results here come from simulation. Policy A has since been tried on the real robot; those tries aren't part of this report.

## Summary

- Two new datasets: 3,104 episodes on both tables, plus 696 far-apple episodes.
- Ten GR00T N1.7 policies: eight new fine-tunes and two earlier checkpoints for reference. Each was scored on the same 300 episodes in MuJoCo and in Isaac Sim.
- Policy A is the best. It placed the apple in 69% of episodes in MuJoCo and 64% in Isaac Sim.
  - On the photo-1 layout of the rectangular desk it placed 94% in both simulators.
  - With the apple farther away (photo 2) it placed 46–74%, and at random held-out positions 50–64%.
- None of these changes improved on A: more visual and height variation at the same data size, about six times more data, longer training, or extra far-apple data.
- Among the top three (A, E30, MF30), A leads on the photo layouts, most clearly with the far apple in MuJoCo (60% against 43% and 37%). At held-out random layouts E30 and MF30 place 3–9 points more than A, which is not significant.
- Most failures happen before the grasp. 76% of A's failures in MuJoCo and 83% in Isaac Sim are an apple knocked away or not gripped.
- Once the apple is placed, it ends a median 4.3 cm from the plate centre. Only 22% of episodes end within 3.27 cm of the centre (the strict rule).
- Running A with inference timing close to the robot's (170 ms latency, a request every 7 steps) did not change the results.

## Downloads

Datasets, LeRobot v2.1 with GR00T `UNITREE_G1_SONIC` labels:

| Dataset | Episodes | Content |
|---|---|---|
| [kiteml/g1-sonic-tables-apple](https://huggingface.co/datasets/kiteml/g1-sonic-tables-apple) | 3,104 | both tables, the full ranges (this report) |
| [kiteml/g1-sonic-tables-apple-far](https://huggingface.co/datasets/kiteml/g1-sonic-tables-apple-far) | 696 | apple farther away, around the photo-2 layout (this report) |
| Eight earlier office-desk datasets | 160–165 each | one variation each, described in [kite-ml/g1-sonic-desk-datasets](https://github.com/kite-ml/g1-sonic-desk-datasets) |

The eight desk datasets: [baseline](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-baseline), [evening](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-evening), [fluorescent](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-fluorescent), [window](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-window), [positions](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-positions), [rearranged](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-rearranged), [tools](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-tools), [types](https://huggingface.co/datasets/kiteml/g1-sonic-desk-apple-types).

Checkpoints, GR00T N1.7:

| Policy | Checkpoint | Placed, MuJoCo / Isaac Sim |
|---|---|---|
| A | [kiteml/g1-sonic-tables-policy-a](https://huggingface.co/kiteml/g1-sonic-tables-policy-a) | 69% / 64% |
| E30 | [kiteml/g1-sonic-tables-policy-e30](https://huggingface.co/kiteml/g1-sonic-tables-policy-e30) | 64% / 59% |
| Start-20k | [kiteml/gr00t-n1.7-g1-sonic-desk-apple](https://huggingface.co/kiteml/gr00t-n1.7-g1-sonic-desk-apple) | 1% / 1% (trained on the earlier desk) |

Load a checkpoint with [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) at commit `7b304f9`:

```python
from huggingface_hub import snapshot_download
from gr00t.policy.gr00t_policy import Gr00tPolicy

path = snapshot_download("kiteml/g1-sonic-tables-policy-a")
policy = Gr00tPolicy(embodiment_tag="UNITREE_G1_SONIC", model_path=path, device="cuda")
```

The other policies' checkpoints are not published.

## Setup

| | |
|---|---|
| Robot | Unitree G1 with Dex3 hands |
| Controller | NVIDIA SONIC v1.1 whole-body controller, driven by motion tokens |
| Policy | GR00T N1.7, embodiment `UNITREE_G1_SONIC` (Isaac-GR00T 7b304f9) |
| Camera | head camera (`ego_view`), 640x480, about 47.6 deg pitch down |
| Task | "Pick up the apple from the table and place it onto the plate next to it." |
| Tables | rectangular desk 1.525 x 0.760 m, top 0.720 m; round table 0.914 m across, top 0.734 m |
| Plate | 27.94 cm diameter, taupe |
| Simulators | MuJoCo and Isaac Sim 6.2. Neither is always exact from run to run; see Limitations |
| Coordinates | metres in the robot's start pelvis frame: x ahead, y left. After SONIC's start settle, the pelvis is about 2 cm farther back. |

The two table scenes in different lighting, clutter, apples and random layouts:

![Scenes](docs/scenes.gif)

The lab's head-camera photo next to the scene rendered with the same layout:

![Photo vs twin](docs/photo_vs_twin.jpg)

## Datasets

| Dataset | Episodes | Frames | Content |
|---|---|---|---|
| [kiteml/g1-sonic-tables-apple](https://huggingface.co/datasets/kiteml/g1-sonic-tables-apple) | 3,104 (rect 1,572, round 1,532) | 891,164 | both tables, the full ranges below |
| [kiteml/g1-sonic-tables-apple-far](https://huggingface.co/datasets/kiteml/g1-sonic-tables-apple-far) | 696 (rect 362, round 334) | 201,103 | apple farther away (x 0.37–0.50 m), around the photo-2 layout, measured table height ±1.5 cm |

Format and quality:

- Format: LeRobot v2.1 at 50 rows per second, with GR00T `UNITREE_G1_SONIC` modality and statistics.
- Images: rendered from the head camera. Each video has 30 unique images per second and one auto-exposure per episode.
- Labels: SONIC motion tokens (`action.motion_token`), hand joints, robot state and gravity, plus apple and plate poses.
- Every episode is a success under the strict rule: the apple rests within 3.27 cm of the plate centre, set down (not dropped) and without sliding.
- `meta/episode_params.jsonl` lists each episode's table, height, positions, camera, light, clutter and apple.
- Episodes last 4.0–8.4 s (median 5.7 s).

Training ranges in `g1-sonic-tables-apple`:

| Parameter | Range |
|---|---|
| Table top height | 0.700–0.820 m; about half within 1.5 cm of the measured height |
| Table near edge, ahead of the pelvis | 0.095–0.275 m |
| Table heading | ±10 deg |
| Rectangular desk lateral shift | ±0.25 m |
| Apple position x / y | 0.26–0.50 m / −0.06–0.30 m |
| Plate position x / y | 0.34–0.53 m / −0.26–0.14 m |
| Apple | 6–9 cm diameter, 90–250 g, aspect 1.0–1.25; red 70%, green 15%, yellow 15% |
| Plate rim | 1.5–2.5 cm |
| Camera | pitch 47.6 ± 4 deg; position ±1 / ±2 / ±1 cm (x / y / z); roll and yaw ±1.5 deg; focal length 615 px ±2% |
| Start pose | SONIC stand pose; pelvis height −2.0 to +1.2 cm, torso pitch ±3 deg, arm joints ±0.06 rad |
| Light | baseline, dim, evening, fluorescent, window; level 0.7–1.3 |
| Clutter | none, rearranged, tools |

Twenty-four episodes from `g1-sonic-tables-apple`. Each label gives table, height, light, clutter and apple:

![Dataset](docs/dataset_tables.gif)

Six episodes from `g1-sonic-tables-apple-far`:

![Far dataset](docs/dataset_far.gif)

## Policies

All new policies start from Start-20k and use batch 16 and one shared normalization file.

| Policy | Training data | Episodes | Steps |
|---|---|---|---|
| Start-20k | earlier office-desk datasets (desk top 0.80 m); also tried on the real robot | – | 20,000 |
| Robust-10k | earlier office-desk robustness fine-tune | – | 10,000 |
| A | measured table height ±1.5 cm; baseline and fluorescent light | 546 | 10,000 |
| B | measured height; all five lights | 546 | 10,000 |
| C | all heights; baseline and fluorescent light | 546 | 10,000 |
| D | all heights; all lights | 546 | 10,000 |
| E | all of `g1-sonic-tables-apple` | 3,104 | 10,000 |
| E30 | all of `g1-sonic-tables-apple` | 3,104 | 30,000 |
| M30 | as E30, with 60% of each batch from measured-height episodes | 3,104 | 30,000 |
| MF30 | as M30, with the far-apple set inside the 60% share | 3,104 + 693 | 30,000 |

A–D use the same number of episodes, half per table, so they differ only in variation. MF30 leaves out 3 far-apple episodes whose motion tokens fall one quantization step outside the shared statistics. Checkpoints for A, E30 and Start-20k are linked under Downloads.

## Evaluation

Conditions, 50 episodes each, 300 per policy per simulator:

| Condition | Layout |
|---|---|
| P1 | lab photo 1: apple (0.349, 0.101), plate (0.444, −0.112); apple and plate each jittered ±1.5 cm; measured table height |
| P2 | lab photo 2, far apple: apple (0.453, 0.038), plate (0.470, −0.189); same jitter and height |
| H | 50 held-out random layouts per table, drawn like the training data and never used in training, spread over the table heights |

Near edge in P1 and P2: desk 0.154 m, round table 0.245 m.

Metrics:

- Placed: at the end of the 12 s episode the apple rests on the plate, out of the hand, with its centre within 9.77 cm of the plate's centre. The plate's radius is 14 cm, so an apple can rest on the plate and not count. Judged from the end distance, that is 1–7% of each policy's episodes. Counting them would not change which policy places most.
- Strict: placed within 3.27 cm of the plate centre.
- Also counted: lifted, knocked away (pushed 5 cm or more without being lifted, or off the table), and re-touch (the hand touches the apple again after placing).
- In the failure tables, "dropped in transit" means let go more than 10 cm from the plate's centre. Some of those apples still rest on the plate. "Success" means within the 9.77 cm limit for 0.5 s at any time, so it can differ slightly from placed.

Runtime: a chunk is requested every 0.3 s (15 steps), with A100-measured latency of about 205 ms.

Statistics:

- 95% Wilson intervals.
- Exact McNemar tests on paired episodes: the same world and seed for both policies.
- With 50 episodes, a condition's 95% interval is about ±14 points.

## Results

### All policies

Placed and strict, % of 300 episodes, with 95% CI:

| Policy | Placed, MuJoCo | Placed, Isaac Sim | Strict, MuJoCo | Strict, Isaac Sim |
|---|---|---|---|---|
| A | 69 [64–74] | 64 [58–69] | 22 | 22 |
| E30 | 64 [58–69] | 59 [53–64] | 21 | 18 |
| MF30 | 63 [57–68] | 60 [54–65] | 20 | 21 |
| E | 61 [55–66] | 46 [40–52] | 15 | 13 |
| M30 | 59 [54–65] | 52 [46–57] | 19 | 19 |
| A ¹ | 64 [59–70] | 63 [57–68] | 23 | 18 |
| B ¹ | 51 [46–57] | 58 [53–64] | 14 | 19 |
| C ¹ | 53 [47–58] | 44 [38–50] | 16 | 15 |
| D ¹ | 58 [53–64] | 44 [38–49] | 18 | 13 |
| E ¹ | 61 [55–66] | 44 [38–49] | 16 | 15 |
| Start-20k ² | 1 [0–3] | 1 [1–3] | 0 | 0 |
| Robust-10k ² | 0 [0–2] | 1 [1–3] | 0 | 0 |

¹ Scored before the plate colour was corrected. Compare B–D with A in the same version (row A ¹).<br>
² Scored in the first scene version (grey round table, earlier plate colour). They were trained on a different desk and fail in both versions.

Paired tests on placed (exact McNemar p, MuJoCo / Isaac Sim):

| Comparison | Question | p | Result |
|---|---|---|---|
| A vs B ¹ | more lights | 7.8e-5 / 0.18 | A better in MuJoCo |
| A vs C ¹ | more heights | 5.6e-4 / 4.6e-9 | A better |
| A vs D ¹ | both | 0.092 / 6.4e-9 | A better in Isaac Sim |
| D vs E ¹ | 546 → 3,104 episodes | 0.53 / 1.0 | no difference |
| A vs E | focused 546 vs all 3,104 | 0.0067 / 8.5e-8 | A better |
| E vs E30 | 10k → 30k steps | 0.30 / 1.8e-4 | longer is better in Isaac Sim |
| A vs E30 | | 0.12 / 0.17 | no significant difference |
| A vs M30 | | 0.0023 / 4.1e-4 | A better |
| M30 vs MF30 | add far-apple data | 0.29 / 0.005 | MF30 better in Isaac Sim |

The two simulators agree well on which policies and conditions do better. Across the 72 policy-by-condition cells, placed rates correlate at r = 0.92 and differ by 9 points on average, MuJoCo usually higher. Paired episodes agree 75% of the time (kappa 0.50).

### Top three policies: A, E30 and MF30

These are the three best policies on the final scenes.

Placed, % of 100 episodes per condition (both tables), with 95% CI:

| Condition | A, MuJoCo | E30, MuJoCo | MF30, MuJoCo | A, Isaac Sim | E30, Isaac Sim | MF30, Isaac Sim |
|---|---|---|---|---|---|---|
| P1 | 86 [78–91] | 78 [69–85] | 85 [77–91] | 90 [83–94] | 78 [69–85] | 87 [79–92] |
| P2 (far apple) | 60 [50–69] | 43 [34–53] | 37 [28–47] | 50 [40–60] | 44 [35–54] | 38 [29–48] |
| H (held-out) | 62 [52–71] | 71 [61–79] | 66 [56–75] | 51 [41–61] | 54 [44–63] | 55 [45–64] |
| All 300 | 69 [64–74] | 64 [58–69] | 63 [57–68] | 64 [58–69] | 59 [53–64] | 60 [54–65] |

By table, placed % of 50, MuJoCo (Isaac Sim):

| | A | E30 | MF30 |
|---|---|---|---|
| Rectangular desk, P1 | 94 (94) | 86 (86) | 90 (86) |
| Rectangular desk, P2 | 74 (46) | 44 (46) | 42 (36) |
| Rectangular desk, H | 64 (50) | 72 (46) | 68 (54) |
| Round table, P1 | 78 (86) | 70 (70) | 80 (88) |
| Round table, P2 | 46 (54) | 42 (42) | 32 (40) |
| Round table, H | 60 (52) | 70 (62) | 64 (56) |

Paired tests on placed (exact McNemar p). In brackets: episodes placed only by the first policy / only by the second.

| Comparison | Simulator | All 300 | P1 | P2 | H |
|---|---|---|---|---|---|
| A vs E30 | MuJoCo | 0.12 (55 / 39) | 0.096 | 0.0095 | 0.19 |
| A vs E30 | Isaac Sim | 0.17 (60 / 45) | 0.017 | 0.45 | 0.75 |
| A vs MF30 | MuJoCo | 0.047 (56 / 36) | 1.0 | 0.0003 | 0.62 |
| A vs MF30 | Isaac Sim | 0.29 (51 / 40) | 0.63 | 0.073 | 0.62 |
| E30 vs MF30 | MuJoCo | 0.72 (37 / 33) | 0.17 | 0.33 | 0.42 |
| E30 vs MF30 | Isaac Sim | 0.74 (40 / 44) | 0.049 | 0.38 | 1.0 |

On strict, no pair differs (p ≥ 0.12).

Other metrics, MuJoCo (Isaac Sim):

| | A | E30 | MF30 |
|---|---|---|---|
| Strict, % of 300 | 22 (22) | 21 (18) | 20 (21) |
| Strict, % of placed | 31 (35) | 33 (31) | 31 (36) |
| End distance when placed, median | 4.3 (4.4) cm | 4.3 (4.9) cm | 4.2 (4.0) cm |
| Lifted, % | 76 (68) | 71 (64) | 68 (65) |
| Knocked away, % | 18 (20) | 14 (17) | 19 (18) |

Few apples leave the table: 9 of the 318 counted as knocked away for these three policies.

Failures, episodes of 300, MuJoCo (Isaac Sim):

| Outcome | A | E30 | MF30 |
|---|---|---|---|
| Knocked away before the grasp | 47 (55) | 42 (46) | 57 (52) |
| No grip | 21 (36) | 45 (59) | 40 (50) |
| Dropped in transit | 13 (7) | 16 (8) | 7 (8) |
| Other | 9 (12) | 3 (5) | 7 (5) |

The three policies often fail on different episodes:

- Pairs agree on 69–77% of episodes in MuJoCo (kappa 0.30–0.50) and 65–72% in Isaac Sim (kappa 0.27–0.42).
- In MuJoCo, at least one of the three placed 260 of 300 episodes and all three placed 132. None of them placed 40: 24 at P2, 12 at H and 4 at P1.
- In Isaac Sim the counts are 254 and 114. None of them placed 46: 24 at P2, 19 at H and 3 at P1.

Findings:

- A's lead comes from the photo layouts. In MuJoCo it places 60% at P2 against 43% for E30 and 37% for MF30. Most of that gap is on the rectangular desk (74% against 44% and 42%). In Isaac Sim the gap is smaller: A places 50% at P2 against 44% and 38%, and 90% at P1 against 78% and 87%.
- At held-out random layouts, E30 and MF30 place 3–9 points more than A in both simulators, which is not significant. This is the only condition where the policies trained on the full ranges lead. H spans all table heights, while A was trained near the measured height only.
- Once they place the apple, the three are equally precise. The median end distance is 4.0–4.9 cm, and about a third of placements are strict.
- E30 and MF30 lose more episodes to no grip: 40–45 against A's 21 in MuJoCo, and 50–59 against A's 36 in Isaac Sim.
- MF30 places the least of the three on the far-apple layout in both simulators (37% in MuJoCo, 38% in Isaac Sim). Compared with M30, which has the same recipe without the far-apple set, it places the same at P2 in MuJoCo (37% and 37%) and more in Isaac Sim (38% against 26%, p 0.05).
- The table above has 24 tests. After a Bonferroni correction (p < 0.002), only A vs MF30 at P2 in MuJoCo holds. The other p values below 0.05 are weak evidence on their own.

Policies A, E30 and MF30 on the far-apple layout, the same three episodes per table. MuJoCo:

![Top three, MuJoCo](docs/eval_top3_p2_mujoco.gif)

Isaac Sim:

![Top three, Isaac Sim](docs/eval_top3_p2_isaac.gif)

### Policy A by condition

Placed, MuJoCo / Isaac Sim, % of 50:

| | P1 | P2 (far apple) | H (held-out) |
|---|---|---|---|
| Rectangular desk | 94 / 94 | 74 / 46 | 64 / 50 |
| Round table | 78 / 86 | 46 / 54 | 60 / 52 |

| Metric, MuJoCo / Isaac Sim | % of 300 |
|---|---|
| Placed | 69 / 64 |
| Strict (≤ 3.27 cm) | 22 / 22 |
| Lifted | 76 / 68 |
| Knocked away | 18 / 20 |
| Re-touch after placing | 3 / 1 |

Outcomes, episodes of 300:

| Outcome | MuJoCo | Isaac Sim |
|---|---|---|
| Success | 210 | 190 |
| Knocked away before the grasp | 47 | 55 |
| No grip | 21 | 36 |
| Dropped in transit | 13 | 7 |
| Missed the plate | 5 | 3 |
| Placed, then moved | 3 | 4 |
| Still held at the end | 1 | 5 |

Where the apple ends in placed episodes, as distance from the plate centre:

- MuJoCo: median 4.3 cm (quartiles 2.8–6.3).
- Isaac Sim: median 4.4 cm (2.3–6.3).
- The plate radius is 14 cm.

Policy A on the far-apple layout. Top row MuJoCo, bottom row Isaac Sim:

![Eval overview](docs/eval_overview.gif)

The same episodes from the head camera, which is the policy's input:

![Eval head camera](docs/eval_head_camera.gif)

Policies side by side on the far-apple layout, head camera. In the Start-20k row the round table is grey because it ran in the first scene version.

![Policies, MuJoCo](docs/eval_policies_p2_mujoco.gif)

![Policies, Isaac Sim](docs/eval_policies_p2_isaac.gif)

### Policy A with timing close to the robot

Two timing settings were compared on 150 paired episodes per simulator (25 per condition):

- Default: a request every 15 steps, about 205 ms latency.
- Lab-like: 170 ms latency and a request every 7 steps. The harness has one inference slot, so this runs as a request every 9 steps (5.6 Hz), with the first row applied at step 9.

| | Default | Lab-like | p |
|---|---|---|---|
| Placed, MuJoCo | 69% | 65% | 0.39 |
| Placed, Isaac Sim | 62% | 60% | 0.77 |
| Strict, MuJoCo | 27% | 24% | 0.67 |
| Strict, Isaac Sim | 21% | 23% | 0.76 |
| Time to place, median | 4.6 / 4.8 s | 4.5 / 4.8 s | |

## Conclusions

1. Policy A, checkpoint 10,000, is the one to use. It places the most on the photo layouts in both simulators. If real layouts vary as widely as the held-out ones, E30 and MF30 are the alternatives to test, since these results do not separate them from A there.
2. Success depends most on where the objects are. A places 78–94% on the photo-1 layouts, 46–74% with the far apple and 50–64% at random held-out positions. P2 sits near the edge of SONIC's reach.
3. Most failures happen at the approach and grasp. Placing is reliable once the apple is grasped, but strict centring (≤ 3.27 cm) is about 22%, which reflects SONIC's 3–4 cm wrist error.
4. At 546 episodes, wider variation did not help on these tests. About six times more data (D vs E) made no difference. Far-apple data (M30 vs MF30) raised placed from 52% to 60% in Isaac Sim (p 0.005) but made no difference in MuJoCo (59% and 63%, p 0.29). Longer training helped E in Isaac Sim. None of these beat A.
5. Timing close to the robot's does not change the result in simulation.

## Limitations

- Simulation only. Policy A has since been tried on the real robot, but those tries aren't part of this report. The earlier real test (Start-20k, 0 of 2) agrees with that checkpoint's 0–2% here.
- Each simulator uses a single light, so the benefit of light variation is not measured.
- Part of any difference can be run-to-run noise. Isaac Sim is not exact from run to run. We also repeated three photo-2 episodes per table in MuJoCo for A, E, E30, M30 and MF30. The round-table repeats matched to 0.1 mm. The rectangular ones didn't, and 1 of those 15 episodes, placed in the published run, was a miss in the repeat.
- The lab-like timing runs at 5.6 Hz, not the robot's pipelined loop of about 7.5 Hz.
- B–D and the earlier checkpoints were scored in earlier scene versions; see the footnotes.
- Known differences between the scenes and the lab:
  - The real apple is larger and pear-shaped. Training and the H condition cover 6–9 cm and aspect up to 1.25; P1 and P2 use the nominal apple.
  - Real camera intrinsics are not confirmed.

## Files

- `results/episodes.jsonl`: every evaluated episode, one row each (7,500 rows), with policy, scene version, timing, simulator, condition, world, seed, outcome and end distance.
- `results/summary.csv`: rates per policy, simulator and condition.
- `docs/`: the images above.

## Credits

The datasets are derived from [nvidia/Arena-G1-Static-PickNPlace-Task](https://huggingface.co/datasets/nvidia/Arena-G1-Static-PickNPlace-Task) (CC-BY-4.0). Motion tokens come from NVIDIA's [SONIC v1.1](https://huggingface.co/nvidia/GEAR-SONIC) (NVIDIA Open Model License). The policy is [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T). Made by [Kite](https://kiteml.com).

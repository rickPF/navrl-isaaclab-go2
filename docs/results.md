# Results

All numbers come from this port on an RTX 4090. The data behind them are in `results/`; the commands are at the [end of this page](#how-to-reproduce).

## How success is measured

An episode is a success if the drone is within 0.5 m of its goal when the episode ends. Reaching the goal does not end an episode. It ends with a collision, when the drone leaves the height range of 0.2 to 4 m, or after 2200 steps (35.2 s).

Two kinds of success rate appear on this page, and they cannot be compared with each other:

- **Success as in training.** Start and goal are on randomly chosen sides of the map, actions are sampled, and a drone starts again when its episode ends. The training log contains this number, and the paper reports it. Unless stated otherwise, "success" means this one. It is measured over 8,800 steps with 1024 drones (4,100 to 5,600 episodes) for each policy, map and number of obstacles. Eighteen conditions were measured twice; the two results differ by less than 1 point on average and by 2.2 points at most.
- **Evaluation.** Every drone crosses the whole map (48 m) with the policy's mean actions. This is harder: the policies trained here reach about 70% as in training and about 50% in the evaluation.

The difference comes from the distance. Short flights almost always succeed (80 dynamic obstacles, mean of the three policies trained with 80):

| Distance from start to goal | Share of the episodes | Success |
|---|---|---|
| below 24 m | 28% | 99% |
| 24 to 48 m | 36% | 76% |
| 48 to 60 m | 33% | 39% |
| above 60 m | 3% | 18% |

## Success by number of dynamic obstacles

![Success by number of dynamic obstacles](figures/success_by_obstacles.png)

The shaded ranges go from the lowest to the highest of three values: three maps for the released policy, three training runs for this port. The two policies trained with boxes on the ground are single runs.

| Success [%], mean (lowest to highest) | 60 | 80 | 100 | 120 |
|---|---|---|---|---|
| **Measured with floating boxes** (NavRL's public code) | | | | |
| NavRL's released policy | 67 (65 to 69) | 63 (62 to 64) | 59 (58 to 59) | 55 (55 to 56) |
| Trained here with 80, floating boxes | 73 (67 to 78) | 69 (64 to 72) | 65 (61 to 68) | 61 (58 to 64) |
| Trained here with 60, floating boxes | 72 (71 to 75) | 66 (65 to 67) | 61 (61 to 63) | 58 (56 to 58) |
| Trained here with 60, boxes on the ground | 63 | 56 | 53 | 52 |
| Trained here with the curriculum, boxes on the ground | 65 | 57 | 55 | 52 |
| **Measured with boxes on the ground** ([explained below](#what-navrls-released-policy-was-trained-on)) | | | | |
| NavRL's released policy | 83 (82 to 85) | 78 (77 to 79) | 75 (74 to 76) | 70 (69 to 72) |
| Trained here with 80, floating boxes | 76 (68 to 80) | 70 (66 to 74) | 68 (62 to 72) | 63 (59 to 66) |
| Trained here with 60, floating boxes | 73 (70 to 75) | 67 (65 to 70) | 64 (61 to 67) | 60 (58 to 62) |
| Trained here with 60, boxes on the ground | 76 | 68 | 64 | 59 |
| Trained here with the curriculum, boxes on the ground | 79 | 73 | 70 | 67 |

The released policy was measured on the maps of seeds 0, 1 and 2, and each policy trained here on the map it was trained on. The paper's values are not comparable with these: they are the [highest values during the training](#comparison-with-the-paper).

- With floating boxes, the policies trained with them are better than the released policy. With boxes on the ground, the released policy is the best. It was probably [trained about twice as long](#what-navrls-released-policy-was-trained-on) as the policies trained here.
- Policies trained with boxes on the ground lose 7 to 16 points when the boxes float. Policies trained with floating boxes do about equally well under both conditions.
- Most failures are caused by the dynamic obstacles. Without them, the released policy succeeds in 93% of the flights and the policies trained here in 80 to 94%.
- The released policy rarely ends a flight away from the goal without a collision (at most 1.4%). Some of the policies trained here do so more often (`seed0_dyn60` 3 to 5%, `seed1_dyn80` 4 to 8%, the two trained with boxes on the ground 4 to 5% when the boxes float).

## What NavRL's released policy was trained on

In NavRL's public code, half of the dynamic obstacles are 1 m high boxes that float at different heights and move up and down. **The released policy was very probably trained with these boxes on the ground.** There are four signs of this. For comparison, two policies were trained here with boxes on the ground.

1. **Input weights.** The weights of an input grow during training if the input varies. In the released policy, the weights of the obstacles' vertical velocity have hardly grown, while those of all other obstacle inputs are 7 to 20 times as large as before the training. The policies trained here show the same pattern with boxes on the ground, and not with floating boxes (figure below).
2. **Success rate.** The released policy loses 14 to 16 points when the boxes float instead of standing on the ground. The two policies trained here with boxes on the ground lose 7 to 16 points, those trained with floating boxes 1 to 3 points.
3. **Spread of the returns.** A checkpoint stores the standard deviation of the returns at the end of its training. When the released policy flies here, its returns have this standard deviation with boxes on the ground, and a much larger one with floating boxes (table below).
4. **Value network.** It was trained to predict the returns. In the released policy it predicts them well with boxes on the ground, and much worse with floating boxes (table below).

![Size of the input weights](figures/input_weights.png)

| | Standard deviation of the returns, stored in the checkpoint | the same, measured here | Variance of the returns explained by the value network |
|---|---|---|---|
| Released policy, boxes on the ground, 60 to 120 obstacles | 70 | 70 to 73 | 76 to 81% |
| Released policy, floating boxes, 60 to 120 obstacles | 70 | 87 to 103 | 36 to 56% |
| For comparison, measured as they were trained: | | | |
| Trained here, boxes on the ground (60 / curriculum), 60 to 80 obstacles | 80 / 80 | 77 to 80 / 77 to 79 | 78 to 81% / 77 to 82% |
| Trained here with 80, floating boxes (seeds 0 / 1 / 2) | 77 / 78 / 79 | 76 / 79 / 78 | 77 / 79 / 80% |

A single number in NavRL's configuration makes the difference. With `env_dyn.local_range: [5.0, 5.0, 0.0]` instead of `[5.0, 5.0, 4.5]`, NavRL's code lets all boxes sink to the ground in the first seconds and keeps them there (`--vertical_range 0` in this port). The released weights show a trace of this: the weights of the vertical velocity grew a little, as they do here while the boxes sink, and then stopped. Whether the authors used this setting or an older version of the code is not known.

Other settings were varied one at a time, with 80 obstacles and the boxes on the ground. A maximum speed of 2 m/s fits the released policy better than 1.5 or 2.5 m/s (the question of [NavRL issue 166](https://github.com/Zhefan-Xu/NavRL/issues/166)). Obstacles twice as fast as in the public code fit worse. The width and the range of motion of the obstacles change the fit too little to tell.

The released policy was also trained longer than the default of 36,621 iterations. The weights of a network keep growing slowly during training. Extrapolating this growth gives about 75,000 iterations, both from the runs with floating boxes and from those with boxes on the ground. This is a rough estimate.

## Comparison with the paper

Table I of the paper gives the "highest navigation success rates during training": for policies trained with a fixed number of dynamic obstacles, and for a curriculum that adds 20 obstacles whenever the success rate exceeds 80%. Read in the same way, as the highest single row of the training log, the runs of this port give:

![Highest success rate in the training log](figures/paper_comparison.png)

| Highest success rate in the training log [%] | 60 | 80 | 100 | 120 |
|---|---|---|---|---|
| Paper, curriculum | 94 | 83 | 81 | 69 |
| This port, curriculum, boxes on the ground (one run) | 81 | 81 | 84 | 74 |
| Paper, fixed number | 94 | 75 | 62 | 55 |
| This port, fixed number, floating boxes (three runs each) | 84 / 83 / 85 | 83 / 79 / 83 | | |
| This port, fixed number, boxes on the ground (one run) | 82 | | | |

**With 80 or more obstacles, this port reaches the paper's values.** For the curriculum with 80 and 100 this says little: a stage ends with the first row above 80%, so its highest row is just above 80% by construction. The numbers with 120 obstacles and with a fixed number of 80 are not affected by this. With 60 obstacles, the paper's 94% is 9 points above the best run here. In the paper, the success rate falls by 20 points between 60 and 80 obstacles; here, the runs with 60 and with 80 differ by 2 to 4 points on average.

### What the highest row means

The highest row is well above the success rate that a policy typically has. The training log gets a row as soon as 1024 episodes have finished. After every evaluation, NavRL restarts all drones at the same moment. The drones that collide do so in the following 70 iterations. The others reach the time limit together, most of them at their goal. If a row happens to begin shortly before this moment, it contains few collisions, and the success rate jumps up. In the six runs with floating boxes, such a row is typically 8 points and at most 16 points above the median of its run.

![Single log rows after a restart](figures/log_row_spikes.png)

All three steps of the curriculum were triggered by such a row, 89 to 95 iterations after a restart. The success rate at that time was typically 66 to 71%, not 80%:

| Step of the curriculum | Row before | Row that triggered the step | Median of the 25 rows before |
|---|---|---|---|
| 60 to 80 obstacles, iteration 8,589 | 51% | 81% | 66% |
| 80 to 100 obstacles, iteration 21,595 | 49% | 81% | 69% |
| 100 to 120 obstacles, iteration 27,595 | 50% | 84% | 71% |

With 60 obstacles, this explains most of the gap to the paper. NavRL's released policy succeeds in 83% of the flights with boxes on the ground. The log of a training with 36 evaluations, as in NavRL's default training, would show a highest row of about 90% (87 to 92%) for it. This was computed from the episodes that end after a restart (`navrl_lab.tools.log_rows`). As a check, the same calculation was done for three policies trained here:

| Policy | Success rate | Highest row, computed | Highest row in its training log |
|---|---|---|---|
| NavRL's released policy, 60 obstacles, boxes on the ground | 83% | 90% (87 to 92) | not available (paper: 94%) |
| `seed0_dyn60_ground` | 76% | 86% (83 to 87) | 82% |
| `seed2_dyn60` | 72% | 83% (80 to 85) | 85% |
| `seed0_dyn80` | 72% | 84% (81 to 86) | 83% |

The comparison is limited in other ways, too. The paper does not give the speed, size and motion of its obstacles, the length of the training, or how the highest value was read. Its policy also received one distance per obstacle, while the public code and the released policy use two (horizontal and vertical).

## Training runs

Eight runs with NavRL's default length of 36,621 iterations. The seed also determines the map.

![Training curves](figures/training_curves.png)

The dotted lines show where the curriculum added obstacles.

| Run | Highest success in training: median of 25 log rows | single log row | Last checkpoint, measured with 60 | with 80 | Evaluation, mean of the last 10 |
|---|---|---|---|---|---|
| 60 obstacles, floating boxes (seeds 0 / 1 / 2) | 75.2 / 74.1 / 77.9 | 83.5 / 82.6 / 85.4 | 71.2 / 74.5 / 71.0 | 65.4 / 67.1 / 65.5 | 57.2 / 51.2 / 64.2 |
| 80 obstacles, floating boxes (seeds 0 / 1 / 2) | 72.8 / 68.7 / 70.0 | 83.4 / 78.8 / 82.6 | 77.6 / 67.2 / 75.3 | 72.4 / 63.8 / 69.6 | 52.5 / 40.8 / 47.6 |
| 60 obstacles, boxes on the ground (seed 0) | 79.7 | 82.2 | 75.7 | 68.3 | 64.3 |
| Curriculum, boxes on the ground (seed 0) | 71.5 | 83.8 | 79.4 | 72.8 | 38.4 |

The last checkpoints were measured with the boxes as in the training of the run. The evaluations use the run's own number of obstacles (120 at the end of the curriculum), so they cannot be compared between the rows.

- Training with 60 instead of 80 obstacles does not give a better policy.
- Runs that differ only in the seed differ by up to 10 points. A single run is not enough to compare two settings. Most of this difference comes from the training and not from the map: the released policy differs by at most 4 points between the same three maps.
- The curriculum gave a better policy than 60 obstacles throughout (79% against 76% with 60 obstacles, 67% against 59% with 120), but these are single runs, and the differences are not larger than those between two seeds.
- One run takes 3.4 to 4 hours on an RTX 4090 and 1.3 GB of GPU memory. Two runs at the same time take about 7 hours.

`seed0_dyn80_navrl_eval` is an earlier run with NavRL's own evaluation. Its evaluation numbers are only used in the next section.

## Noise of the evaluation

NavRL's evaluation is a poor guide for choosing a checkpoint. It runs once every 1,000 iterations, and the result jumped by 20 to 30 points between neighbouring checkpoints in our first run. Most of this was not the policy.

The last 11 checkpoints of that run were evaluated again with five different states of the obstacles:

- The success rate of the same checkpoint changed by up to 35 points with the state of the obstacles alone.
- The standard deviation over all 55 evaluations was 10 points. It would be 1.6 points if the 1024 drones were independent. They are not: they start 3 cm apart and neighbours mostly share their fate, so one evaluation is worth about 16 independent flights (6 to 43).

![Outcome of each drone](figures/eval_outcomes.png)

The port therefore evaluates under fixed conditions: four runs, each with a stored state of the obstacles and a different direction across the map. The noise drops from about 10 to 4 points. Afterwards, the training continues exactly where it was; NavRL's evaluation moves the obstacles and resets the random numbers.

![Evaluation under fixed conditions](figures/eval_fixed_conditions.png)

With this evaluation the last 11 checkpoints of the run are nearly equal (37 to 52% over 16 runs). The checkpoint with the best score in NavRL's evaluation (71%) is an average one (44%).

## Open questions

- Where the last points to the paper's 94% with 60 dynamic obstacles come from. How the number was measured has been asked in [NavRL issue 139](https://github.com/Zhefan-Xu/NavRL/issues/139) without an answer.
- Whether the curriculum gives better policies. It did here, but in a single run.
- Whether the policies fly as well in Isaac Sim or on a real drone. Nothing outside this port was tried.

## How to reproduce

`$RELEASED` is `quick-demos/ckpts/navrl_checkpoint.pt` from the NavRL repository. All commands need the Python of the Isaac Lab environment.

| Result | Command | Output |
|---|---|---|
| Training runs | `scripts/train.sh seed1_dyn60 36621 --seed 1 --num_dyn_obstacles 60`, then `python -m navrl_lab.tools.compact_log logs/seed1_dyn60/log.jsonl results/runs/seed1_dyn60`. Boxes on the ground: `--vertical_range 0`. Curriculum: `--curriculum 60,80,100,120` | `results/runs/` |
| Success rates | `scripts/measure_success.sh $RELEASED` | `results/success.jsonl` |
| Returns and value network | `scripts/measure_critic.sh $RELEASED` | `results/critic.jsonl` |
| Input weights | `python -m navrl_lab.tools.input_weights --out results/input_weights.csv navrl_released=$RELEASED results/runs/seed?_dyn?0/checkpoint.pt results/runs/*_ground/checkpoint.pt` | `results/input_weights.csv` |
| Length of the released training | `python -m navrl_lab.tools.weight_growth` | |
| Highest log row of the released policy | `python -m navrl_lab.tools.log_rows --checkpoint $RELEASED --name navrl_released --num_dyn_obstacles 60 --vertical_range 0`, also with `--seed 1` and `--seed 2` | `results/log_rows.jsonl` |
| Noise of the evaluation | `python -m navrl_lab.tools.eval_study`, `eval_ckpts` and their `_report` | `results/eval_study.npz`, `results/eval_ckpts.jsonl` |
| Figures and tables | `python -m navrl_lab.tools.figures` | `docs/figures/` |

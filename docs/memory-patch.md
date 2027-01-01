# A patch for the original NavRL: less GPU memory during evaluation

NavRL's own training (Isaac Sim 2023.1) ran out of GPU memory with 1024 drones on a laptop with an RTX 4090 (16 GB). `patches/navrl-eval-memory.patch` removes the part of the problem that lies in the evaluation. It applies to NavRL commit `3725bcc`.

**The patch has not been run in Isaac Sim**, because Isaac Sim 2023.1 could not be obtained. How much memory it saves there, and whether 1024 drones then fit into 16 GB, is not known. The port in this repository avoids the problem altogether: it needs about 1.3 GB.

## What it changes

| File | Change |
|---|---|
| `training/scripts/utils.py` | The evaluation kept every step of every drone (1024 x 2200 steps) on the GPU, although only the statistics of each drone's first episode are used. The patch keeps only those and stops when all first episodes have ended |
| `training/scripts/train.py` | No evaluation before the first update by default (the out-of-memory error of NavRL's issue 91 happens in it), `torch.cuda.empty_cache()` after each evaluation, GPU memory in the log |
| `training/cfg/train.yaml` | Switches for the above |

New settings, which can be given on the command line:

- `eval.at_start` (default `false`): evaluate before the first update, as NavRL does.
- `eval.record_video` (default `null`): record a video of the evaluation. `null` records only when a window is open.
- `eval.empty_cache` (default `true`): return PyTorch's cached memory after each evaluation, so that Isaac Sim can use it.

The log gets `mem/device_used_gib`, `mem/torch_allocated_gib`, `mem/torch_reserved_gib` and `mem/torch_peak_allocated_gib`. The difference between device use and PyTorch's reserved memory is roughly what Isaac Sim uses.

## How to use it

```bash
cd NavRL
git apply PATH/TO/navrl-isaaclab-go2/patches/navrl-eval-memory.patch
cd isaac-training
python training/scripts/train.py headless=True env.num_envs=1024 env.num_obstacles=350 env_dyn.num_obstacles=80 wandb.mode=offline
```

If this still runs out of memory, the evaluation was not the cause. The `mem/*` curves then show whether PyTorch or Isaac Sim is growing. With fewer drones, `env.num_envs=512 algo.training_frame_num=64` keeps the number of samples per update.

## How it was checked

`tests/test_memory_patch.py` runs the old and the new evaluation on a simulated environment (64 drones with random episode lengths, some that never finish) with 20 random seeds. The averages agree in every case. It needs only the CPU version of torch and tensordict:

```bash
python tests/test_memory_patch.py PATH/TO/patched/NavRL/isaac-training/training/scripts/utils.py
```

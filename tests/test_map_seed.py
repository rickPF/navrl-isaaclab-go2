"""--map_seed fixes the map and --seed the rest: compare hashes of environments built in separate processes.

  python tests/test_map_seed.py        (needs Isaac Lab and a GPU, about a minute)
"""

import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def child(seed, map_seed):
    from isaaclab.app import launch_simulation

    from navrl_lab.env import NavRLEnv, NavRLEnvCfg

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = 16
    cfg.seed, cfg.map_seed = seed, map_seed
    h = lambda x: hashlib.md5(x.tobytes()).hexdigest()[:8]  # noqa: E731
    with launch_simulation(cfg, {"device": "cuda:0", "headless": True}):
        import numpy as np

        env = NavRLEnv(cfg)
        terrain = h(np.asarray(env.scene.terrain.navrl_meshes["terrain"].vertices))
        origins = h(env.dyn_obs_origin.cpu().numpy())
        env.reset()
        starts = h(env._drone_state()[0].cpu().numpy())
        env.set_num_dynamic_obstacles(40)
        env.set_num_dynamic_obstacles(80)
        again = h(env.dyn_obs_origin.cpu().numpy())
        print("RESULT", terrain, origins, starts, again, flush=True)
        env.close()


def main():
    cases = [(0, None), (5, 0), (1, None), (5, 1), (5, None)]
    env = {**os.environ, "PYTHONPATH": ROOT}
    procs = [subprocess.Popen([sys.executable, __file__, str(s), str(m)], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for s, m in cases]
    res = {}
    for c, p in zip(cases, procs):
        out = p.communicate()[0]
        line = [x for x in out.splitlines() if x.startswith("RESULT")]
        assert line, out[-3000:]
        res[c] = line[0].split()[1:]
        print(f"seed {c[0]}, map_seed {c[1]}: terrain {res[c][0]}, origins {res[c][1]}, start positions {res[c][2]}")
    for a, b in (((0, None), (5, 0)), ((1, None), (5, 1))):
        assert res[a][:2] == res[b][:2], "same map seed, different map"
        assert res[a][2] != res[b][2], "different seeds, same start positions"
    assert res[(5, 0)][2] == res[(5, 1)][2] == res[(5, None)][2], "start positions depend on the map seed"
    assert len({r[0] for r in res.values()}) == 3 and len({r[1] for r in res.values()}) == 3
    assert all(r[1] == r[3] for r in res.values()), "set_num_dynamic_obstacles does not restore the same origins"
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(int(sys.argv[1]), None if sys.argv[2] == "None" else int(sys.argv[2]))
    else:
        main()

"""Check that the streaming evaluate() gives the same stats as the original
rollout + take_first_episode, using a fake env (no Isaac Sim)."""
import sys, types, contextlib, importlib.util, enum
import torch
from tensordict import TensorDict

# stubs for modules utils.py imports
wandb = types.ModuleType("wandb"); wandb.Video = lambda *a, **k: "video"
sys.modules["wandb"] = wandb
class RenderCallback:
    def __init__(self, interval=2): self.frames = []; self.i = 0; self.interval = interval
    def __call__(self, env, *a):
        if self.i % self.interval == 0: self.frames.append(0)
        self.i += 1
    def get_video_array(self, axes): return self.frames
for name in ["omni_drones", "omni_drones.utils", "omni_drones.utils.torchrl", "torchrl", "torchrl.envs", "torchrl.envs.utils"]:
    sys.modules[name] = types.ModuleType(name)
sys.modules["omni_drones.utils.torchrl"].RenderCallback = RenderCallback
class ExplorationType(enum.Enum): MEAN = 0; RANDOM = 1
sys.modules["torchrl.envs.utils"].ExplorationType = ExplorationType
sys.modules["torchrl.envs.utils"].set_exploration_type = lambda t: contextlib.nullcontext()
tdmod = types.ModuleType("tensordict.tensordict"); tdmod.TensorDict = TensorDict
sys.modules["tensordict.tensordict"] = tdmod

spec = importlib.util.spec_from_file_location("navrl_utils", sys.argv[1])
U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)

class FakeEnv:
    """Episodes end at a random length; some never end within max_episode_length."""
    def __init__(self, n, T, seed):
        self.n, self.max_episode_length = n, T
        self.g = torch.Generator().manual_seed(seed)
        self.rendering = None
    def _new_len(self, k):
        # 1..2T, so a part of the envs never finishes; 1 means done at step 0
        return torch.randint(1, 2 * self.max_episode_length, (k,), generator=self.g)
    def reset(self):
        self.t = torch.zeros(self.n); self.ret = torch.zeros(self.n)
        self.len = self._new_len(self.n).float()
        return TensorDict({"obs": torch.zeros(self.n, 3)}, [self.n])
    def step_and_maybe_reset(self, td):
        r = torch.rand(self.n, generator=self.g)
        self.t += 1; self.ret += r
        done = self.t >= self.len
        stats = TensorDict({"return": self.ret.clone()[:, None], "episode_len": self.t.clone()[:, None],
                            "reach_goal": (r > 0.5).float()[:, None]}, [self.n])
        out = td.clone(); out["next"] = TensorDict({"done": done[:, None], "stats": stats}, [self.n])
        k = int(done.sum())
        self.t[done] = 0; self.ret[done] = 0; self.len[done] = self._new_len(k).float()
        return out, TensorDict({"obs": torch.zeros(self.n, 3)}, [self.n])
    def enable_render(self, on): self.rendering = on
    def eval(self): pass
    def train(self): pass
    def set_seed(self, s): pass

def original(env, policy, T):
    # upstream: rollout(max_steps=T, break_when_any_done=False), then take_first_episode
    td_ = env.reset(); tds = []
    for i in range(T):
        td_ = policy(td_)
        td, td_ = env.step_and_maybe_reset(td_)
        tds.append(td)
    trajs = torch.stack(tds, 1)
    done = trajs.get(("next", "done"))
    first_done = torch.argmax(done.long(), dim=1).cpu()
    def take_first_episode(tensor):
        indices = first_done.reshape(first_done.shape + (1,) * (tensor.ndim - 2))
        return torch.take_along_dim(tensor, indices, dim=1).reshape(-1)
    traj_stats = {k: take_first_episode(v) for k, v in trajs[("next", "stats")].cpu().items()}
    return {"eval/stats." + k: torch.mean(v.float()).item() for k, v in traj_stats.items()}, done.shape[1]

class Cfg(dict):
    def __getattr__(self, k): return self[k]
policy = lambda td: td
ok = True
for seed in range(20):
    for headless, rec in [(True, None), (False, None), (True, True)]:
        n, T = 64, 50
        cfg = Cfg(headless=headless, eval=Cfg(record_video=rec), sim=Cfg(dt=0.016, substeps=1))
        ref, _ = original(FakeEnv(n, T, seed), policy, T)
        env = FakeEnv(n, T, seed)
        got = U.evaluate(env, policy, cfg)
        same = all(abs(ref[k] - got[k]) < 1e-6 for k in ref)
        video_expected = (not headless) if rec is None else rec
        ok &= same and (("recording" in got) == video_expected) and env.rendering == (not headless)
        if not same: print("MISMATCH", seed, ref, got)
print("all match" if ok else "FAILED")

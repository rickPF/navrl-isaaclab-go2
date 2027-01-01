"""A walking Unitree Go2 in MuJoCo.

Body: MuJoCo Menagerie ``unitree_go2`` (not part of this repository, see ``fetch_assets.sh``). Gait: a policy trained in
Isaac Lab (task ``Isaac-Velocity-Flat-UnitreeGo2``) that follows a velocity command (vx, vy, yaw rate), as the sport
mode of the real robot does. It is here to give the sensors a realistic motion; it is not meant for the real robot.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("GO2_ASSETS", HERE / "assets"))

SIM_DT = 0.005
DECIMATION = 4  # the gait policy runs at 50 Hz
KP, KD = 25.0, 0.5
ACTION_SCALE = 0.25
CMD_RATE = np.array([3.0, 3.0, 5.0])  # [m/s^2, m/s^2, rad/s^2]
STAND = np.tile([0.1, 0.8, -1.5], 4)
STAND[[3, 9]] = -0.1  # right hips
STAND[[7, 10]] = 1.0  # rear thighs
CROUCH = np.array([0.0, 1.36, -2.65, 0.0, 1.36, -2.65, -0.2, 1.36, -2.65, 0.2, 1.36, -2.65])  # lying down
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
EFFORT = np.tile([23.7, 23.7, 45.43], 4)
SPEED = np.tile([30.1, 30.1, 15.7], 4)


def robot_spec() -> mujoco.MjSpec:
    """The Go2 with the joint properties used in the training of the gait."""
    spec = mujoco.MjSpec.from_file(str(ASSETS / "unitree_go2" / "go2.xml"))
    spec.option.timestep = SIM_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.impratio = 1
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.damping, j.frictionloss = [0.0, 0.0, 0.0], 0.0
    return spec


class Gait:
    """The trained network: 48 numbers in, 12 joint targets out."""

    def __init__(self, path=HERE.parent / "models" / "go2_gait.npz"):
        with np.load(path) as f:
            self.w = [f[f"w{i}"] for i in range(4)]
            self.b = [f[f"b{i}"] for i in range(4)]
            self.order = f["order"]  # policy joint i is joint order[i] of JOINTS

    def __call__(self, lin, ang, gravity, cmd, q, qd, last):
        o = self.order
        x = np.concatenate([lin, ang, gravity, cmd, (q - STAND)[o], qd[o], last]).astype(np.float32)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = w @ x + b
            if i < 3:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


class Go2:
    """Steps the robot in a given model. ``cmd``: velocity in the body frame [m/s, m/s, rad/s]."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, gait: Gait | None = None):
        self.m, self.d = model, data
        self.gait = gait or Gait()
        self.base = model.body("base").id
        self.qadr = np.array([model.joint(n).qposadr[0] for n in JOINTS])
        self.vadr = np.array([model.joint(n).dofadr[0] for n in JOINTS])
        self.act = np.array([next(a for a in range(model.nu) if model.actuator_trnid[a, 0] == model.joint(n).id) for n in JOINTS])
        self.geoms = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == self.base}
        self.cmd = np.zeros(3)  # what is asked for
        self.cmd_now = np.zeros(3)  # what the gait follows: changes smoothly, as in the sport mode of the real robot
        self.mode = "walk"  # walk | lie | stand (stand: get up)
        self.t_mode = 0.0
        self.t_still = 0.0  # time of the last command to move
        self.hold = None  # when it stopped stepping, and the joint targets at that time
        self.target = STAND.copy()
        self.last = np.zeros(12)
        self.q_from = STAND.copy()
        self.gyro = np.zeros((DECIMATION, 3))  # angular velocity in the body frame during the last step, at 200 Hz [rad/s]
        self.poses = []  # position and orientation during the last step, at 200 Hz
        self.accelerometer = next((model.sensor_adr[i] for i in range(model.nsensor) if model.sensor(i).name == "accelerometer"), None)
        self.acc = np.zeros((DECIMATION, 3))  # what it measured [m/s^2]

    def reset(self, x, y, yaw):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = x, y, 0.36
        self.d.qpos[3:7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        self.d.qpos[self.qadr] = STAND
        self.last[:] = 0
        self.cmd[:] = self.cmd_now[:] = 0
        self.mode, self.t_still, self.hold, self.target = "walk", 0.0, None, STAND.copy()
        mujoco.mj_forward(self.m, self.d)

    def set_mode(self, mode):
        self.mode, self.t_mode = mode, self.d.time
        self.q_from = self.d.qpos[self.qadr].copy()

    def rot(self):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, self.d.qpos[3:7])
        return r.reshape(3, 3)

    def _feet_down(self):
        legs = set()
        for c in range(self.d.ncon):
            for g in self.d.contact.geom[c]:
                name = self.m.body(self.m.geom_bodyid[g]).name
                if name.endswith("_calf"):
                    legs.add(name)
        return len(legs)

    def _square_up(self, t):
        """Joint targets while it goes from walking to standing: it sets one foot after the other in its place."""
        target = self.hold[1].copy()
        for i, leg in enumerate((2, 0, 3, 1)):
            u = np.clip((t - 0.1) / 0.16 - i, 0, 1)
            j = slice(3 * leg, 3 * leg + 3)
            s = u * u * (3 - 2 * u)
            target[j] = (1 - s) * self.hold[1][j] + s * STAND[j] + np.sin(np.pi * u) * np.array([0, 0.3, -0.6])
        return target

    def step(self):
        """One step of the gait policy (0.02 s)."""
        d, r = self.d, self.rot()
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        kp, kd = KP, KD
        self.cmd_now += np.clip(self.cmd - self.cmd_now, -CMD_RATE * 0.02, CMD_RATE * 0.02)
        if np.abs(self.cmd_now).max() > 0.02:
            self.t_still = d.time
        still = d.time - self.t_still
        if self.mode != "walk" or still < 0.02:
            self.hold = None
        elif self.hold is None and still > 0.05:  # without a command it stops stepping, as the real one does
            calm = np.hypot(*d.qvel[:2]) < 0.06 and abs(d.qvel[5]) < 0.2 and self._feet_down() == 4
            if calm or still > 1.5:
                self.hold = d.time, q + np.clip(KP * (self.target - q) - KD * qd, -EFFORT, EFFORT) / 60.0
        if self.hold is not None:
            target = self._square_up(d.time - self.hold[0])
            kp, kd = 60.0, 3.0
            self.last = np.zeros(12)
        elif self.mode == "walk":
            act = self.gait(r.T @ d.qvel[:3], d.qvel[3:6], -r[2], self.cmd_now, q, qd, self.last)
            self.last = act
            target = STAND.copy()
            target[self.gait.order] += ACTION_SCALE * act
            self.target = target
        else:
            s = np.clip((d.time - self.t_mode) / 1.5, 0, 1)
            s = s * s * (3 - 2 * s)
            target = (1 - s) * self.q_from + s * (CROUCH if self.mode == "lie" else STAND)
            kp, kd = 60.0, 3.0
            self.last = np.zeros(12)
            if self.mode == "stand" and d.time - self.t_mode > 1.8:
                self.mode, self.t_still = "walk", d.time - 1.0
                self.hold = d.time - 1.0, STAND.copy()
        self.poses = []
        for i in range(DECIMATION):
            q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
            tau = kp * (target - q) - kd * qd
            hi = np.clip(EFFORT * (1 - qd / SPEED), 0, EFFORT)  # DC motor: less torque at speed
            lo = np.clip(EFFORT * (-1 - qd / SPEED), -EFFORT, 0)
            d.ctrl[self.act] = np.clip(tau, lo, hi)
            mujoco.mj_step(self.m, d)
            self.gyro[i] = d.qvel[3:6]
            self.poses.append((d.qpos[:3].copy(), self.rot()))
            if self.accelerometer is not None:
                self.acc[i] = d.sensordata[self.accelerometer:self.accelerometer + 3]

    @property
    def yaw(self):
        r = self.rot()
        return np.arctan2(r[1, 0], r[0, 0])

    def fallen(self):
        return self.rot()[2, 2] < 0.6 or not np.isfinite(self.d.qpos).all()

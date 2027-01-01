"""Missions: a list of steps in a YAML file, with docking as one of them.

    frame: dock              # coordinates of the waypoints: "dock" or "odom"
    dock:
      pose: [0, 0, 0]        # only for frame: odom. x, y [m], heading [deg] of the dock, roughly
      markers: [{id: 0, size: 0.16, y: 0.0, z: 0.30}]
      docked: [-0.75, 0, 0]        # position of the body in the frame of the dock [m, m, deg], see docking.py
      lie_shift: [-0.047, 0, 0]    # how the body moves while it lies down [m, m, deg]
    battery: {low: 25, resume: 80}   # [%] at `low` the robot goes to the dock, at `resume` it goes on
    repeat: 1
    steps:
      - undock
      - goto: [4.0, 1.5]
      - goto: [6.0, 0.0, 90]         # with a heading [deg]
      - wait: 5                      # [s]
      - dock
      - charge: 80                   # until 80 %

frame: dock has its origin on the floor below the markers, x away from the dock into the room, y to the left when
looking into the room. The robot must start on the dock (first step: undock). It then knows where the dock is, and it corrects
the drift of the odometry each time it sees the dock again.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import yaml

from .docking import Action, DockConfig, Docking
from .marker import Marker, wrap

STEPS = ("undock", "goto", "wait", "dock", "charge")


class MissionError(ValueError):
    pass


def dock_config(d: dict) -> DockConfig:
    """The `dock` part of a mission file. Every field of DockConfig can be set. Angles are in degrees."""
    d = dict(d or {})
    d.pop("pose", None)
    if "markers" in d:
        d["markers"] = [Marker(**m) for m in d["markers"]]
        if not d["markers"]:
            raise MissionError("dock.markers is empty")
    for k in ("docked", "lie_shift", "tol"):
        if k in d:
            x, y, a = d[k]
            d[k] = (float(x), float(y), float(np.deg2rad(a)))
    unknown = set(d) - {f.name for f in fields(DockConfig)}
    if unknown:
        raise MissionError(f"unknown entries in dock: {', '.join(sorted(unknown))}")
    return DockConfig(**d)


def load(path_or_text) -> dict:
    text = path_or_text if "\n" in str(path_or_text) else open(path_or_text).read()
    m = yaml.safe_load(text)
    if not isinstance(m, dict):
        raise MissionError("a mission is a mapping with the entry steps")
    m.setdefault("frame", "odom")
    if m["frame"] not in ("odom", "dock"):
        raise MissionError("frame must be odom or dock")
    steps = []
    for s in m.get("steps") or []:
        kind, value = (s, None) if isinstance(s, str) else next(iter(s.items()))
        if kind not in STEPS or (isinstance(s, dict) and len(s) != 1):
            raise MissionError(f"unknown step: {s}")
        if kind == "goto" and (not isinstance(value, list) or len(value) not in (2, 3)):
            raise MissionError(f"goto needs [x, y] or [x, y, heading]: {s}")
        if kind in ("wait", "charge") and not isinstance(value, (int, float)):
            raise MissionError(f"{kind} needs a number: {s}")
        steps.append((kind, value))
    if not steps:
        raise MissionError("the mission has no steps")
    m["steps"] = steps
    if m["frame"] == "dock" and steps[0][0] != "undock":
        raise MissionError("with frame: dock the first step must be undock")
    if m["frame"] == "odom" and any(k == "dock" for k, _ in steps) and steps[0][0] != "undock" and "pose" not in (m.get("dock") or {}):
        raise MissionError("dock.pose is needed: the mission does not start on the dock")
    return m


class Mission:
    """step() at 10 to 50 Hz until `done`. It returns an Action for the navigator or the robot."""

    AWAY = 0.45  # farther from the waypoint while it waits, the robot goes back to it. The navigator stops within 0.3 m [m]

    def __init__(self, spec: dict, docking: Docking, log=print):
        self.spec, self.docking, self.log = spec, docking, log
        self.steps = list(spec["steps"]) * int(spec.get("repeat", 1))
        self.battery = spec.get("battery") or {}
        self.failed, self.done, self.text = "", False, ""
        self.dock = None  # x, y, heading in the odometry frame, as far as it is known
        d = (spec.get("dock") or {}).get("pose")
        if d is not None and spec["frame"] == "odom":
            self.dock = np.array([d[0], d[1], np.deg2rad(d[2])], float)
        self._t0, self._phase = None, 0
        self._place, self._returns = None, 0  # the waypoint where it is now, and how often it went back there

    @property
    def step_name(self):
        return "done" if self.done else self.steps[0][0]

    def _next(self):
        self.steps.pop(0)
        self._t0, self._phase = None, 0
        self.done = not self.steps

    def _stop(self, reason):
        self.failed, self.done = reason, True
        self.log(f"mission stopped: {reason}")
        return Action()

    def waypoint(self, value):
        """(x, y, heading or None) in the odometry frame."""
        x, y = float(value[0]), float(value[1])
        a = np.deg2rad(value[2]) if len(value) > 2 else None
        if self.spec["frame"] == "odom":
            return x, y, a
        b = self.dock[2] + np.pi  # the x axis points away from the dock
        c, s = np.cos(b), np.sin(b)
        return self.dock[0] + c * x - s * y, self.dock[1] + s * x + c * y, None if a is None else wrap(a + b)

    def step(self, t, p, yaw, reached=False, battery=None, charging=None) -> Action:
        """p, yaw: the body in the odometry frame. reached: the navigator has arrived at the goal of the last Action."""
        if self.done:
            return Action()
        low = self.battery.get("low")
        kind = self.steps[0][0]
        if low is not None and battery is not None and battery < low and kind in ("goto", "wait") and self.dock is not None:
            self.log(f"battery at {battery:.0f} %: to the dock")
            back = [("goto", self._place)] if kind == "wait" and self._place is not None else []
            self.steps[:0] = [("dock", None), ("charge", self.battery.get("resume", 80)), ("undock", None), *back]
            self._t0, self._phase, kind = None, 0, "dock"
        first = self._t0 is None
        if first:
            self._t0 = t
            value = self.steps[0][1]
            self.text = kind if value is None else f"{kind} {value}"
            self.log(self.text)
        return getattr(self, "_" + kind)(t, np.asarray(p, float)[:2], yaw, self.steps[0][1], first, reached, battery, charging)

    # ---- the steps

    def _goto(self, t, p, yaw, value, first, reached, *_):
        x, y, a = self.waypoint(value)
        d = float(np.hypot(x - p[0], y - p[1]))
        if first:
            self._limit, self._place = 30.0 + 5.0 * d, value
        elif self._phase == 0 and reached:
            self._phase = 1
        if self._phase == 0:
            if t - self._t0 > self._limit:
                self.log(f"could not reach {value}, {d:.1f} m left: going on with the next step")
                self._next()
                return Action()
            return Action("goto", goal=(x, y))
        err = 0.0 if a is None else wrap(a - yaw)
        if abs(err) < np.deg2rad(5) or t - self._t0 > self._limit + 10.0:
            self._next()
            return Action()
        return Action("drive", vel=(0.0, 0.0, float(np.clip(1.5 * err, -0.8, 0.8) + 0.1 * np.sign(err))))

    def _wait(self, t, p, yaw, value, *_):
        """The time that it needs to go back after it had to step aside for somebody does not count."""
        left = value - (t - self._t0)
        if left < 0.0:
            self._next()
            self._returns = 0
        elif self._place is not None and self._returns < 5:
            x, y, _ = self.waypoint(self._place)
            if np.hypot(x - p[0], y - p[1]) > self.AWAY:
                self.steps[:1] = [("goto", self._place), ("wait", round(left, 1))]
                self._t0, self._phase, self._returns = None, 0, self._returns + 1
        return Action()

    def _undock(self, t, p, yaw, value, first, *_):
        d = self.docking
        if first:
            self._place = None
            d.undock(t)
        a = d.step(t)
        if d.done:
            if d.dock.x is not None and d.dock.n >= 5:
                self.dock = d.dock.x.copy()
            elif self.spec["frame"] == "dock" and self.dock is None:
                return self._stop("the markers of the dock were not seen while leaving it")
            self._next()
        return a

    def _dock(self, t, p, yaw, value, first, reached, battery, charging):
        d = self.docking
        if self.dock is None:
            return self._stop("the place of the dock is not known")
        x, y = d.staging_point(self.dock)
        if self._phase == 0:  # to a point in front of the dock
            way = float(np.hypot(x - p[0], y - p[1]))
            if first:
                self._place = None
                self._limit = 60.0 + 5.0 * way
            elif way < d.cfg.look_ahead and d.state != "look":
                d.look(t)
            seen = d.seen(t)
            if seen is not None:
                off = float(np.hypot(*(seen - self.dock)[:2]))
                if off > 0.5 or abs(wrap(seen[2] - self.dock[2])) > np.deg2rad(20):  # with less, start() finds it anyway
                    self.log(f"the dock is {off:.1f} m from where it was expected: the odometry has drifted")
                    self.dock, reached = seen, False
                    x, y = d.staging_point(seen)
            if not first and (reached or t - self._t0 > self._limit):
                self._phase = 1
                d.start(t, self.dock)
            else:
                return Action("goto", goal=(x, y))
        a = d.step(t, charging)
        if d.state == "failed":
            return self._stop(f"docking failed: {d.reason}")
        if d.done:
            self.dock = d.dock.x.copy()
            self.log("docked" + (f" ({d.reason})" if d.reason else ""))
            self._next()
        return a

    def _charge(self, t, p, yaw, value, first, reached, battery, charging):
        if battery is None:
            return self._stop("charge: the robot does not tell the state of its battery")
        if battery >= value:
            self._next()
        elif charging is False and t - self._t0 > 60.0:
            return self._stop("charging has stopped")
        return Action("lie")

"""The closed loop: sense -> estimate -> control -> act, once per control step."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from dronelab.core import Belief, DroneSim, Reference


class ClosedLoop:
    """Runs sensors, any number of estimators side by side, and one controller.

    All estimators see the same readings; the one named by `feedback` drives the controller
    ("truth" feeds the true state, as if the drone had perfect state knowledge).

    Order within a step at time t_k:
      1. sensors measure the true state x_k (those that are enabled and due),
      2. every estimator runs step(u_{k-1}, y_k) and returns its belief,
      3. the controller computes u_k from the feedback belief and the reference,
      4. the simulator applies u_k for dt, giving x_{k+1}.
    """

    def __init__(
        self,
        drone: DroneSim,
        sensors: list,
        estimators: dict,
        controller,
        reference: Callable[[float], Reference] | None = None,
        feedback: str | None = None,
        seed: int = 0,
    ):
        self.drone, self.sensors, self.estimators = drone, sensors, estimators
        self.controller, self.reference = controller, reference
        self.feedback = feedback or next(iter(estimators), "truth")
        self.seed = seed
        self.reset()

    @property
    def t(self) -> float:
        return self.drone.t

    @property
    def dt(self) -> float:
        return self.drone.dt

    def sensor(self, name: str):
        return next(s for s in self.sensors if s.name == name)

    def reset(self, pos=(0.0, 0.0, 0.0), yaw: float = 0.0):
        rng = np.random.default_rng(self.seed)
        for s in self.sensors:
            s.reset(np.random.default_rng(rng.integers(2**32)))
        self.state = self.drone.reset(pos, yaw)
        self.prev = self.state.copy()
        self.beliefs = {name: est.reset(self.state.copy()) for name, est in self.estimators.items()}
        self.controller.reset()
        self.u = np.zeros(4)
        self.y: dict = {}
        self.ref = Reference(np.asarray(pos, dtype=float), yaw=yaw)
        self.history: dict[str, list] = {"t": [], "pos": [], "vel": [], "quat": [], "ref": [], "u": []}
        for name in self.estimators:
            self.history[f"{name}/pos"] = []
            self.history[f"{name}/pos_var"] = []

    def _due(self, sensor) -> bool:
        if not sensor.enabled:
            return False
        if sensor.rate is None:
            return True
        every = max(1, round(self.drone.ctrl_freq / sensor.rate))
        return self.drone.steps % every == 0

    def step(self, ref: Reference | None = None):
        """Advance one control step. `ref` overrides the reference generator."""
        x, dt = self.state, self.dt
        self.y = {s.name: s.measure(x, self.prev, dt) if self._due(s) else None for s in self.sensors}
        self.beliefs = {name: est.step(self.u, self.y) for name, est in self.estimators.items()}
        self.ref = ref if ref is not None else self.reference(self.t)
        self.u = self.controller(self.feedback_belief, self.ref)
        self._log()
        self.prev, self.state = x, self.drone.step(self.u)

    @property
    def feedback_belief(self) -> Belief:
        if self.feedback == "truth":
            return Belief(self.state)
        return self.beliefs[self.feedback]

    def run(self, duration: float) -> dict[str, np.ndarray]:
        for _ in range(round(duration / self.dt)):
            self.step()
        return self.results()

    def _log(self):
        h, x = self.history, self.state
        h["t"].append(self.t)
        h["pos"].append(x.pos)
        h["vel"].append(x.vel)
        h["quat"].append(x.quat)
        h["ref"].append(self.ref.pos)
        h["u"].append(self.u)
        for name, b in self.beliefs.items():
            h[f"{name}/pos"].append(b.mean.pos)
            var = np.diag(b.pos_cov) if b.pos_cov is not None else np.full(3, np.nan)
            h[f"{name}/pos_var"].append(var)

    def results(self) -> dict[str, np.ndarray]:
        """History as arrays: t, true pos/vel/quat, reference, commands, and per estimator its mean
        position and position variances (keys "<name>/pos", "<name>/pos_var")."""
        return {k: np.array(v) for k, v in self.history.items()}

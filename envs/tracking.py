"""Single-plant Gymnasium tracking using the contractionRL 277ef968 benchmark."""

import gymnasium as gym
import numpy as np
import torch

from contractionRL.dynamics.models import DynamicsModelEnsemble


class TrackingEnv(gym.Env):
    reference_harmonics = 5
    reference_excitation = 1.0
    include_reference_trim = False
    failure_penalty = 0.0

    def __init__(self, terminate_on_failure=True):
        self.terminate_on_failure = terminate_on_failure

        # Define x space
        self.raw_x_dim = len(self.x_bounds[0])

        self.x_dim = self.raw_x_dim + len(self.angle_indices)
        self._non_pos_indices = [i for i in range(self.x_dim) if i not in self.pos_indices]
        self.x_space = gym.spaces.Box(-np.inf, np.inf, shape=(len(self._non_pos_indices),), dtype=np.float32)

        # Define xref space
        self.xref_space = gym.spaces.Box(-np.inf, np.inf, shape=self.x_space.shape, dtype=np.float32)

        # Define xi space
        uref_low, uref_high = np.asarray(self.uref_bounds, dtype=np.float32)
        self._active_uref = uref_low < uref_high
        self._harmonic_uref = self._active_uref & (np.asarray(self.reference_excitation) != 0.0)
        harmonic_dim = np.count_nonzero(self._harmonic_uref)

        xi_dim = self.reference_harmonics * harmonic_dim + int(harmonic_dim > 0)
        if self.include_reference_trim:
            xi_dim += np.count_nonzero(self._active_uref)
        if xi_dim:
            self.xi_space = gym.spaces.Box(-np.inf, np.inf, shape=(xi_dim,), dtype=np.float32)

        # Define u space
        u_low, u_high = np.asarray(self.u_bounds, dtype=np.float32)
        self.u_dim = u_high.size
        self.u_space = gym.spaces.Box(u_low, u_high)
        self.action_space = self.u_space

        self.observation_space = self.obs_space = gym.spaces.Dict({
            "rel_pos": gym.spaces.Box(-np.inf, np.inf, shape=(len(self.pos_indices),), dtype=np.float32),
            "x_remainder": self.x_space,
            "xref_remainder": self.xref_space,
            "uref": gym.spaces.Box(u_low, u_high),
            **({"xi": self.xi_space} if xi_dim else {}),
        })
        # Define episode length
        self.episode_steps = round(self.duration / self.dt)
        self.obs_space["future_xrefs"] = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.episode_steps, self.x_dim), dtype=np.float32,
        )
        self.obs_space["future_xref_length"] = gym.spaces.Box(
            0, self.episode_steps, shape=(1,), dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        episode = self._draw_episode()
        self.x, self.xref, self.uref, self.xi = episode["x_0"], episode["xref"], episode["uref"], episode["xi"]
        self.raw_x, self.raw_xref = episode["raw_x_0"], episode["raw_xref"]

        self._step = 0
        self._sample_gust()
        self._tracking_error = self._squared_tracking_error()
        self._init_tracking_error = self._squared_tracking_error()
        self._normalized_tracking_error = self._tracking_error / (self._init_tracking_error + 1e-8)
        return self._observe(), self._info()
    
    def step(self, u):
        u = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
        u = np.clip(u, self.u_space.low, self.u_space.high)
        if self._gust_steps == 0:
            self._sample_gust()

        # for eval_env, learned_dynamics = true_dynamics
        derivative = self.learned_dynamics(self.raw_x, u) + self._gust
        next_raw_x = self.integrate(self.raw_x, derivative)
        finite = np.isfinite(derivative).all() and np.isfinite(next_raw_x).all()
        terminated = bool(not finite or (self.terminate_on_failure and self.failed(next_raw_x)))
        if finite:
            self.raw_x = self.project(next_raw_x)
        self._step += 1
        self._gust_steps -= 1

        error = self._squared_tracking_error()
        reward = self._tracking_error - error - self.failure_penalty * terminated
        self._tracking_error = error
        self._normalized_tracking_error = self._tracking_error / (self._init_tracking_error + 1e-8)
        return self._observe(), reward, terminated, self._step == self.episode_steps, self._info()

    def initial_raw_pair(self):
        # Sample a reference trajectory and an initial agent state
        xref_0 = self.np_random.uniform(*self.xref_bounds)
        error = self.np_random.uniform(*self.error_bounds)
        return xref_0, xref_0 + error

    def _draw_episode(self):
        def _rollout_reference(self, raw_xref_0, weights):
            uref_low, uref_high = np.asarray(self.uref_bounds, dtype=np.float32)

            # Generate ref traj using sinusoidal uref
            time = np.arange(self.episode_steps) * self.dt
            harmonics = np.sin(2.0 * np.pi / self.duration * np.outer(time, np.arange(1, len(weights) + 1)))
            # here, reference_trim allows stable start of the ref traj of neural lander
            trim = self.reference_trim(raw_xref_0)
            excitations = harmonics @ weights + trim

            raw_xref = np.empty((self.episode_steps + 1, raw_xref_0.size))
            uref = np.empty((self.episode_steps, self.u_dim))
            raw_xref[0] = raw_xref_0
            for i, excitation in enumerate(excitations):
                uref[i] = np.clip(self.reference_control(raw_xref[i], excitation), uref_low, uref_high)
                raw_xref[i + 1] = self.integrate(raw_xref[i], self.true_dynamics(raw_xref[i], uref[i]))
            return raw_xref, uref, trim

        def _validate_reference(xref):
            x_low, x_high = self.x_bounds
            inside = ((xref >= x_low) & (xref <= x_high)).all()
            if not inside or np.any(self.failed(xref)):
                return False
            return True

        # Try 64 times to sample a valid reference trajectory inside the tracking domain
        for _ in range(64):
            raw_xref_0, raw_x_0 = self.initial_raw_pair()

            weights = self.np_random.standard_normal((self.reference_harmonics, self.u_dim))
            weights *= self.reference_excitation / np.linalg.norm(weights, axis=0)
            raw_xref, uref, trim = _rollout_reference(self, raw_xref_0, weights)

            # check the ref traj is valid, if not try again
            if not _validate_reference(raw_xref):
                continue

            # embed xref and x_0 to improve optimization
            xref = self._embed(raw_xref).astype(np.float32)
            x_0 = self._embed(raw_x_0).astype(np.float32)

            # Since the reference trajectory is valid, find its context.
            xi = weights[:, self._harmonic_uref].ravel()
            if self.include_reference_trim:
                xi = np.concatenate((xi, np.asarray(trim)[self._active_uref]))
            return {"x_0": x_0, "xref": xref, "uref": uref, "xi": xi, "raw_xref": raw_xref, "raw_xref_0": raw_xref_0, "raw_x_0": raw_x_0}

        raise RuntimeError("Could not sample a reference trajectory inside the tracking domain")

    def _embed(self, state):
        # Embed each angle in the state on its unit circle to improve optimization.
        coordinates = []
        for index, value in enumerate(np.moveaxis(state, -1, 0)):
            if index in self.angle_indices:
                coordinates.extend((np.cos(value), np.sin(value)))
            else:
                coordinates.append(value)
        return np.stack(coordinates, axis=-1)

    def _learned_f_and_B(self, raw_x, u):
        model_input = self._embed(raw_x)[..., self._non_pos_indices].astype(np.float32)
        with torch.no_grad():
            if isinstance(self.model, DynamicsModelEnsemble):
                f, B = self.model.predict_members(torch.as_tensor(model_input, dtype=torch.float32))
                f, B = f.mean(dim=0), B.mean(dim=0)
            else:
                f, B = self.model(model_input, u)
        return np.asarray(f), np.asarray(B)

    def integrate(self, raw_x, x_dot):
        # check given x is raw_x, not embedded x
        assert raw_x.shape[-1] == self.raw_x_dim, "Given x is not raw_x, but embedded x. Please provide raw_x."

        # Euler in physical coordinates advances each embedded angle on its unit circle.
        next_raw_x = raw_x + self.dt * x_dot
        angles = list(self.angle_indices)
        next_raw_x[angles] = (next_raw_x[angles] + np.pi) % (2.0 * np.pi) - np.pi
        return next_raw_x

    def failed(self, state):
        # Check if the state is outside the tracking domain.
        return False

    def project(self, state):
        # Project the state back into the tracking domain.
        return state

    def reference_trim(self, xref_0):
        # Return a reference trim that keeps the reference trajectory inside the tracking domain.
        return 0.0

    def reference_control(self, state, excitation):
        # Return a reference control that keeps the reference trajectory inside the tracking domain.
        return excitation

    def _sample_gust(self):
        gust_low, gust_high = self.gust_bounds
        self._gust = self.np_random.uniform(gust_low, gust_high)
        hold_seconds = self.np_random.uniform(0.0, 1.0)
        hold_steps = int(np.ceil(hold_seconds / self.dt))
        self._gust_steps = min(int(1.0 / self.dt), max(1, hold_steps))

    def _observe(self):
        self.x = self._embed(self.raw_x).astype(np.float32)
        pos = list(self.pos_indices)
        rel_pos = self.raw_x[pos] - self.raw_xref[self._step, pos]
        # The terminal state has no outgoing reference control.
        uref_step = min(self._step, len(self.uref) - 1)

        observation = {
            "rel_pos": rel_pos.astype(np.float32),
            "x_remainder": self.x[self._non_pos_indices],
            "xref_remainder": self.xref[self._step, self._non_pos_indices],
            "uref": self.uref[uref_step].astype(np.float32),
        }
        if self.xi.size:
            xi = self.xi
            if self._harmonic_uref.any():
                xi = np.concatenate((xi, [self._step * self.dt]))
            observation["xi"] = xi.astype(np.float32)

        start = self._step + 1
        xrefs = self.xref[start:]
        observation["future_xrefs"] = np.pad(xrefs, ((0, self._step), (0, 0)))
        observation["future_xrefs"][:len(xrefs), pos] = self.raw_xref[start:, pos] - self.raw_x[pos]
        observation["future_xref_length"] = np.array([len(xrefs)], dtype=np.float32)
        return observation

    def _squared_tracking_error(self):
        error = self.raw_x - self.raw_xref[self._step]
        angles = list(self.angle_indices)
        error[angles] = (error[angles] + np.pi) % (2.0 * np.pi) - np.pi
        return float(np.square(error).sum())

    def _info(self):
        return {
            "tracking_error": self._tracking_error,
            "normalized_tracking_error": self._normalized_tracking_error,
        }

    

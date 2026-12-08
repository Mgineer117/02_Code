"""Single-plant Gymnasium tracking using the contractionRL 277ef968 benchmark."""

import gymnasium as gym
import numpy as np
import torch

from contractionRL.dynamics.models import DynamicsModelEnsemble


class TrackingEnv(gym.Env):
    dynamics_pos_indices = None
    reference_harmonics = 5
    reference_excitation = 1.0
    include_reference_trim = False
    failure_penalty = 0.0

    def __init__(self, terminate_on_failure=True):
        self.terminate_on_failure = terminate_on_failure

        # Define x and xref spaces
        self.x_dim = len(self.x_bounds[0])
        self._obs_indices = {
            key: np.asarray(indices, dtype=np.int64)
            for key, indices in (("pos_indices", self.pos_indices), ("angle_indices", self.angle_indices))
            if len(indices)
        }
        self.x_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.x_dim,), dtype=np.float64)
        self.xref_space = gym.spaces.Box(-np.inf, np.inf, shape=self.x_space.shape, dtype=np.float64)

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
            "x": self.x_space,
            "xref": self.xref_space,
            "uref": gym.spaces.Box(u_low, u_high),
            **{
                key: gym.spaces.Box(0, self.x_dim - 1, shape=indices.shape, dtype=indices.dtype)
                for key, indices in self._obs_indices.items()
            },
            **({"xi": self.xi_space} if xi_dim else {}),
        })

        # Define episode length
        self.episode_steps = round(self.duration / self.dt)
        self.obs_space["future_xrefs"] = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.episode_steps, self.x_dim), dtype=np.float64,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        episode = self._draw_episode()
        self.uref, self.xi = episode["uref"], episode["xi"]
        self.x, self.xref = episode["x_0"], episode["xref"]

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

        # for eval_env, dynamics is true dynamics
        x_dot, _ = self.dynamics(self.x, u)
        derivative = x_dot + self._gust
        next_x = self.integrate(self.x, derivative)
        finite = np.isfinite(derivative).all() and np.isfinite(next_x).all()
        terminated = bool(not finite or (self.terminate_on_failure and self.failed(next_x)))
        if finite:
            self.x = self.project(next_x)
        self._step += 1
        self._gust_steps -= 1

        error = self._squared_tracking_error()
        reward = self._tracking_error - error - self.failure_penalty * terminated
        self._tracking_error = error
        previous_error = self._normalized_tracking_error
        self._normalized_tracking_error = self._tracking_error / (self._init_tracking_error + 1e-8)
        info = self._info()
        info["previous_normalized_tracking_error"] = previous_error
        return self._observe(), reward, terminated, self._step == self.episode_steps, info

    def initial_pair(self):
        # Sample the initial xref and x.
        xref_0 = self.np_random.uniform(*self.xref_bounds)
        error = self.np_random.uniform(*self.error_bounds)
        return xref_0, xref_0 + error

    def _draw_episode(self):
        def _rollout_reference(self, xref_0, weights):
            uref_low, uref_high = np.asarray(self.uref_bounds, dtype=np.float32)

            # Generate ref traj using sinusoidal uref
            reference_steps = 2 * self.episode_steps
            time = np.arange(reference_steps) * self.dt
            harmonics = np.sin(2.0 * np.pi / (2 * self.duration) * np.outer(time, np.arange(1, len(weights) + 1)))
            # here, reference_trim allows stable start of the ref traj of neural lander
            trim = self.reference_trim(xref_0)
            excitations = harmonics @ weights + trim

            xref = np.empty((reference_steps + 1, xref_0.size))
            uref = np.empty((reference_steps, self.u_dim))
            xref[0] = xref_0
            for i, excitation in enumerate(excitations):
                uref[i] = np.clip(self.reference_control(xref[i], excitation), uref_low, uref_high)
                x_dot, _ = self.true_dynamics(xref[i], uref[i])
                xref[i + 1] = self.integrate(xref[i], x_dot)
            return xref, uref, trim

        def _validate_reference(xref):
            x_low, x_high = self.x_bounds
            inside = ((xref >= x_low) & (xref <= x_high)).all()
            if not inside or np.any(self.failed(xref)):
                return False
            return True

        # Try 64 times to sample a valid reference trajectory inside the tracking domain
        for _ in range(64):
            xref_0, x_0 = self.initial_pair()

            weights = self.np_random.standard_normal((self.reference_harmonics, self.u_dim))
            weights *= self.reference_excitation / np.linalg.norm(weights, axis=0)
            xref, uref, trim = _rollout_reference(self, xref_0, weights)

            # check the ref traj is valid, if not try again
            if not _validate_reference(xref):
                continue

            # Since the reference trajectory is valid, find its context.
            xi = weights[:, self._harmonic_uref].ravel()
            if self.include_reference_trim:
                xi = np.concatenate((xi, np.asarray(trim)[self._active_uref]))
            return {"uref": uref, "xi": xi, "xref": xref, "x_0": x_0}

        raise RuntimeError("Could not sample a reference trajectory inside the tracking domain")

    def encode_x(self, x):
        # Width identifies encoded inputs when it differs from the physical state width.
        encoded_dim = self.x_dim - len(self.pos_indices) + len(self.angle_indices)
        if encoded_dim != self.x_dim and x.shape[-1] == encoded_dim:
            return x

        ops = torch if torch.is_tensor(x) else np
        features = []
        for i, value in enumerate(ops.moveaxis(x, -1, 0)):
            if i in self.angle_indices:
                value = (value + ops.pi) % (2 * ops.pi) - ops.pi
                features.extend((ops.cos(value), ops.sin(value)))
            elif i not in self.pos_indices:
                features.append(value)
        return ops.stack(features, axis=-1) if features else x[..., :0]

    def integrate(self, x, x_dot):
        assert x.shape[-1] == self.x_dim, "Integration requires physical coordinates x."

        # Wrap physical angles after the Euler step.
        next_x = x + self.dt * x_dot
        angles = list(self.angle_indices)
        next_x[angles] = (next_x[angles] + np.pi) % (2.0 * np.pi) - np.pi
        return next_x

    def failed(self, x):
        # Check if x is outside the tracking domain.
        return False

    def project(self, x):
        # Project x back into the tracking domain.
        return x

    def reference_trim(self, xref_0):
        # Return a reference trim that keeps the reference trajectory inside the tracking domain.
        return 0.0

    def reference_control(self, x, excitation):
        # Return a reference control that keeps the reference trajectory inside the tracking domain.
        return excitation

    def _sample_gust(self):
        gust_low, gust_high = self.gust_bounds
        self._gust = self.np_random.uniform(gust_low, gust_high)
        hold_seconds = self.np_random.uniform(0.0, 1.0)
        hold_steps = int(np.ceil(hold_seconds / self.dt))
        self._gust_steps = min(int(1.0 / self.dt), max(1, hold_steps))

    def _observe(self):
        observation = {
            "x": self.x.copy(),
            "xref": self.xref[self._step].copy(),
            "uref": self.uref[self._step].astype(np.float32),
            **{key: indices.copy() for key, indices in self._obs_indices.items()},
        }
        if self.xi.size:
            xi = self.xi
            if self._harmonic_uref.any():
                xi = np.concatenate((xi, [self._step * self.dt]))
            observation["xi"] = xi.astype(np.float32)

        start = self._step + 1
        observation["future_xrefs"] = self.xref[start:start + self.episode_steps].copy()
        return observation

    def _squared_tracking_error(self):
        error = self.x - self.xref[self._step]
        angles = list(self.angle_indices)
        error[angles] = (error[angles] + np.pi) % (2.0 * np.pi) - np.pi
        return float(np.square(error).sum())

    def _info(self):
        return {
            "tracking_error": self._tracking_error,
            "normalized_tracking_error": self._normalized_tracking_error,
        }

"""Analytical tracking environments for SB3."""

from .car import CarEnv
from .neurallander import NeuralLanderEnv
from .quadrotor import QuadrotorEnv
from .segway import SegwayEnv

ENVS = {"car": CarEnv, "segway": SegwayEnv, "quadrotor": QuadrotorEnv, "neurallander": NeuralLanderEnv}

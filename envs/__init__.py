"""Analytical tracking environments for SB3."""

from .car import CarEnv, LearnedCarEnv
from .neurallander import LearnedNeuralLanderEnv, NeuralLanderEnv
from .quadrotor import LearnedQuadrotorEnv, QuadrotorEnv
from .segway import LearnedSegwayEnv, SegwayEnv
from .tracking import TrackingEnv

ENVS = {"car": CarEnv, "segway": SegwayEnv, "quadrotor": QuadrotorEnv, "neurallander": NeuralLanderEnv}
LEARNED_ENVS = {
    "car": LearnedCarEnv,
    "segway": LearnedSegwayEnv,
    "quadrotor": LearnedQuadrotorEnv,
    "neurallander": LearnedNeuralLanderEnv,
}

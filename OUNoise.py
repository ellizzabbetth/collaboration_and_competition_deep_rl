import numpy as np


class OUNoise:
    """Ornstein-Uhlenbeck process for continuous action exploration."""

    def __init__(self, size, seed, mu=0.0, theta=0.15, sigma=0.2):
        """Initialize parameters and random number generator."""
        self.mu = np.full(size, mu, dtype=np.float64)
        self.theta = theta
        self.sigma = sigma
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Reset internal state to the mean mu."""
        self.state = self.mu.copy()

    def sample(self):
        """Update internal state and return a noise sample."""
        dx = self.theta * (self.mu - self.state) + self.sigma * self.rng.standard_normal(self.size)
        self.state = self.state + dx
        return self.state
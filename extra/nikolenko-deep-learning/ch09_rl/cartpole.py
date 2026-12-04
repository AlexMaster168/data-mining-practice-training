"""Середовище CartPole (візок з маятником) — та сама фізика, що в OpenAI Gym / Gymnasium (Barto, Sutton, Anderson, 1983),
реалізоване на NumPy, щоб не тягнути залежність. Епізод — до 500 кроків, нагорода +1 за кожен крок."""
import math

import numpy as np


class CartPole:
    g, mc, mp, l, F, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    x_lim, th_lim, max_steps = 2.4, 12 * 2 * math.pi / 360, 500

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.s = self.rng.uniform(-0.05, 0.05, 4)
        self.t = 0
        return self.s.astype(np.float32)

    def step(self, a):
        x, xd, th, thd = self.s
        f = self.F if a == 1 else -self.F
        ct, st = math.cos(th), math.sin(th)
        mtot, pml = self.mc + self.mp, self.mp * self.l
        tmp = (f + pml * thd ** 2 * st) / mtot
        thacc = (self.g * st - ct * tmp) / (self.l * (4 / 3 - self.mp * ct ** 2 / mtot))
        xacc = tmp - pml * thacc * ct / mtot
        x, xd = x + self.tau * xd, xd + self.tau * xacc
        th, thd = th + self.tau * thd, thd + self.tau * thacc
        self.s = np.array([x, xd, th, thd])
        self.t += 1
        fail = abs(x) > self.x_lim or abs(th) > self.th_lim
        return self.s.astype(np.float32), 1.0, fail, self.t >= self.max_steps

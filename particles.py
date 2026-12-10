"""
particles.py  -  particle system (explosions, engine flames, smoke, sparks)

All particles live in numpy arrays so thousands can be updated fast.
Each particle fades from a start colour/size to an end colour/size.
"""
import numpy as np

F32 = np.float32


class Particles:
    def __init__(self):
        self.pos = np.zeros((0, 3), F32)
        self.vel = np.zeros((0, 3), F32)
        self.life = np.zeros(0, F32)
        self.max_life = np.zeros(0, F32)
        self.c0 = np.zeros((0, 4), F32)
        self.c1 = np.zeros((0, 4), F32)
        self.s0 = np.zeros(0, F32)
        self.s1 = np.zeros(0, F32)
        self.grav = np.zeros(0, F32)
        self.drag = np.zeros(0, F32)
        self.additive = np.zeros(0, bool)
        self.bounce = np.zeros(0, bool)
        self.limit = 12000

    def emit(self, n, pos, *, speed=(0, 1), up=0.0, base_vel=(0, 0, 0), spread=0.0,
             life=(0.5, 1.0), c0=(1, 1, 1, 1), c1=(1, 1, 1, 0), size=(1, 1),
             gravity=0.0, drag=0.0, additive=False, bounce=False, direction=None, cone=1.0):
        if n <= 0 or len(self.life) > self.limit:
            return
        rng = np.random
        if direction is None:
            d = rng.normal(size=(n, 3))
        else:  # spray mostly along one direction
            d = np.asarray(direction, F32)[None, :] + rng.normal(size=(n, 3)) * cone
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        v = d * rng.uniform(speed[0], speed[1], (n, 1)) + np.asarray(base_vel, F32)
        v[:, 1] += up
        p = np.asarray(pos, F32)[None, :] + rng.normal(size=(n, 3)) * spread
        lf = rng.uniform(life[0], life[1], n)

        self.pos = np.concatenate([self.pos, p.astype(F32)])
        self.vel = np.concatenate([self.vel, v.astype(F32)])
        self.life = np.concatenate([self.life, lf.astype(F32)])
        self.max_life = np.concatenate([self.max_life, lf.astype(F32)])
        self.c0 = np.concatenate([self.c0, np.tile(np.asarray(c0, F32), (n, 1))])
        self.c1 = np.concatenate([self.c1, np.tile(np.asarray(c1, F32), (n, 1))])
        self.s0 = np.concatenate([self.s0, np.full(n, size[0], F32)])
        self.s1 = np.concatenate([self.s1, np.full(n, size[1], F32)])
        self.grav = np.concatenate([self.grav, np.full(n, gravity, F32)])
        self.drag = np.concatenate([self.drag, np.full(n, drag, F32)])
        self.additive = np.concatenate([self.additive, np.full(n, additive)])
        self.bounce = np.concatenate([self.bounce, np.full(n, bounce)])

    def update(self, dt):
        if len(self.life) == 0:
            return
        self.vel[:, 1] -= self.grav * dt
        self.vel *= (1 - np.clip(self.drag * dt, 0, 1))[:, None]
        self.pos += self.vel * dt
        self.life -= dt

        keep = self.life > 0
        if not keep.all():
            for name in ("pos", "vel", "life", "max_life", "c0", "c1", "s0", "s1",
                         "grav", "drag", "additive", "bounce"):
                setattr(self, name, getattr(self, name)[keep])

    def vertex_data(self, additive):
        """Returns (k, 8) float array: position(3) colour(4) size(1)."""
        m = self.additive == additive
        if not m.any():
            return np.zeros((0, 8), F32)
        t = (1 - self.life[m] / self.max_life[m])[:, None]
        col = self.c0[m] * (1 - t) + self.c1[m] * t
        size = self.s0[m] * (1 - t[:, 0]) + self.s1[m] * t[:, 0]
        return np.concatenate([self.pos[m], col, size[:, None]], axis=1).astype(F32)

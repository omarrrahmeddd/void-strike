"""
game.py  -  GAME LOGIC for Void Strike (no OpenGL here)

  Ship      6-DOF flight (pitch / yaw / roll), boost, lasers with heat,
            lock-on homing missiles, shield + hull
  Asteroids a big field stored in numpy arrays (drawn with instancing),
            they spin, drift, take damage and SPLIT into smaller rocks
  Bot       a simple AI pilot so you can practise alone (key B)
"""
import math
import random
import numpy as np

from mathutil import (normalize, rot3, orthonormalize, model_from_rot,
                      rotation_between, axis_angle_matrices)
from particles import Particles

F32 = np.float32

# ------------------------------------------------------------------
KILLS_TO_WIN = 5
ARENA_R = 450.0
SPAWN_R = 160.0           # respawn this far from the centre (well inside the zone)
SHIP_R = 4.5

CRUISE, BOOST_SPEED = 55.0, 110.0
PITCH_RATE, YAW_RATE, ROLL_RATE = 1.6, 1.15, 2.6

LASER_SPEED, LASER_LIFE, LASER_DMG = 420.0, 1.1, 6.0
FIRE_INTERVAL, HEAT_PER_SHOT, COOL_RATE = 0.09, 6.0, 32.0

MISSILE_SPEED, MISSILE_TURN, MISSILE_LIFE, MISSILE_DMG = 150.0, 2.1, 7.0, 38.0
MAX_MISSILES, MISSILE_RELOAD = 3, 7.0
LOCK_TIME, LOCK_ANGLE, LOCK_RANGE = 1.0, 0.30, 420.0

MAX_HULL, MAX_SHIELD = 100.0, 60.0
SHIELD_REGEN, SHIELD_DELAY = 14.0, 3.0
RESPAWN_TIME, INVULN_TIME = 3.0, 2.5

BLUE = (0.25, 0.60, 1.00)
ORANGE = (1.00, 0.45, 0.12)


# ==================================================================
class Laser:
    __slots__ = ("pos", "vel", "owner", "life")

    def __init__(self, pos, vel, owner):
        self.pos, self.vel, self.owner, self.life = pos, vel, owner, LASER_LIFE


class Missile:
    def __init__(self, pos, d, owner, target):
        self.pos = pos.astype(F32)
        self.dir = normalize(d)
        self.owner = owner
        self.target = target
        self.life = MISSILE_LIFE
        self.speed = 60.0


class Light:
    """Short-lived point light (explosions, hits)."""
    __slots__ = ("pos", "col", "rad", "life", "max_life")

    def __init__(self, pos, col, rad, life):
        self.pos, self.col, self.rad, self.life, self.max_life = pos, np.asarray(col, F32), rad, life, life


# ==================================================================
class Ship:
    def __init__(self, name, color, team):
        self.name, self.color, self.team = name, color, team
        self.kills = 0
        self.bot = False
        self.alive = True
        self.reset(np.zeros(3, F32), np.identity(3, F32))

    def reset(self, pos, R):
        self.pos = np.asarray(pos, F32)
        self.R = np.asarray(R, F32)            # columns: left, up, forward
        self.vel = self.forward * CRUISE
        self.speed = CRUISE
        self.ang = np.zeros(3, F32)            # pitch, yaw, roll rates
        self.bank = 0.0
        self.hull, self.shield = MAX_HULL, MAX_SHIELD
        self.since_hit = 99.0
        self.heat, self.overheated = 0.0, False
        self.energy = 100.0
        self.missiles, self.missile_timer = MAX_MISSILES, 0.0
        self.lock_t, self.locked = 0.0, False
        self.fire_cd, self.gun = 0.0, 0
        self.alive = True
        self.respawn = 0.0
        self.invuln = INVULN_TIME
        self.hit_flash = self.shield_flash = self.shake = 0.0
        self.crash_cd = 0.0
        self.oob = 0.0
        self.prev_missile = False
        self.boosting = False
        self.missile_warning = False

    # axes of the ship in world space
    @property
    def forward(self):
        return self.R[:, 2]

    @property
    def up(self):
        return self.R[:, 1]

    @property
    def left(self):
        return self.R[:, 0]

    def model(self):
        """Model matrix = rotation (+ visual banking) and position."""
        return model_from_rot(self.R @ rot3('z', self.bank), self.pos)

    def local(self, p):
        """World point -> ship-local coordinates (x=left, y=up, z=forward)."""
        return self.R.T @ (np.asarray(p, F32) - self.pos)


# ==================================================================
class Game:
    def __init__(self, ship_guns):
        self.guns = [np.array(g, F32) for g in ship_guns]
        self.ships = [Ship("BLUE", BLUE, 0), Ship("ORANGE", ORANGE, 1)]
        self.paused = False
        self.show_help = True
        self.time = 0.0
        self.particle_factory = Particles     # the network host swaps in a recording version
        self.asteroids_changed = True
        self.new_match()

    # ============================ setup ============================
    def new_match(self):
        self.particles = self.particle_factory()
        self.lasers, self.missiles, self.lights = [], [], []
        self.asteroids_changed = True
        self.feed = []
        self.state, self.state_time = "countdown", 5.0
        self.winner = None
        spawns = [np.array([0, 0, -200], F32), np.array([0, 0, 200], F32)]
        for s, p in zip(self.ships, spawns):
            s.kills = 0
            s.reset(p, self._facing(-p))
            s.invuln = 0.0                       # no spawn shield at match start
        self._make_asteroids(spawns)

    @staticmethod
    def _facing(direction):
        f = normalize(direction)
        upv = np.array([0, 1, 0], F32)
        if abs(f @ upv) > 0.95:
            upv = np.array([1, 0, 0], F32)
        left = normalize(np.cross(upv, f))
        up = np.cross(f, left)
        return np.stack([left, up, f], axis=1).astype(F32)

    def _make_asteroids(self, keep_clear):
        rng = np.random.default_rng(random.randint(0, 99999))
        pos, rad = [], []
        tries = 0
        while len(pos) < 170 and tries < 6000:
            tries += 1
            u = rng.random()
            r = rng.uniform(3, 8) if u < 0.6 else rng.uniform(8, 16) if u < 0.9 else rng.uniform(16, 30)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            p = d * (rng.random() ** (1 / 3)) * (ARENA_R - 40)
            p[1] *= 0.6                                        # flatter field
            if any(np.linalg.norm(p - c) < 60 for c in keep_clear):
                continue
            if any(np.linalg.norm(p - q) < r + rq + 6 for q, rq in zip(pos, rad)):
                continue
            pos.append(p)
            rad.append(r)
        n = len(pos)
        self.ast_pos = np.array(pos, F32)
        self.ast_rad = np.array(rad, F32)
        self.ast_vel = rng.normal(size=(n, 3)).astype(F32) * 1.5
        ax = rng.normal(size=(n, 3))
        self.ast_axis = (ax / np.linalg.norm(ax, axis=1, keepdims=True)).astype(F32)
        self.ast_angle = rng.uniform(0, 6.28, n).astype(F32)
        self.ast_spin = rng.uniform(0.05, 0.45, n).astype(F32) * rng.choice([-1, 1], n)
        self.ast_hp = (self.ast_rad * 3).astype(F32)
        self.ast_var = rng.integers(0, 3, n)

    def _add_asteroids(self, pos, rad, vel):
        self.asteroids_changed = True
        n = len(rad)
        rng = np.random.default_rng()
        ax = rng.normal(size=(n, 3))
        self.ast_pos = np.concatenate([self.ast_pos, np.asarray(pos, F32)])
        self.ast_rad = np.concatenate([self.ast_rad, np.asarray(rad, F32)])
        self.ast_vel = np.concatenate([self.ast_vel, np.asarray(vel, F32)])
        self.ast_axis = np.concatenate([self.ast_axis, (ax / np.linalg.norm(ax, axis=1, keepdims=True)).astype(F32)])
        self.ast_angle = np.concatenate([self.ast_angle, rng.uniform(0, 6.28, n).astype(F32)])
        self.ast_spin = np.concatenate([self.ast_spin, rng.uniform(0.3, 1.2, n).astype(F32)])
        self.ast_hp = np.concatenate([self.ast_hp, np.asarray(rad, F32) * 3])
        self.ast_var = np.concatenate([self.ast_var, rng.integers(0, 3, n)])

    def _remove_asteroid(self, i):
        self.asteroids_changed = True
        keep = np.ones(len(self.ast_rad), bool)
        keep[i] = False
        for name in ("ast_pos", "ast_rad", "ast_vel", "ast_axis", "ast_angle", "ast_spin", "ast_hp", "ast_var"):
            setattr(self, name, getattr(self, name)[keep])

    def asteroid_matrices(self):
        """(N,4,4) model matrices for GPU instancing: rotate + scale + move."""
        R = axis_angle_matrices(self.ast_axis, self.ast_angle) * self.ast_rad[:, None, None]
        M = np.zeros((len(self.ast_rad), 4, 4), F32)
        M[:, :3, :3] = R
        M[:, :3, 3] = self.ast_pos
        M[:, 3, 3] = 1
        return M

    # ============================ update ============================
    def update(self, dt, inputs):
        self.time += dt
        if self.paused:
            return
        if self.state == "countdown":
            self.state_time -= dt
            if self.state_time <= 0:
                self.state, self.show_help = "play", False
        elif self.state == "play":
            self.state_time -= dt
        else:
            self.state_time += dt

        for i, s in enumerate(self.ships):
            enemy = self.ships[1 - i]
            if self.state != "play":
                inp = {}
            elif s.bot:
                inp = self.bot_input(s, enemy)
            else:
                inp = inputs[i]
            self._update_ship(s, enemy, inp, dt)

        self._update_asteroids(dt)
        if self.state == "play":
            self._update_lasers(dt)
            self._update_missiles(dt)
            self._collisions(dt)

        self.particles.update(dt)
        for L in self.lights:
            L.life -= dt
        self.lights = [L for L in self.lights if L.life > 0]
        self.feed = [(m, c, a - dt) for m, c, a in self.feed if a - dt > 0]

    # ---------------------------------------------------------------
    def _update_ship(self, s, enemy, inp, dt):
        s.hit_flash = max(0.0, s.hit_flash - dt * 2.5)
        s.shield_flash = max(0.0, s.shield_flash - dt * 2.0)
        s.shake = max(0.0, s.shake - dt * 2.5)
        s.crash_cd = max(0.0, s.crash_cd - dt)

        if not s.alive:
            s.respawn -= dt
            if s.respawn <= 0 and self.state == "play":
                self._respawn(s, enemy)
            return

        g = lambda k: float(inp.get(k, 0.0))
        s.invuln = max(0.0, s.invuln - dt)

        # ---- rotation: smooth angular velocity, then rotate in LOCAL space ----
        target = np.array([g("pitch") * PITCH_RATE, g("yaw") * YAW_RATE, g("roll") * ROLL_RATE], F32)
        s.ang += (target - s.ang) * (1 - math.exp(-7 * dt))
        s.R = s.R @ rot3('x', -s.ang[0] * dt) @ rot3('y', s.ang[1] * dt) @ rot3('z', s.ang[2] * dt)
        s.R = orthonormalize(s.R)
        s.bank += (-s.ang[1] * 0.45 - s.bank) * (1 - math.exp(-5 * dt))

        # ---- speed + boost ----
        s.boosting = g("boost") > 0.5 and s.energy > 1
        if s.boosting:
            s.energy = max(0.0, s.energy - 32 * dt)
        else:
            s.energy = min(100.0, s.energy + 14 * dt)
        tgt = BOOST_SPEED if s.boosting else CRUISE
        s.speed += (tgt - s.speed) * (1 - math.exp(-2.2 * dt))
        s.vel += (s.forward * s.speed - s.vel) * (1 - math.exp(-4 * dt))   # slight drift
        s.pos = s.pos + s.vel * dt

        # ---- engine flames ----
        if self.state == "play" or self.state == "countdown":
            for nz in ((1.1, 0, -4.4), (-1.1, 0, -4.4)):
                p = s.pos + s.R @ np.array(nz, F32)
                hot = 1.6 if s.boosting else 1.0
                self.particles.emit(1, p, speed=(4, 10), direction=-s.forward, cone=0.15,
                                    base_vel=s.vel * 0.6, life=(0.06, 0.16 * hot),
                                    c0=(s.color[0] * 2 * hot, s.color[1] * 2 * hot, s.color[2] * 2 * hot + 0.5, 0.8),
                                    c1=(1, 0.3, 0.1, 0), size=(0.9 * hot, 0.2), additive=True)

        # ---- weapons ----
        s.heat = max(0.0, s.heat - COOL_RATE * dt)
        if s.overheated and s.heat < 35:
            s.overheated = False
        s.fire_cd -= dt
        if g("fire") > 0.5 and s.fire_cd <= 0 and not s.overheated and self.state == "play":
            self.fire_laser(s, enemy)
            s.fire_cd = FIRE_INTERVAL
        if s.missiles < MAX_MISSILES:
            s.missile_timer += dt
            if s.missile_timer >= MISSILE_RELOAD:
                s.missiles += 1
                s.missile_timer = 0.0
        pressed = g("missile") > 0.5
        if pressed and not s.prev_missile and s.missiles > 0 and self.state == "play":
            self.fire_missile(s, enemy)
        s.prev_missile = pressed

        # ---- lock-on ----
        to_e = enemy.pos - s.pos
        dist = float(np.linalg.norm(to_e))
        ang = math.acos(float(np.clip((to_e / max(dist, 1e-3)) @ s.forward, -1, 1)))
        if enemy.alive and ang < LOCK_ANGLE and dist < LOCK_RANGE:
            s.lock_t = min(LOCK_TIME, s.lock_t + dt)
        else:
            s.lock_t = max(0.0, s.lock_t - 2 * dt)
        s.locked = s.lock_t >= LOCK_TIME

        # ---- shield regeneration ----
        s.since_hit += dt
        if s.since_hit > SHIELD_DELAY:
            s.shield = min(MAX_SHIELD, s.shield + SHIELD_REGEN * dt)

        # ---- arena boundary ----
        if np.linalg.norm(s.pos) > ARENA_R:
            s.oob += dt
            if s.oob > 4:
                self.damage(s, 15 * dt, None, quiet=True)
        else:
            s.oob = 0.0
        s.missile_warning = any(m.target is s for m in self.missiles)

    def _respawn(self, s, enemy):
        best, best_d = None, -1
        for _ in range(40):
            d = normalize(np.random.normal(size=3))
            d[1] *= 0.4
            p = normalize(d) * SPAWN_R
            if len(self.ast_rad) and np.min(np.linalg.norm(self.ast_pos - p, axis=1) - self.ast_rad) < 25:
                continue
            dd = float(np.linalg.norm(p - enemy.pos))
            if dd > best_d:
                best, best_d = p, dd
        if best is None:
            best = np.array([0, 0, SPAWN_R], F32)
        s.reset(best.astype(F32), self._facing(-best))

    # ============================ weapons ============================
    def lead_point(self, shooter, target, speed):
        """Where to aim so a projectile meets a moving target."""
        d = float(np.linalg.norm(target.pos - shooter.pos))
        t = d / speed
        return target.pos + (target.vel - shooter.vel * 0.0) * t

    def fire_laser(self, s, enemy):
        gun = s.pos + s.R @ self.guns[s.gun]
        s.gun = 1 - s.gun
        aim = s.pos + s.forward * 220.0                       # guns converge
        if enemy.alive:                                       # gentle aim assist
            lead = self.lead_point(s, enemy, LASER_SPEED)
            to = lead - s.pos
            dist = float(np.linalg.norm(to))
            if dist < 650 and (to / dist) @ s.forward > math.cos(0.12):
                aim = lead
        d = normalize(aim - gun)
        self.lasers.append(Laser(gun.astype(F32), (d * LASER_SPEED + s.vel).astype(F32), s))
        s.heat += HEAT_PER_SHOT
        if s.heat >= 100:
            s.heat, s.overheated = 100.0, True
        c = s.color
        self.particles.emit(4, gun, speed=(5, 20), direction=d, cone=0.3, base_vel=s.vel, life=(0.04, 0.09),
                            c0=(c[0] * 6, c[1] * 6, c[2] * 6, 1), c1=(c[0], c[1], c[2], 0), size=(1.6, 0.4), additive=True)
        self.lights.append(Light(gun.copy(), np.array(c) * 3, 18, 0.06))

    def fire_missile(self, s, enemy):
        s.missiles -= 1
        target = enemy if s.locked and enemy.alive else None
        p = s.pos + s.R @ np.array([0, -1.2, 0.5], F32)
        m = Missile(p, s.forward, s, target)
        m.speed = s.speed
        self.missiles.append(m)
        self.feed.append((f"{s.name} MISSILE {'LOCKED' if target else 'DUMBFIRE'}", s.color, 1.5))

    def _update_lasers(self, dt):
        keep = []
        for L in self.lasers:
            p0 = L.pos
            step = L.vel * dt
            hit_t, hit_obj = 2.0, None
            # ---- vs ships: segment-sphere test ----
            for s in self.ships:
                if s is L.owner or not s.alive:
                    continue
                t = self._seg_sphere(p0, step, s.pos, SHIP_R + 0.5)
                if t is not None and t < hit_t:
                    hit_t, hit_obj = t, s
            # ---- vs asteroids (vectorised over all rocks) ----
            if len(self.ast_rad):
                rel = self.ast_pos - p0
                ss = float(step @ step)
                t = np.clip(rel @ step / ss, 0, 1)
                closest = p0 + t[:, None] * step
                d2 = np.sum((self.ast_pos - closest) ** 2, axis=1)
                hits = np.where(d2 < (self.ast_rad * 0.85) ** 2)[0]
                if len(hits):
                    k = hits[np.argmin(t[hits])]
                    if t[k] < hit_t:
                        hit_t, hit_obj = float(t[k]), int(k)
            if hit_obj is None:
                L.pos = p0 + step
                L.life -= dt
                if L.life > 0:
                    keep.append(L)
                continue
            hp = p0 + step * hit_t
            c = L.owner.color
            self.particles.emit(14, hp, speed=(5, 30), life=(0.1, 0.35), c0=(c[0] * 5, c[1] * 5, c[2] * 5, 1),
                                c1=(1, 0.5, 0.2, 0), size=(0.9, 0.2), additive=True)
            self.lights.append(Light(hp, np.array(c) * 4, 25, 0.12))
            if isinstance(hit_obj, Ship):
                self.damage(hit_obj, LASER_DMG, L.owner)
            else:
                self._hit_asteroid(hit_obj, LASER_DMG, hp)
        self.lasers = keep

    @staticmethod
    def _seg_sphere(p0, d, c, r):
        m = p0 - c
        a = float(d @ d)
        b = float(m @ d)
        cc = float(m @ m) - r * r
        if cc < 0:
            return 0.0
        disc = b * b - a * cc
        if disc < 0 or b > 0:
            return None
        t = (-b - math.sqrt(disc)) / a
        return t if 0 <= t <= 1 else None

    def _update_missiles(self, dt):
        keep = []
        for m in self.missiles:
            m.life -= dt
            m.speed = min(MISSILE_SPEED, m.speed + 120 * dt)
            tgt = m.target
            if tgt is not None and tgt.alive:
                dist = float(np.linalg.norm(tgt.pos - m.pos))
                lead = tgt.pos + tgt.vel * (dist / MISSILE_SPEED) * 0.5
                m.dir = rotation_between(m.dir, lead - m.pos, MISSILE_TURN * dt)
            elif tgt is not None:
                m.target = None
            m.pos = m.pos + m.dir * m.speed * dt
            self.particles.emit(1, m.pos - m.dir * 1.2, speed=(0, 2), life=(0.5, 1.0),
                                c0=(0.6, 0.6, 0.65, 0.3), c1=(0.4, 0.4, 0.45, 0), size=(0.8, 2.5), drag=1.0)
            self.particles.emit(2, m.pos - m.dir * 1.2, speed=(2, 6), direction=-m.dir, cone=0.2, life=(0.05, 0.12),
                                c0=(6, 3, 1, 1), c1=(2, 0.5, 0.1, 0), size=(1.6, 0.4), additive=True)
            boom = m.life <= 0
            for s in self.ships:
                if s.alive and s is not m.owner and np.linalg.norm(s.pos - m.pos) < SHIP_R + 2.5:
                    boom = True
            if len(self.ast_rad):
                d = np.linalg.norm(self.ast_pos - m.pos, axis=1) - self.ast_rad * 0.85
                k = int(np.argmin(d))
                if d[k] < 0.5:
                    boom = True
                    self._hit_asteroid(k, 30, m.pos)
            if boom:
                self.explode(m.pos, 1.0, m.owner, splash=MISSILE_DMG)
            else:
                keep.append(m)
        self.missiles = keep

    def _hit_asteroid(self, k, dmg, at):
        if k >= len(self.ast_hp):
            return
        self.ast_hp[k] -= dmg
        self.particles.emit(6, at, speed=(3, 12), life=(0.4, 1.0), c0=(0.45, 0.4, 0.35, 0.9),
                            c1=(0.3, 0.28, 0.25, 0), size=(1.0, 2.5), drag=1.5)
        if self.ast_hp[k] <= 0:
            p, r, v = self.ast_pos[k].copy(), float(self.ast_rad[k]), self.ast_vel[k].copy()
            self._remove_asteroid(k)
            self.explode(p, 0.6 + r / 15, None, splash=0, rock=True)
            if r > 6 and len(self.ast_rad) < 260:              # SPLIT into smaller rocks
                parts = random.randint(2, 3)
                nr = r * 0.55
                dirs = [normalize(np.random.normal(size=3)) for _ in range(parts)]
                self._add_asteroids([p + d * nr for d in dirs], [nr] * parts, [v + d * 8 for d in dirs])

    def explode(self, pos, size, owner, splash=0.0, rock=False):
        P = self.particles
        P.emit(int(45 * size), pos, speed=(5, 35 * size), life=(0.2, 0.6), drag=2.5,
               c0=(4.5, 2.4, 0.9, 0.8), c1=(1.5, 0.25, 0.05, 0), size=(2.5 * size, 6 * size), additive=True)
        P.emit(int(50 * size), pos, speed=(30, 90), life=(0.3, 1.0), drag=0.6,
               c0=(6, 4.5, 2, 1), c1=(3, 1, 0.2, 0), size=(0.6, 0.2), additive=True)
        P.emit(int(30 * size), pos, speed=(3, 15 * size), life=(1.5, 3.5), drag=1.2,
               c0=(0.25, 0.22, 0.22, 0.6) if not rock else (0.4, 0.36, 0.3, 0.8),
               c1=(0.1, 0.1, 0.1, 0), size=(5 * size, 16 * size))
        self.lights.append(Light(np.asarray(pos, F32).copy(), np.array([5, 2.6, 1.0]) * min(size, 1.4), 60 * size, 0.6))
        for s in self.ships:
            d = float(np.linalg.norm(s.pos - pos))
            if splash and s.alive and d < 14:
                self.damage(s, splash * (1 - d / 14) + (splash * 0.3 if d < 7 else 0), owner)
            s.shake = max(s.shake, min(1.2, 40 * size / (d + 10)))

    def damage(self, s, amount, attacker, quiet=False):
        if not s.alive or s.invuln > 0 or self.state != "play":
            return
        s.since_hit = 0.0
        if s.shield > 0:
            absorbed = min(s.shield, amount)
            s.shield -= absorbed
            amount -= absorbed
            s.shield_flash = 1.0
        if amount > 0:
            s.hull -= amount
            if not quiet:
                s.hit_flash = min(1.0, s.hit_flash + 0.5)
        if s.hull <= 0:
            s.hull = 0
            s.alive = False
            s.respawn = RESPAWN_TIME
            other = self.ships[1 - s.team]
            other.kills += 1
            how = "DESTROYED" if attacker is other else "TOOK DOWN"
            self.feed.append((f"{other.name} {how} {s.name}", other.color, 3.0))
            self.explode(s.pos, 2.2, None)
            self.particles.emit(60, s.pos, speed=(10, 40), life=(1.0, 2.5), drag=0.4,
                                c0=(0.6, 0.6, 0.65, 1), c1=(0.2, 0.2, 0.2, 0), size=(1.0, 0.6))
            for m in self.missiles:
                if m.target is s:
                    m.target = None
            if other.kills >= KILLS_TO_WIN:
                self.state, self.state_time, self.winner = "over", 0.0, other

    # ============================ asteroids ============================
    def _update_asteroids(self, dt):
        if not len(self.ast_rad):
            return
        self.ast_pos += self.ast_vel * dt
        self.ast_angle += self.ast_spin * dt
        far = np.linalg.norm(self.ast_pos, axis=1) > ARENA_R + 30
        if far.any():                                         # drift back inside
            self.ast_vel[far] = -self.ast_pos[far] / np.linalg.norm(self.ast_pos[far], axis=1, keepdims=True) * 2

    def _collisions(self, dt):
        for s in self.ships:
            if not s.alive or not len(self.ast_rad):
                continue
            d = np.linalg.norm(self.ast_pos - s.pos, axis=1)
            pen = self.ast_rad * 0.88 + SHIP_R - d
            k = int(np.argmax(pen))
            if pen[k] > 0:
                n = normalize(s.pos - self.ast_pos[k])
                s.pos = s.pos + n * pen[k]
                vn = float(s.vel @ n)
                if vn < 0:
                    s.vel = s.vel - n * vn * 1.6
                if s.crash_cd <= 0:
                    s.crash_cd = 0.6
                    self.damage(s, 10 + abs(vn) * 0.25, None)
                    s.shake = 1.0
                    self.particles.emit(25, s.pos - n * SHIP_R, speed=(5, 25), life=(0.2, 0.6),
                                        c0=(6, 4, 2, 1), c1=(1, 0.3, 0, 0), size=(0.8, 0.2), additive=True)
        a, b = self.ships
        if a.alive and b.alive:
            d = b.pos - a.pos
            dist = float(np.linalg.norm(d))
            if dist < SHIP_R * 2:
                n = d / max(dist, 1e-3)
                a.pos -= n * (SHIP_R * 2 - dist) / 2
                b.pos += n * (SHIP_R * 2 - dist) / 2
                a.vel, b.vel = a.vel - n * 30, b.vel + n * 30
                if a.crash_cd <= 0:
                    a.crash_cd = b.crash_cd = 0.8
                    self.damage(a, 15, None)
                    self.damage(b, 15, None)

    # ============================ AI BOT ============================
    def bot_input(self, s, enemy):
        """Steer toward the enemy's predicted position, dodge rocks, shoot."""
        t = self.time
        if enemy.alive:
            target = self.lead_point(s, enemy, LASER_SPEED)
            target = target + np.array([math.sin(t * 0.7) * 11, math.cos(t * 0.9) * 9, 0], F32)  # imperfect aim
        else:
            target = np.array([math.sin(t * 0.2) * 150, 0, math.cos(t * 0.2) * 150], F32)
        if np.linalg.norm(s.pos) > ARENA_R * 0.85:
            target = np.zeros(3, F32)
        loc = s.local(target)
        dist = float(np.linalg.norm(loc)) + 1e-3
        yaw = float(np.clip(loc[0] / dist * 5, -1, 1))
        pitch = float(np.clip(loc[1] / dist * 5, -1, 1))
        if loc[2] < 0:                                    # target behind: hard turn
            yaw = 1.0 if loc[0] >= 0 else -1.0
        roll = float(np.clip(-s.left[1] * 2, -1, 1)) * 0.5   # stay roughly level

        # avoid asteroids straight ahead
        if len(self.ast_rad):
            rel = (self.ast_pos - s.pos) @ s.R               # local coords of all rocks
            ahead = (rel[:, 2] > 0) & (rel[:, 2] < 70) & \
                    (np.hypot(rel[:, 0], rel[:, 1]) < self.ast_rad + 10)
            if ahead.any():
                k = np.where(ahead)[0][np.argmin(rel[ahead, 2])]
                pitch = -1.0 if rel[k, 1] > 0 else 1.0
                yaw = -1.0 if rel[k, 0] > 0 else 1.0

        aim_dot = float(normalize(target - s.pos) @ s.forward)
        fire = enemy.alive and aim_dot > math.cos(0.09) and dist < 500 and (t * 3) % 2 < 1.5
        missile = s.locked and random.random() < 0.01
        return {"pitch": pitch, "yaw": yaw, "roll": roll, "boost": float(dist > 260 and s.energy > 40),
                "fire": float(fire), "missile": float(missile)}

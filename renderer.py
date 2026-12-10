"""
renderer.py  -  all DRAWING for Void Strike (modern OpenGL 3.3)

Each frame, for every player view (split-screen = 2 viewports):
    1. cubemap skybox + sun + stars        (always behind everything)
    2. solid objects with lighting:
         planet -> asteroids (GPU INSTANCING) -> ships (NORMAL MAPPING)
         -> engine glow -> missiles -> lasers (instancing)
    3. particles (smoke = alpha blending, fire = additive blending)
Then the HUD is drawn on top in 2D (bars, radar, target box, text).
"""
import ctypes
import math
import numpy as np
from OpenGL.GL import *

import meshes
import procgen
from font import text_quads, text_width
from mathutil import (perspective, ortho, look_at, translate, scale, rotate_x, rotate_z,
                      normalize, identity, from_basis, F32)
from shaders import (Program, SCENE_VS, SCENE_FS, SKY_VS, SKY_FS, STAR_VS, PARTICLE_VS,
                     POINT_FS, HUD_VS, HUD_FS)
from game import (CRUISE, BOOST_SPEED, MAX_HULL, MAX_SHIELD, MAX_MISSILES, LOCK_TIME,
                  KILLS_TO_WIN, ARENA_R, LASER_SPEED)

SUN_DIR = normalize((0.80, 0.35, 0.30))
SUN_COL = np.array([1.6, 1.45, 1.3], F32)
PLANET_POS = normalize((-0.45, 0.12, 0.88)) * 3000
PLANET_R = 900.0


class DynamicBuffer:
    def __init__(self, layout):
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        stride = sum(layout) * 4
        off = 0
        for loc, size in enumerate(layout):
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(off * 4))
            off += size
        glBindVertexArray(0)
        self.count = 0

    def upload(self, data):
        data = np.ascontiguousarray(data, F32)
        self.count = len(data)
        if self.count:
            glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
            glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STREAM_DRAW)

    def draw(self, mode):
        if self.count:
            glBindVertexArray(self.vao)
            glDrawArrays(mode, 0, self.count)


class Renderer:
    def __init__(self, game, ship_meshes):
        self.game = game
        # ---------- shaders ----------
        self.scene = Program(SCENE_VS, SCENE_FS)
        self.sky = Program(SKY_VS, SKY_FS)
        self.stars = Program(STAR_VS, POINT_FS)
        self.part = Program(PARTICLE_VS, POINT_FS)
        self.hud = Program(HUD_VS, HUD_FS)
        self.scene.use()
        self.scene.i("u_albedo", 0)
        self.scene.i("u_normal", 1)

        # ---------- meshes ----------
        self.ship_meshes = ship_meshes
        self.asteroid_meshes = [meshes.Mesh(*procgen.asteroid_mesh(s), instanced=True) for s in (11, 22, 33)]
        self.laser_mesh = meshes.Mesh(*meshes.box(1, 1, 1), instanced=True)
        self.missile_mesh = meshes.Mesh(*procgen.missile_mesh())
        self.planet = meshes.Mesh(*meshes.uv_sphere(1.0, 48, 96))
        P, Fc = meshes.icosphere(3)
        self.sphere = meshes.Mesh(*meshes.from_positions(P, Fc))
        self.cube = meshes.Mesh(*meshes.box(2, 2, 2))

        # ---------- textures ----------
        self.t_rock = procgen.upload_2d(procgen.rock_texture())
        alb, nrm = procgen.hull_textures()
        self.t_hull, self.t_hull_n = procgen.upload_2d(alb), procgen.upload_2d(nrm)
        self.t_planet = procgen.upload_2d(procgen.planet_texture(), wrap=GL_CLAMP_TO_EDGE)
        self.t_white = procgen.upload_2d(np.full((2, 2, 3), 255, np.uint8))
        self.t_flat = procgen.upload_2d(np.tile(np.array([128, 128, 255], np.uint8), (2, 2, 1)))
        self.cubemap = procgen.nebula_cubemap()

        # ---------- dynamic buffers ----------
        self.star_buf = DynamicBuffer([3, 4, 1])
        self.star_buf.upload(procgen.star_points())
        self.part_buf = DynamicBuffer([3, 4, 1])
        self.hud_buf = DynamicBuffer([2, 4])

        self.eyes, self.ups = [None, None], [None, None]
        self.views = [None, None]
        self.drawn = []
        self.show_help = True          # help panel is local to each PC
        self.net_label = "SPLIT-SCREEN"
        self.fps = 60.0

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_PROGRAM_POINT_SIZE)
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)

    # ==============================================================
    #  helpers
    # ==============================================================
    def bind(self, albedo, normal=None):
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, albedo)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, normal or self.t_flat)
        glActiveTexture(GL_TEXTURE0)

    def material(self, mode=0, color=(1, 1, 1), emissive=0.0, spec=0.3, shin=32.0):
        p = self.scene
        p.i("u_mode", mode)
        p.vec3("u_color", color)
        p.f("u_emissive", emissive)
        p.f("u_spec", spec)
        p.f("u_shininess", shin)

    def draw_model(self, mesh, model):
        self.scene.i("u_instanced", 0)
        self.scene.mat4("u_model", model)
        mesh.draw()

    def draw_instances(self, mesh, mats):
        self.scene.i("u_instanced", 1)
        mesh.draw_instanced(mats)

    # ==============================================================
    #  camera
    # ==============================================================
    def camera(self, i, s, aspect, dt):
        g = self.game
        want_eye = s.pos - s.forward * 16 + s.up * 5
        if self.eyes[i] is None or np.linalg.norm(self.eyes[i] - want_eye) > 80:
            self.eyes[i], self.ups[i] = want_eye.copy(), s.up.copy()
        if s.alive:
            k = 1 - math.exp(-10 * dt)
            self.eyes[i] = self.eyes[i] + (want_eye - self.eyes[i]) * k
            self.ups[i] = normalize(self.ups[i] + (s.up - self.ups[i]) * (1 - math.exp(-6 * dt)))
            target = s.pos + s.forward * 25 + s.up * 2
        else:  # slowly orbit the wreck
            a = g.time * 0.4
            self.eyes[i] = s.pos + np.array([math.cos(a) * 30, 10, math.sin(a) * 30], F32)
            target = s.pos
        eye = self.eyes[i].copy()
        if s.shake > 0:
            eye += np.random.normal(size=3).astype(F32) * s.shake * 0.5
        boost = np.clip((s.speed - CRUISE) / (BOOST_SPEED - CRUISE), 0, 1)
        fov = 68 + 14 * boost                                  # speed FOV kick
        view = look_at(eye, target, self.ups[i])
        proj = perspective(fov, aspect, 0.5, 6000)
        return view, proj, eye

    # ==============================================================
    #  one player's 3D view
    # ==============================================================
    def draw_view(self, i, s, vx, vw, h, dt):
        g = self.game
        glViewport(vx, 0, vw, h)
        view, proj, eye = self.camera(i, s, vw / h, dt)
        self.views[i] = (proj @ view, vx, vw, h, eye)
        view_rot = view.copy()
        view_rot[:3, 3] = 0

        # ---------- 1. SKYBOX (cubemap) + stars ----------
        glDisable(GL_DEPTH_TEST)
        glDepthMask(GL_FALSE)
        self.sky.use()
        self.sky.mat4("u_view_rot", view_rot)
        self.sky.mat4("u_proj", proj)
        self.sky.vec3("u_sun_dir", SUN_DIR)
        self.sky.i("u_sky", 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_CUBE_MAP, self.cubemap)
        self.cube.draw()
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        self.stars.use()
        self.stars.mat4("u_view_rot", view_rot)
        self.stars.mat4("u_proj", proj)
        self.stars.f("u_px", max(1.0, h / 900))
        self.star_buf.draw(GL_POINTS)
        glDisable(GL_BLEND)
        glDepthMask(GL_TRUE)
        glEnable(GL_DEPTH_TEST)

        # ---------- 2. lit scene ----------
        p = self.scene
        p.use()
        p.mat4("u_view", view)
        p.mat4("u_proj", proj)
        p.vec3("u_cam", eye)
        p.vec3("u_sun_dir", SUN_DIR)
        p.vec3("u_sun_col", SUN_COL)
        lights = sorted(g.lights, key=lambda L: -L.life / L.max_life * L.rad)[:8]
        p.i("u_nlights", len(lights))
        if lights:
            f = np.array([L.life / L.max_life for L in lights], F32)
            p.vec3_array("u_lpos", np.array([L.pos for L in lights], F32))
            p.vec3_array("u_lcol", np.array([L.col for L in lights], F32) * f[:, None])
            p.float_array("u_lrad", np.array([L.rad for L in lights], F32))

        # planet
        self.bind(self.t_planet)
        self.material(3, spec=0.05, shin=8)
        self.draw_model(self.planet, translate(*PLANET_POS) @ rotate_z(0.25) @ scale(PLANET_R))

        # asteroids: ONE instanced draw call per rock shape
        if len(g.ast_rad):
            self.bind(self.t_rock)
            self.material(1, spec=0.08, shin=12)
            mats = g.asteroid_matrices()
            for v, mesh in enumerate(self.asteroid_meshes):
                self.draw_instances(mesh, mats[g.ast_var == v])

        # ships (normal-mapped hull)
        self.bind(self.t_hull, self.t_hull_n)
        for k, ship in enumerate(g.ships):
            if not ship.alive:
                continue
            em = ship.hit_flash * 0.5
            if ship.invuln > 0:
                em += 0.25 + 0.25 * math.sin(g.time * 20)
            self.material(2, emissive=em, spec=0.7, shin=48)
            self.draw_model(self.ship_meshes[k], ship.model())
        # engine glow (HDR emissive -> bloom)
        self.bind(self.t_white)
        for ship in g.ships:
            if not ship.alive:
                continue
            c = ship.color
            hot = 1.6 if ship.boosting else 1.0
            self.material(0, color=c, emissive=hot, spec=0)
            M = ship.model()
            for x in (1.1, -1.1):
                self.draw_model(self.sphere, M @ translate(x, 0, -4.35) @ scale(0.5, 0.5, 0.25))

        # missiles
        self.material(0, spec=0.6, shin=40)
        for m in g.missiles:
            left = normalize(np.cross((0, 1, 0.001), m.dir))
            up = np.cross(m.dir, left)
            self.draw_model(self.missile_mesh, from_basis(left, up, m.dir, m.pos))

        # lasers: instanced glowing bars, one draw per team colour
        for ship in g.ships:
            ls = [L for L in g.lasers if L.owner is ship]
            if not ls:
                continue
            mats = np.empty((len(ls), 4, 4), F32)
            for n, L in enumerate(ls):
                d = normalize(L.vel)
                left = normalize(np.cross((0, 1, 0.001), d))
                up = np.cross(d, left)
                mats[n] = from_basis(left, up, d, L.pos - d * 3.5) @ scale(0.28, 0.28, 7.0)
            self.material(0, color=ship.color, emissive=2.0, spec=0)
            self.draw_instances(self.laser_mesh, mats)

        # ---------- 3. particles (transparent, drawn last) ----------
        glEnable(GL_BLEND)
        glDepthMask(GL_FALSE)                   # see-through things don't hide others
        self.part.use()
        self.part.mat4("u_view", view)
        self.part.mat4("u_proj", proj)
        self.part.f("u_scale", h * 0.5 * proj[1, 1])
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)    # smoke: normal transparency
        self.part_buf.upload(g.particles.vertex_data(False))
        self.part_buf.draw(GL_POINTS)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)                    # fire: ADDITIVE = glow
        self.part_buf.upload(g.particles.vertex_data(True))
        self.part_buf.draw(GL_POINTS)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)

    # ==============================================================
    #  full frame
    # ==============================================================
    def render(self, w, h, dt, players=(0, 1), overlay=None):
        """players=(0,1): split-screen on one PC.  players=(k,): one full-screen
        view for player k (used in network play, one player per PC)."""
        if w <= 0 or h <= 0:
            return
        self.fps = self.fps * 0.95 + (1 / max(dt, 1e-4)) * 0.05
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, w, h)
        glClearColor(0, 0, 0, 1)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.drawn = []
        if len(players) == 2:
            half = w // 2
            for i in players:
                self.draw_view(i, self.game.ships[i], i * half, half, h, dt)
                self.drawn.append((i, i * half, half))
        else:
            i = players[0]
            self.draw_view(i, self.game.ships[i], 0, w, h, dt)
            self.drawn.append((i, 0, w))
        glViewport(0, 0, w, h)
        self.draw_hud(w, h, overlay)

    # ==============================================================
    #  HUD
    # ==============================================================
    def rect(self, q, x, y, w, h, c):
        q.append(np.array([[x, y, *c], [x + w, y, *c], [x + w, y + h, *c],
                           [x, y, *c], [x + w, y + h, *c], [x, y + h, *c]], F32))

    def line(self, q, x0, y0, x1, y1, t, c):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L * t / 2, dx / L * t / 2
        q.append(np.array([[x0 + nx, y0 + ny, *c], [x1 + nx, y1 + ny, *c], [x1 - nx, y1 - ny, *c],
                           [x0 + nx, y0 + ny, *c], [x1 - nx, y1 - ny, *c], [x0 - nx, y0 - ny, *c]], F32))

    def circle(self, q, cx, cy, r, t, c, seg=40, fill=None):
        a = np.linspace(0, 2 * np.pi, seg + 1)
        if fill is not None:
            tri = []
            for k in range(seg):
                tri += [[cx, cy, *fill], [cx + math.cos(a[k]) * r, cy + math.sin(a[k]) * r, *fill],
                        [cx + math.cos(a[k + 1]) * r, cy + math.sin(a[k + 1]) * r, *fill]]
            q.append(np.array(tri, F32))
        for k in range(seg):
            self.line(q, cx + math.cos(a[k]) * r, cy + math.sin(a[k]) * r,
                      cx + math.cos(a[k + 1]) * r, cy + math.sin(a[k + 1]) * r, t, c)

    def project(self, i, p):
        vp, vx, vw, h, _ = self.views[i]
        c = vp @ np.array([p[0], p[1], p[2], 1.0], F32)
        if c[3] <= 0.1:
            return None, c
        n = c[:3] / c[3]
        return (vx + (n[0] * 0.5 + 0.5) * vw, (n[1] * 0.5 + 0.5) * h), c

    def bar(self, q, x, y, w, h, frac, col, label, s, blink=False):
        self.rect(q, x - 2, y - 2, w + 4, h + 4, (0, 0, 0, 0.55))
        self.rect(q, x, y, w * max(0.0, min(1.0, frac)), h, col)
        text_quads(q, label, x + w + 8, y + (h - 7 * s) / 2, s, (*col[:3], 1), center=False)

    def draw_player_hud(self, q, i, s, enemy, vx, vw, h, sc):
        g = self.game
        half = vw
        cx, cy = vx + half / 2, h / 2
        c = s.color

        if s.hit_flash > 0:
            self.rect(q, vx, 0, half, h, (1, 0.1, 0.05, s.hit_flash * 0.3))
        if s.shield_flash > 0:
            e = 14
            col = (0.3, 0.7, 1, s.shield_flash * 0.5)
            self.rect(q, vx, 0, half, e, col)
            self.rect(q, vx, h - e, half, e, col)
            self.rect(q, vx, 0, e, h, col)
            self.rect(q, vx + half - e, 0, e, h, col)

        # ---- name + kills ----
        label = f"{s.name}{' (BOT)' if s.bot else ''}  KILLS {s.kills}/{KILLS_TO_WIN}"
        lw = text_width(label, sc)
        lx = vx + 18 if i == 0 else vx + half - 18 - lw
        self.rect(q, lx - 8, h - 16 - 9 * sc, lw + 16, 9 * sc + 6, (0, 0, 0, 0.45))
        text_quads(q, label, lx, h - 13 - 8 * sc, sc, (*c, 1), center=False)

        if not s.alive:
            if g.state == "play":
                self.rect(q, vx, h * 0.6 - 24 * sc, half, 38 * sc, (0, 0, 0, 0.55))
                text_quads(q, "DESTROYED", cx, h * 0.6, sc * 3.5, (1, 0.3, 0.2, 1))
                text_quads(q, f"RESPAWN IN {max(1, math.ceil(s.respawn))}", cx, h * 0.6 - 17 * sc, sc * 1.5, (1, 1, 1, 0.95))
            return

        # ---- crosshair at the gun convergence point ----
        pt, _ = self.project(i, s.pos + s.forward * 220)
        if pt:
            x, y = pt
            col = (1, 1, 1, 0.8)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                self.line(q, x + dx * 6, y + dy * 6, x + dx * 16, y + dy * 16, 2, col)
            self.rect(q, x - 1.5, y - 1.5, 3, 3, col)

        # ---- enemy target bracket / off-screen arrow / lead pip ----
        if enemy.alive:
            ep, clip = self.project(i, enemy.pos)
            dist = float(np.linalg.norm(enemy.pos - s.pos))
            on = ep is not None and vx < ep[0] < vx + half and 0 < ep[1] < h
            ec = enemy.color
            if on:
                x, y = ep
                lock = s.lock_t / LOCK_TIME
                size = max(14, 900 / (dist + 1) * 3)
                size_l = size * (1.8 - 0.8 * lock)
                col = (1, 0.15, 0.1, 1) if s.locked else (*ec, 0.9)
                for sx_, sy_ in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    bx, by = x + sx_ * size_l, y + sy_ * size_l
                    self.line(q, bx, by, bx - sx_ * size_l * 0.45, by, 2.5, col)
                    self.line(q, bx, by, bx, by - sy_ * size_l * 0.45, 2.5, col)
                text_quads(q, f"{int(dist)}M", x, y - size_l - 6 * sc, sc, (*ec, 0.9))
                if s.locked:
                    text_quads(q, "LOCKED", x, y + size_l + 6 * sc, sc * 1.2, (1, 0.2, 0.1, 0.6 + 0.4 * math.sin(g.time * 12)))
                # lead pip: where to shoot to hit the moving target
                lp, _ = self.project(i, g.lead_point(s, enemy, LASER_SPEED))
                if lp:
                    lx_, ly_ = lp
                    d = 7
                    for a, b_ in (((0, d), (d, 0)), ((d, 0), (0, -d)), ((0, -d), (-d, 0)), ((-d, 0), (0, d))):
                        self.line(q, lx_ + a[0], ly_ + a[1], lx_ + b_[0], ly_ + b_[1], 2, (*ec, 1))
            else:
                # arrow on the screen edge pointing toward the enemy
                loc = s.local(enemy.pos)
                ax, ay = -loc[0], loc[1]                    # screen right = -local x
                if ep is not None and loc[2] > 0:
                    ax, ay = ep[0] - cx, ep[1] - cy
                L = math.hypot(ax, ay) or 1
                ax, ay = ax / L, ay / L
                rx, ry = half * 0.42, h * 0.40
                px, py = cx + ax * rx, cy + ay * ry
                tip = (px + ax * 16, py + ay * 16)
                l1 = (px - ay * 10, py + ax * 10)
                l2 = (px + ay * 10, py - ax * 10)
                q.append(np.array([[*tip, *ec, 1], [*l1, *ec, 1], [*l2, *ec, 1]], F32))
                text_quads(q, f"{int(dist)}M", px - ax * 22, py - ay * 22, sc, (*ec, 0.9))

        # ---- status bars ----
        bw, bh = 52 * sc, 3.5 * sc
        bx = vx + 20
        y0 = 16
        rows = [
            ("HEAT" if not s.overheated else "OVERHEAT", s.heat / 100,
             (1, 0.3, 0.1, 0.95) if s.overheated else (1, 0.6, 0.2, 0.9)),
            ("BOOST", s.energy / 100, (1, 0.9, 0.3, 0.9)),
            ("HULL", s.hull / MAX_HULL, (1 - s.hull / MAX_HULL, 0.3 + 0.6 * s.hull / MAX_HULL, 0.2, 0.95)),
            ("SHIELD", s.shield / MAX_SHIELD, (0.3, 0.75, 1, 0.95)),
        ]
        for k, (name, frac, col) in enumerate(rows):
            y = y0 + k * (bh + 4 * sc)
            self.bar(q, bx, y, bw, bh, frac, col, name, sc)
        # missiles
        my = y0 + len(rows) * (bh + 4 * sc) + 2
        for k in range(MAX_MISSILES):
            filled = k < s.missiles
            self.rect(q, bx + k * 9 * sc, my, 7 * sc, 3 * sc, (1, 0.35, 0.25, 0.95) if filled else (0.3, 0.3, 0.3, 0.6))
        text_quads(q, "MISSILES", bx + MAX_MISSILES * 9 * sc + 6, my - 2 * sc, sc, (1, 0.5, 0.4, 1), center=False)
        text_quads(q, f"SPEED {int(s.speed)}", bx, my + 10 * sc, sc, (1, 1, 1, 0.8), center=False)

        # ---- radar (top-down, ship-relative) ----
        R = 62 * sc / 3
        rx_, ry_ = vx + half - R - 22, R + 22
        self.circle(q, rx_, ry_, R, 2, (*c, 0.6), fill=(0, 0.02, 0.05, 0.55))
        self.circle(q, rx_, ry_, R * 0.5, 1, (*c, 0.25))
        self.line(q, rx_, ry_ - R, rx_, ry_ + R, 1, (*c, 0.2))
        self.line(q, rx_ - R, ry_, rx_ + R, ry_, 1, (*c, 0.2))
        rng = 500.0

        def blip(p, col, size):
            loc = s.local(p)
            x, y = -loc[0] / rng * R, loc[2] / rng * R
            d = math.hypot(x, y)
            if d > R:
                x, y = x / d * R, y / d * R
            hy = max(-R * 0.4, min(R * 0.4, loc[1] / rng * R))
            if abs(hy) > 1:
                self.line(q, rx_ + x, ry_ + y, rx_ + x, ry_ + y + hy, 1.5, (*col[:3], 0.7))
            self.rect(q, rx_ + x - size / 2, ry_ + y + hy - size / 2, size, size, col)

        if len(g.ast_rad):
            d = np.linalg.norm(g.ast_pos - s.pos, axis=1)
            for k in np.argsort(d)[:30]:
                if d[k] < rng:
                    blip(g.ast_pos[k], (0.6, 0.6, 0.6, 0.6), 2 + g.ast_rad[k] / 8)
        for m in g.missiles:
            blip(m.pos, (1, 0.3, 0.2, 1), 3)
        if enemy.alive:
            blip(enemy.pos, (*enemy.color, 1), 7)
        q.append(np.array([[rx_, ry_ + 6, *c, 1], [rx_ - 4, ry_ - 4, *c, 1], [rx_ + 4, ry_ - 4, *c, 1]], F32))

        # ---- warnings ----
        blink = 0.5 + 0.5 * math.sin(g.time * 14)
        wy = h * 0.27
        if s.missile_warning:
            text_quads(q, "MISSILE WARNING", cx, wy, sc * 1.6, (1, 0.2, 0.1, blink))
            wy += 10 * sc
        if s.overheated:
            text_quads(q, "LASERS OVERHEATED", cx, wy, sc * 1.2, (1, 0.6, 0.2, blink))
            wy += 9 * sc
        # ---- combat zone edge: warning + arrow back to the centre ----
        dist_c = float(np.linalg.norm(s.pos))
        if dist_c > ARENA_R * 0.85:
            centre = np.zeros(3, F32)
            loc = s.local(centre)
            cp, _ = self.project(i, centre)
            ax, ay = -loc[0], loc[1]                 # screen right = -local x
            if cp is not None and loc[2] > 0:
                ax, ay = cp[0] - cx, cp[1] - cy
            L = math.hypot(ax, ay) or 1
            ax, ay = ax / L, ay / L
            px, py = cx + ax * half * 0.22, cy + ay * h * 0.22
            yel = (1, 0.85, 0.2, 0.6 + 0.4 * blink)
            tip = (px + ax * 22, py + ay * 22)
            q.append(np.array([[*tip, *yel], [px - ay * 14, py + ax * 14, *yel],
                               [px + ay * 14, py - ax * 14, *yel]], F32))
            text_quads(q, "CENTRE", px - ax * 20, py - ay * 20, sc, yel)
            if s.oob > 0:
                t = max(0, math.ceil(4 - s.oob))
                msg, col = (f"RETURN TO COMBAT ZONE {t}" if t else "RETURN TO COMBAT ZONE"), (1, 0.8, 0.2, blink)
            else:
                msg, col = "ZONE EDGE - TURN BACK", (1, 0.85, 0.3, 0.9)
            size = min(sc * 1.4, half * 0.9 / (len(msg) * 6))       # always fits the view
            text_quads(q, msg, cx, h * 0.7, size, col)
        if s.invuln > 0 and g.state == "play":
            text_quads(q, "SPAWN SHIELD", cx, h * 0.78, sc * 1.2, (0.4, 0.8, 1, 0.8))

    def panel(self, q, lines, w, h, sc, y_mid=0.5):
        """Centered dark box with lines of text: [(text, colour, scale)]."""
        widest = max(text_width(t, sc * k) for t, _, k in lines) or 1
        fit = min(1.0, w * 0.9 / widest)
        lines = [(t, c_, k * fit) for t, c_, k in lines]
        widest *= fit
        total = sum(9 * sc * k + 4 for _, _, k in lines)
        top = h * y_mid + total / 2
        self.rect(q, w / 2 - widest / 2 - 24, top - total - 18, widest + 48, total + 36, (0, 0, 0.02, 0.8))
        yy = top
        for t, c_, k in lines:
            yy -= 9 * sc * k / 2                      # move down half of this line...
            text_quads(q, t, w / 2, yy, sc * k, c_)
            yy -= 9 * sc * k / 2 + 4                  # ...then the other half + a gap

    def draw_hud(self, w, h, overlay=None):
        g = self.game
        q = []
        sc = max(2, h // 230)
        for i, vx, vw in self.drawn:
            if overlay is None:                       # menus hide the in-game HUD
                self.draw_player_hud(q, i, g.ships[i], g.ships[1 - i], vx, vw, h, sc)
        if len(self.drawn) == 2:
            self.rect(q, w / 2 - 2, 0, 4, h, (0.02, 0.02, 0.04, 1))
        centres = [vx + vw / 2 for _, vx, vw in self.drawn]

        for k, (msg, col, age) in enumerate(g.feed[-4:] if overlay is None else []):
            a = min(1.0, age)
            yy = h - 50 - 12 * sc - k * 11 * sc
            tw = text_width(msg, sc * 1.2)
            self.rect(q, w / 2 - tw / 2 - 10, yy - 6 * sc, tw + 20, 12 * sc, (0, 0, 0, 0.5 * a))
            text_quads(q, msg, w / 2, yy, sc * 1.2, (*col, a))

        if overlay is None:
            if g.state == "countdown" and not self.show_help:
                for cx in centres:
                    text_quads(q, str(max(1, math.ceil(g.state_time))), cx, h * 0.62, sc * 8, (1, 1, 1, 0.95))
            elif g.state == "play" and g.state_time > -0.8:
                for cx in centres:
                    text_quads(q, "ENGAGE!", cx, h * 0.62, sc * 4, (1, 0.85, 0.3, 1))
            elif g.state == "over" and g.winner:
                self.rect(q, 0, h * 0.38, w, h * 0.26, (0, 0, 0, 0.65))
                msg = f"{g.winner.name} WINS THE DUEL!"
                size = min(sc * 4, w * 0.9 / (len(msg) * 6))
                text_quads(q, msg, w / 2, h * 0.55, size, (*g.winner.color, 1))
                text_quads(q, "PRESS N FOR A NEW MATCH", w / 2, h * 0.44, sc * 1.8,
                           (1, 1, 1, 0.55 + 0.45 * math.sin(g.time * 5)))
            if g.paused:
                text_quads(q, "PAUSED", w / 2, h * 0.5, sc * 5, (1, 1, 1, 1))

        if overlay is not None:
            self.panel(q, overlay, w, h, sc)
        elif self.show_help:
            if len(self.drawn) == 2:
                ctrl = [
                    ("BLUE:    W/S PITCH  A/D TURN  Q/E ROLL  L-SHIFT BOOST  SPACE LASERS  F MISSILE", (0.45, 0.75, 1, 1), 1.1),
                    ("ORANGE:  I/K PITCH  J/L TURN  U/O ROLL  R-SHIFT BOOST  ENTER LASERS  R-CTRL MISSILE", (1, 0.6, 0.3, 1), 1.1),
                    ("(ORANGE CAN ALSO STEER WITH THE ARROW KEYS.  GAMEPADS WORK TOO.)", (0.8, 0.8, 0.8, 1), 1.0),
                ]
                keys = "B PRACTICE BOT   TAB HELP   P PAUSE   N NEW MATCH   ESC QUIT"
            else:
                me = g.ships[self.drawn[0][0]]
                ctrl = [
                    (f"YOU ARE {me.name}  ({self.net_label})", (*me.color, 1), 1.3),
                    ("W/S PITCH  A/D TURN  Q/E ROLL  SHIFT BOOST  SPACE LASERS  F MISSILE", (1, 1, 1, 1), 1.1),
                    ("(ARROW KEYS + ENTER + R-CTRL WORK TOO.  GAMEPADS WORK TOO.)", (0.8, 0.8, 0.8, 1), 1.0),
                ]
                keys = "TAB HELP   P PAUSE   N NEW MATCH (AFTER A WIN)   ESC QUIT"
            lines = [("VOID STRIKE", (0.5, 0.85, 1, 1), 3.2),
                     (f"SPACE DOGFIGHT  -  FIRST TO {KILLS_TO_WIN} KILLS", (1, 1, 1, 1), 1.4),
                     ("", (1, 1, 1, 1), 0.8)] + ctrl + [
                     ("", (1, 1, 1, 1), 0.8),
                     ("KEEP THE ENEMY IN YOUR SIGHTS FOR 1 SECOND TO LOCK A HOMING MISSILE.", (1, 0.75, 0.6, 1), 1.0),
                     ("SHOOT AT THE DIAMOND (LEAD PIP).  SHIELDS RECHARGE.  LASERS OVERHEAT.", (1, 0.75, 0.6, 1), 1.0),
                     ("", (1, 1, 1, 1), 0.8),
                     (keys, (0.85, 0.85, 0.85, 1), 1.1)]
            if g.state == "countdown":
                lines += [("", (1, 1, 1, 1), 0.6),
                          (f"LAUNCHING IN {max(1, math.ceil(g.state_time))}", (1, 1, 1, 1), 1.6)]
            self.panel(q, lines, w, h, sc)

        txt = f"FPS {int(self.fps)}"
        text_quads(q, txt, w / 2, h - 8 - 3 * sc, sc * 0.8, (1, 1, 1, 0.4))

        self.hud.use()
        self.hud.mat4("u_proj", ortho(0, w, 0, h, -1, 1))
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        self.hud_buf.upload(np.concatenate(q) if q else np.zeros((0, 6), F32))
        self.hud_buf.draw(GL_TRIANGLES)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)

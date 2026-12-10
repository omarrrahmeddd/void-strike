"""
meshes.py  -  GPU meshes (VAO/VBO/EBO), GPU INSTANCING, and shape builders

Every vertex has 14 floats:
    position(3) | normal(3) | uv(2) | color(3) | tangent(3)
The tangent is needed for NORMAL MAPPING (builds the TBN matrix).

Instanced meshes get one extra buffer holding a 4x4 model matrix per
instance (attribute locations 5,6,7,8 with glVertexAttribDivisor = 1),
so hundreds of asteroids are drawn with ONE draw call.
"""
import ctypes
import math
import numpy as np
from OpenGL.GL import *

FPV = 14                    # floats per vertex
STRIDE = FPV * 4


class Mesh:
    def __init__(self, vertices, indices, instanced=False):
        v = np.ascontiguousarray(vertices, np.float32)
        i = np.ascontiguousarray(indices, np.uint32)
        self.count = len(i)
        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)

        self.vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, v.nbytes, v, GL_STATIC_DRAW)
        self.ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, i.nbytes, i, GL_STATIC_DRAW)

        for loc, size, off in ((0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 3, 8), (4, 3, 11)):
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, STRIDE, ctypes.c_void_p(off * 4))

        self.inst_vbo = None
        if instanced:
            # ---- per-instance model matrix: 4 columns = 4 vec4 attributes ----
            self.inst_vbo = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, self.inst_vbo)
            glBufferData(GL_ARRAY_BUFFER, 64, None, GL_STREAM_DRAW)
            for col in range(4):
                loc = 5 + col
                glEnableVertexAttribArray(loc)
                glVertexAttribPointer(loc, 4, GL_FLOAT, GL_FALSE, 64, ctypes.c_void_p(col * 16))
                glVertexAttribDivisor(loc, 1)          # advance once per INSTANCE
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.count, GL_UNSIGNED_INT, None)

    def draw_instanced(self, matrices):
        """matrices: (N, 4, 4) row-major numpy -> uploaded column-major."""
        n = len(matrices)
        if n == 0:
            return
        data = np.ascontiguousarray(np.transpose(matrices, (0, 2, 1)), np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self.inst_vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STREAM_DRAW)
        glBindVertexArray(self.vao)
        glDrawElementsInstanced(GL_TRIANGLES, self.count, GL_UNSIGNED_INT, None, n)


# ------------------------------------------------------------------
#  helpers
# ------------------------------------------------------------------
def _v(p, n, uv, t, c=(1, 1, 1)):
    return [p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], c[0], c[1], c[2], t[0], t[1], t[2]]


def combine(parts):
    """Merge shapes into one mesh. parts = [(verts, idx, matrix4, colour)]"""
    out_v, out_i, off = [], [], 0
    for v, i, m, col in parts:
        v = v.copy()
        m3 = m[:3, :3]
        nmat = np.linalg.inv(m3).T
        v[:, 0:3] = v[:, 0:3] @ m3.T + m[:3, 3]
        n = v[:, 3:6] @ nmat.T
        v[:, 3:6] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        t = v[:, 11:14] @ m3.T
        v[:, 11:14] = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        v[:, 8:11] *= np.asarray(col, np.float32)
        out_v.append(v)
        out_i.append(i + off)
        off += len(v)
    return np.concatenate(out_v).astype(np.float32), np.concatenate(out_i).astype(np.uint32)


# ------------------------------------------------------------------
#  shapes
# ------------------------------------------------------------------
def box(sx=1.0, sy=1.0, sz=1.0, uv_scale=0.5):
    """Box centred at origin. UVs are in world units so textures don't stretch."""
    h = np.array([sx / 2, sy / 2, sz / 2])
    faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
             ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
    verts, idx = [], []
    for n, u, v in faces:
        n, u, v = np.array(n, float), np.array(u, float), np.array(v, float)
        c = n * h
        su, sv = float(np.abs(u) @ h) * 2, float(np.abs(v) @ h) * 2
        base = len(verts)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = c + a * u * h + b * v * h
            uv = ((a + 1) / 2 * su * uv_scale, (b + 1) / 2 * sv * uv_scale)
            verts.append(_v(p, n, uv, u))
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def cylinder(radius=0.5, length=1.0, seg=16, caps=True):
    """Cylinder along +z (centred)."""
    verts, idx = [], []
    hl = length / 2
    for i in range(seg + 1):
        a = 2 * math.pi * i / seg
        x, y = math.cos(a), math.sin(a)
        n, t = (x, y, 0), (-y, x, 0)
        verts.append(_v((x * radius, y * radius, -hl), n, (i / seg * 2, 0), t))
        verts.append(_v((x * radius, y * radius, hl), n, (i / seg * 2, length * 0.5), t))
    for i in range(seg):
        a = 2 * i
        idx += [a, a + 2, a + 1, a + 1, a + 2, a + 3]
    if caps:
        for z, nz in ((hl, 1), (-hl, -1)):
            c = len(verts)
            verts.append(_v((0, 0, z), (0, 0, nz), (0.5, 0.5), (1, 0, 0)))
            for i in range(seg + 1):
                a = 2 * math.pi * i / seg
                verts.append(_v((math.cos(a) * radius, math.sin(a) * radius, z), (0, 0, nz),
                                (0.5 + math.cos(a) / 2, 0.5 + math.sin(a) / 2), (1, 0, 0)))
            for i in range(seg):
                idx += [c, c + 1 + i, c + 2 + i] if nz > 0 else [c, c + 2 + i, c + 1 + i]
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def cone(radius=1.0, length=2.0, seg=16):
    """Cone pointing along +z: base at z=0, tip at z=length."""
    verts, idx = [], []
    k = radius / length
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        base = len(verts)
        for a in (a0, a1, (a0 + a1) / 2):
            n = np.array([math.cos(a), math.sin(a), k])
            n /= np.linalg.norm(n)
            t = (-math.sin(a), math.cos(a), 0)
            if len(verts) - base < 2:
                verts.append(_v((math.cos(a) * radius, math.sin(a) * radius, 0), n, (a, 0), t))
            else:
                verts.append(_v((0, 0, length), n, (a, 1), t))
        idx += [base, base + 1, base + 2]
    c = len(verts)
    verts.append(_v((0, 0, 0), (0, 0, -1), (0.5, 0.5), (1, 0, 0)))
    for i in range(seg + 1):
        a = 2 * math.pi * i / seg
        verts.append(_v((math.cos(a) * radius, math.sin(a) * radius, 0), (0, 0, -1), (0, 0), (1, 0, 0)))
    for i in range(seg):
        idx += [c, c + 2 + i, c + 1 + i]
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def uv_sphere(radius=1.0, rings=24, seg=48):
    """Sphere with equirectangular UVs + tangents (planet)."""
    verts, idx = [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(seg + 1):
            th = 2 * math.pi * s / seg
            n = (math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th))
            t = (-math.sin(th), 0, math.cos(th))
            verts.append(_v((n[0] * radius, n[1] * radius, n[2] * radius), n, (s / seg, r / rings), t))
    for r in range(rings):
        for s in range(seg):
            a = r * (seg + 1) + s
            b = a + seg + 1
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def icosphere(subdiv=3):
    """Evenly spaced sphere (no poles) - good base for asteroids."""
    t = (1 + 5 ** 0.5) / 2
    pts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
           (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    pts = [np.array(p) / np.linalg.norm(p) for p in pts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdiv):
        cache, new = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = pts[a] + pts[b]
                pts.append(m / np.linalg.norm(m))
                cache[key] = len(pts) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return np.array(pts, np.float32), np.array(faces, np.uint32)


def smooth_normals(P, F):
    """Average face normals into vertex normals."""
    n = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def from_positions(P, F, color=(1, 1, 1)):
    N = smooth_normals(P, F)
    T = np.cross(N, np.array([0, 1, 0.001], np.float32))
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    v = np.zeros((len(P), FPV), np.float32)
    v[:, 0:3], v[:, 3:6] = P, N
    v[:, 6] = np.arctan2(P[:, 2], P[:, 0]) / (2 * math.pi) + 0.5
    v[:, 7] = P[:, 1] * 0.5 + 0.5
    v[:, 8:11] = color
    v[:, 11:14] = T
    return v, F.reshape(-1).astype(np.uint32)

"""
mathutil.py  -  3D math written from scratch (no GLU, no GLM)

All matrices are 4x4 numpy arrays in normal math order (M @ v).
They are sent to the GPU with transpose=GL_TRUE.
"""
import math
import numpy as np

F32 = np.float32


def normalize(v):
    v = np.asarray(v, F32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def identity():
    return np.identity(4, F32)


# ------------------------------------------------------------------
#  Projection matrices
# ------------------------------------------------------------------
def perspective(fovy_deg, aspect, near, far):
    """Perspective projection (far objects look smaller)."""
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    m = np.zeros((4, 4), F32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def ortho(l, r, b, t, n, f):
    """Orthographic projection (no perspective, used for minimap + shadows)."""
    m = identity()
    m[0, 0] = 2 / (r - l)
    m[1, 1] = 2 / (t - b)
    m[2, 2] = -2 / (f - n)
    m[0, 3] = -(r + l) / (r - l)
    m[1, 3] = -(t + b) / (t - b)
    m[2, 3] = -(f + n) / (f - n)
    return m


# ------------------------------------------------------------------
#  Camera (view) matrix
# ------------------------------------------------------------------
def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, F32)
    f = normalize(np.asarray(target, F32) - eye)      # forward
    s = normalize(np.cross(f, up))                     # right
    u = np.cross(s, f)                                 # real up
    m = identity()
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -s @ eye
    m[1, 3] = -u @ eye
    m[2, 3] = f @ eye
    return m


# ------------------------------------------------------------------
#  Model transformations
# ------------------------------------------------------------------
def translate(x, y, z):
    m = identity()
    m[:3, 3] = (x, y, z)
    return m


def scale(x, y=None, z=None):
    if y is None:
        y = z = x
    m = identity()
    m[0, 0], m[1, 1], m[2, 2] = x, y, z
    return m


def rotate_x(a):
    c, s = math.cos(a), math.sin(a)
    m = identity()
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def rotate_y(a):
    c, s = math.cos(a), math.sin(a)
    m = identity()
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def rotate_z(a):
    c, s = math.cos(a), math.sin(a)
    m = identity()
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def from_basis(right, up, forward, pos):
    """Matrix whose columns are the object's own axes + its position."""
    m = identity()
    m[:3, 0] = right
    m[:3, 1] = up
    m[:3, 2] = forward
    m[:3, 3] = pos
    return m


def transform_point(m, p):
    v = m @ np.array([p[0], p[1], p[2], 1.0], F32)
    return v[:3]


def transform_dir(m, d):
    v = m @ np.array([d[0], d[1], d[2], 0.0], F32)
    return v[:3]


def forward_from_yaw(yaw):
    """yaw = 0 faces +z. Increasing yaw turns LEFT."""
    return np.array([math.sin(yaw), 0.0, math.cos(yaw)], F32)


def angle_lerp(a, b, t):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


# ------------------------------------------------------------------
#  3x3 rotation helpers for free 6-DOF flight
# ------------------------------------------------------------------
def rot3(axis, a):
    """3x3 rotation of angle a around a local axis: 'x', 'y' or 'z'."""
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], F32)
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], F32)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], F32)


def orthonormalize(R):
    """Fix tiny numeric drift so the 3 axes stay perpendicular."""
    f = normalize(R[:, 2])
    u = normalize(R[:, 1] - f * float(R[:, 1] @ f))
    r = np.cross(u, f)
    return np.stack([r, u, f], axis=1).astype(F32)


def model_from_rot(R, pos, s=1.0):
    m = identity()
    m[:3, :3] = R * s
    m[:3, 3] = pos
    return m


def rotation_between(a, b, max_angle):
    """Turn unit vector a toward unit vector b by at most max_angle."""
    a, b = normalize(a), normalize(b)
    cos_t = float(np.clip(a @ b, -1, 1))
    ang = math.acos(cos_t)
    if ang <= max_angle or ang < 1e-6:
        return b
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-6:
        return a
    axis = normalize(axis)
    t = max_angle
    return normalize(a * math.cos(t) + np.cross(axis, a) * math.sin(t) + axis * (axis @ a) * (1 - math.cos(t)))


def axis_angle_matrices(axes, angles):
    """Rodrigues formula for MANY rotations at once (asteroids). -> (N,3,3)"""
    x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]
    c, s = np.cos(angles), np.sin(angles)
    t = 1 - c
    R = np.empty((len(angles), 3, 3), F32)
    R[:, 0, 0] = t * x * x + c
    R[:, 0, 1] = t * x * y - s * z
    R[:, 0, 2] = t * x * z + s * y
    R[:, 1, 0] = t * x * y + s * z
    R[:, 1, 1] = t * y * y + c
    R[:, 1, 2] = t * y * z - s * x
    R[:, 2, 0] = t * x * z - s * y
    R[:, 2, 1] = t * y * z + s * x
    R[:, 2, 2] = t * z * z + c
    return R

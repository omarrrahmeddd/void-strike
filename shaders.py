"""
shaders.py  -  all GLSL programs (OpenGL 3.3 core). They run on the GPU.

  SCENE     lit 3D objects: Blinn-Phong sunlight + up to 8 point lights
            (explosions), NORMAL MAPPING on ships, triplanar rock texture
  SKY       cubemap skybox + the sun
  STARS     star points far away
  PARTICLE  soft round points for fire and smoke
  HUD       flat 2D shapes and text
"""
from OpenGL.GL import *

SCENE_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_normal;
layout(location=2) in vec2 a_uv;
layout(location=3) in vec3 a_color;
layout(location=4) in vec3 a_tangent;
layout(location=5) in mat4 a_inst;          // per-instance matrix (5,6,7,8)

uniform mat4 u_model, u_view, u_proj;
uniform int  u_instanced;

out vec3 v_world, v_normal, v_tangent, v_color, v_local;
out vec2 v_uv;

void main() {
    mat4 M = (u_instanced == 1) ? a_inst : u_model;
    vec4 w = M * vec4(a_pos, 1.0);
    mat3 N = mat3(M);                       // uniform scale only -> normalise in FS
    v_world   = w.xyz;
    v_normal  = N * a_normal;
    v_tangent = N * a_tangent;
    v_color   = a_color;
    v_uv      = a_uv;
    v_local   = a_pos;
    gl_Position = u_proj * u_view * w;
}
"""

SCENE_FS = """
#version 330 core
in vec3 v_world, v_normal, v_tangent, v_color, v_local;
in vec2 v_uv;
out vec4 frag;

uniform int   u_mode;          // 0 plain, 1 rock (triplanar), 2 hull (normal map), 3 planet
uniform vec3  u_color;
uniform float u_emissive;
uniform float u_spec, u_shininess;
uniform sampler2D u_albedo;    // unit 0
uniform sampler2D u_normal;    // unit 1
uniform vec3  u_sun_dir, u_sun_col, u_cam;
uniform int   u_nlights;
uniform vec3  u_lpos[8];
uniform vec3  u_lcol[8];
uniform float u_lrad[8];

vec3 triplanar(vec3 p, vec3 n) {
    vec3 w = pow(abs(n), vec3(4.0));
    w /= (w.x + w.y + w.z);
    return texture(u_albedo, p.yz).rgb * w.x +
           texture(u_albedo, p.xz).rgb * w.y +
           texture(u_albedo, p.xy).rgb * w.z;
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 V = normalize(u_cam - v_world);
    vec3 base = u_color * v_color;

    if (u_mode == 1) {
        base *= triplanar(v_local * 1.3, normalize(v_local)) * 1.25;
    } else if (u_mode == 2) {
        // ---------- NORMAL MAPPING ----------
        vec3 T = normalize(v_tangent - n * dot(v_tangent, n));
        vec3 B = cross(n, T);
        vec3 tn = texture(u_normal, v_uv).xyz * 2.0 - 1.0;
        n = normalize(mat3(T, B, n) * tn);
        base *= texture(u_albedo, v_uv).rgb;
    } else if (u_mode == 3) {
        base *= texture(u_albedo, v_uv).rgb;
    }

    vec3 L = normalize(u_sun_dir);
    float ndl = max(dot(n, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(n, H), 0.0), u_shininess) * u_spec * step(0.0, dot(n, L));

    vec3 ambient = base * vec3(0.05, 0.06, 0.09) + base * vec3(0.10, 0.06, 0.12) * (0.5 - 0.5 * n.y);
    vec3 col = ambient + base * ndl * u_sun_col + u_sun_col * spec;

    // ---------- DYNAMIC POINT LIGHTS (explosions, lasers) ----------
    for (int i = 0; i < u_nlights; i++) {
        vec3 d = u_lpos[i] - v_world;
        float dist = length(d);
        float att = clamp(1.0 - dist / u_lrad[i], 0.0, 1.0);
        att *= att;
        vec3 Ld = d / max(dist, 1e-3);
        col += base * u_lcol[i] * max(dot(n, Ld), 0.0) * att;
        col += u_lcol[i] * pow(max(dot(n, normalize(Ld + V)), 0.0), 32.0) * att * u_spec;
    }

    col += base * u_emissive;                       // things that glow by themselves
    frag = vec4(pow(min(col, vec3(1.0)), vec3(1.0 / 2.2)), 1.0);   // gamma correction
}
"""

# ------------------------------------------------------------------
SKY_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
uniform mat4 u_view_rot, u_proj;
out vec3 v_dir;
void main() {
    v_dir = a_pos;
    vec4 p = u_proj * u_view_rot * vec4(a_pos, 1.0);
    gl_Position = p.xyww;                 // depth = 1.0 -> always behind
}
"""
SKY_FS = """
#version 330 core
in vec3 v_dir;
out vec4 frag;
uniform samplerCube u_sky;
uniform vec3 u_sun_dir;
void main() {
    vec3 d = normalize(v_dir);
    vec3 col = texture(u_sky, d).rgb;
    float s = max(dot(d, normalize(u_sun_dir)), 0.0);
    col += vec3(1.0, 0.85, 0.6) * (pow(s, 2500.0) * 60.0 + pow(s, 200.0) * 1.5 + pow(s, 12.0) * 0.08);
    frag = vec4(pow(min(col, vec3(1.0)), vec3(1.0 / 2.2)), 1.0);
}
"""

STAR_VS = """
#version 330 core
layout(location=0) in vec3 a_dir;
layout(location=1) in vec4 a_color;
layout(location=2) in float a_size;
uniform mat4 u_view_rot, u_proj;
uniform float u_px;
out vec4 v_color;
void main() {
    vec4 p = u_proj * u_view_rot * vec4(a_dir, 1.0);
    gl_Position = p.xyww;
    gl_PointSize = a_size * u_px;
    v_color = a_color;
}
"""

PARTICLE_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec4 a_color;
layout(location=2) in float a_size;
uniform mat4 u_view, u_proj;
uniform float u_scale;
out vec4 v_color;
void main() {
    gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
    gl_PointSize = clamp(a_size * u_scale / max(gl_Position.w, 0.1), 1.0, 256.0);
    v_color = a_color;
}
"""
POINT_FS = """
#version 330 core
in vec4 v_color;
out vec4 frag;
void main() {
    float d = length(gl_PointCoord - 0.5);
    float a = smoothstep(0.5, 0.0, d);
    frag = vec4(v_color.rgb, v_color.a * a);
}
"""

HUD_VS = """
#version 330 core
layout(location=0) in vec2 a_pos;
layout(location=1) in vec4 a_color;
uniform mat4 u_proj;
out vec4 v_color;
void main() { gl_Position = u_proj * vec4(a_pos, 0.0, 1.0); v_color = a_color; }
"""
HUD_FS = """
#version 330 core
in vec4 v_color;
out vec4 frag;
void main() { frag = v_color; }
"""


class Program:
    """Compile + link GLSL, cache uniform locations."""

    def __init__(self, vs, fs):
        self.id = glCreateProgram()
        objs = []
        for src, kind in ((vs, GL_VERTEX_SHADER), (fs, GL_FRAGMENT_SHADER)):
            s = glCreateShader(kind)
            glShaderSource(s, src)
            glCompileShader(s)
            if not glGetShaderiv(s, GL_COMPILE_STATUS):
                raise RuntimeError(glGetShaderInfoLog(s).decode())
            glAttachShader(self.id, s)
            objs.append(s)
        glLinkProgram(self.id)
        if not glGetProgramiv(self.id, GL_LINK_STATUS):
            raise RuntimeError(glGetProgramInfoLog(self.id).decode())
        for s in objs:
            glDeleteShader(s)
        self.locs = {}

    def use(self):
        glUseProgram(self.id)

    def loc(self, name):
        if name not in self.locs:
            self.locs[name] = glGetUniformLocation(self.id, name)
        return self.locs[name]

    def mat4(self, name, m):
        glUniformMatrix4fv(self.loc(name), 1, GL_TRUE, m)

    def vec3(self, name, v):
        glUniform3f(self.loc(name), float(v[0]), float(v[1]), float(v[2]))

    def vec2(self, name, x, y):
        glUniform2f(self.loc(name), float(x), float(y))

    def vec3_array(self, name, arr):
        if len(arr):
            glUniform3fv(self.loc(name), len(arr), arr.astype('float32'))

    def float_array(self, name, arr):
        if len(arr):
            glUniform1fv(self.loc(name), len(arr), arr.astype('float32'))

    def f(self, name, x):
        glUniform1f(self.loc(name), float(x))

    def i(self, name, x):
        glUniform1i(self.loc(name), int(x))

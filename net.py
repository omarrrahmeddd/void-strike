"""
net.py  -  LAN multiplayer (two PCs)

MODEL: "host-authoritative client/server"
  * The HOST runs the real game simulation (physics, hits, scores).
  * The CLIENT sends its keyboard input to the host every frame,
    receives a SNAPSHOT of the world ~60 times per second and draws it.
  * Visual effects (particles) are not sent one by one: the host records
    each "emit" call and the client replays it locally (cheap + smooth).
  * Between snapshots the client EXTRAPOLATES motion (pos += vel * dt).

TRANSPORT
  * TCP (port 50555) with TCP_NODELAY: every message = 4-byte length + JSON.
  * The joining player types the IP address shown on the host's screen.
"""
import json
import socket
import struct
import numpy as np

from particles import Particles
from game import Laser, Missile, Light

GAME_PORT = 50555
F32 = np.float32


def local_ip():
    """Best guess of this PC's LAN address (no packet is actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        s.close()


def all_ips():
    """Every IPv4 address of this PC (laptops often have extra virtual
    adapters, so we show all of them and the likely LAN one first)."""
    ips = [local_ip()]
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except OSError:
        pass
    return ips


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 3).tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), 3)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


# ==================================================================
#  Framed JSON messages over a non-blocking TCP socket
# ==================================================================
class Connection:
    def __init__(self, sock):
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.setblocking(False)
        self.inbox = b""
        self.outbox = b""
        self.alive = True

    def send(self, obj):
        data = json.dumps(obj, separators=(",", ":")).encode()
        self.outbox += struct.pack("!I", len(data)) + data
        self.flush()

    def flush(self):
        while self.outbox and self.alive:
            try:
                n = self.sock.send(self.outbox)
                self.outbox = self.outbox[n:]
            except BlockingIOError:
                break
            except OSError:
                self.alive = False
        if len(self.outbox) > 4_000_000:          # other side stopped reading
            self.alive = False

    def receive(self):
        """Return all complete messages that have arrived."""
        msgs = []
        while self.alive:
            try:
                chunk = self.sock.recv(65536)
                if not chunk:
                    self.alive = False
                    break
                self.inbox += chunk
            except BlockingIOError:
                break
            except OSError:
                self.alive = False
        while len(self.inbox) >= 4:
            n = struct.unpack("!I", self.inbox[:4])[0]
            if len(self.inbox) < 4 + n:
                break
            msgs.append(json.loads(self.inbox[4:4 + n]))
            self.inbox = self.inbox[4 + n:]
        return msgs

    def close(self):
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass


# ==================================================================
#  HOST side
# ==================================================================
class Host:
    def __init__(self):
        self.ips = all_ips()
        self.ip = self.ips[0]
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):       # Windows: only ONE host per port
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:                                            # Linux/macOS: allow quick restart
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("", GAME_PORT))
        self.server.listen(1)
        self.server.setblocking(False)
        self.conn = None
        self.remote_input = {}
        self.commands = []
        self.frame = 0

    @property
    def connected(self):
        return self.conn is not None and self.conn.alive

    def poll(self):
        """Accept a player, read their input. Call once per frame."""
        if not self.connected:
            if self.conn is not None:                 # previous player left
                self.conn.close()
                self.conn = None
            try:
                sock, addr = self.server.accept()
                self.conn = Connection(sock)
                self.conn.send({"t": "welcome", "team": 1})
                self.remote_input = {}
                self.peer = addr[0]
            except BlockingIOError:
                pass
            return
        for m in self.conn.receive():
            if m.get("t") == "input":
                self.remote_input = m["inp"]
            elif m.get("t") == "cmd":
                self.commands.append(m["c"])

    def send_snapshot(self, game):
        if not self.connected:
            return
        self.frame += 1
        full = self.frame % 20 == 1 or game.asteroids_changed
        game.asteroids_changed = False
        self.conn.send(snapshot(game, full))

    def close(self):
        if self.conn:
            self.conn.close()
        self.server.close()


# ==================================================================
#  CLIENT side
# ==================================================================
class Client:
    def __init__(self, ip):
        self.ip = ip
        sock = socket.create_connection((ip, GAME_PORT), timeout=4)
        self.conn = Connection(sock)
        self.team = 1
        self.got_snapshot = False

    @property
    def connected(self):
        return self.conn.alive

    def poll(self, game):
        for m in self.conn.receive():
            if m.get("t") == "welcome":
                self.team = m["team"]
            elif m.get("t") == "snap":
                apply_snapshot(game, m)
                self.got_snapshot = True

    def send_input(self, inp):
        self.conn.send({"t": "input", "inp": {k: round(float(v), 3) for k, v in inp.items()}})

    def send_command(self, c):
        self.conn.send({"t": "cmd", "c": c})

    def close(self):
        self.conn.close()


# ==================================================================
#  Particle effects that can be replayed on the other PC
# ==================================================================
class RecordingParticles(Particles):
    """Normal particle system that ALSO writes down every emit() call."""

    def __init__(self):
        super().__init__()
        self.log = []

    def emit(self, n, pos, **kw):
        super().emit(n, pos, **kw)
        self.log.append([int(n), _jsonable(np.asarray(pos)), _jsonable(kw)])


# ==================================================================
#  SNAPSHOT  =  the whole visible game state as plain JSON data
# ==================================================================
SHIP_FIELDS = ("speed", "bank", "hull", "shield", "heat", "overheated", "energy", "missiles",
               "lock_t", "locked", "alive", "respawn", "invuln", "hit_flash", "shield_flash",
               "shake", "kills", "boosting", "missile_warning", "oob", "bot")


def snapshot(g, full_asteroids):
    d = {"t": "snap",
         "state": g.state, "st": round(g.state_time, 3), "time": round(g.time, 3),
         "paused": g.paused,
         "winner": -1 if g.winner is None else g.winner.team,
         "feed": [[m, list(c), round(a, 2)] for m, c, a in g.feed],
         "ships": [], "lasers": [], "missiles": [], "lights": []}
    for s in g.ships:
        e = {k: _jsonable(getattr(s, k)) for k in SHIP_FIELDS}
        e["pos"] = _jsonable(s.pos)
        e["vel"] = _jsonable(s.vel)
        e["R"] = np.round(s.R.astype(float), 4).ravel().tolist()
        d["ships"].append(e)
    for L in g.lasers:
        d["lasers"].append(_jsonable([*L.pos, *L.vel, L.owner.team]))
    for m in g.missiles:
        d["missiles"].append(_jsonable([*m.pos, *m.dir, m.speed, m.owner.team,
                                        -1 if m.target is None else m.target.team]))
    for L in g.lights:
        d["lights"].append(_jsonable([*L.pos, *L.col, L.rad, L.life, L.max_life]))
    if full_asteroids:
        d["ast"] = {k: _jsonable(getattr(g, k)) for k in
                    ("ast_pos", "ast_rad", "ast_vel", "ast_axis", "ast_angle", "ast_spin", "ast_var")}
    fx = g.particles.log if hasattr(g.particles, "log") else []
    d["fx"] = fx
    if hasattr(g.particles, "log"):
        g.particles.log = []
    return d


def apply_snapshot(g, d):
    g.state, g.state_time, g.time = d["state"], d["st"], d["time"]
    g.paused = d["paused"]
    g.winner = None if d["winner"] < 0 else g.ships[d["winner"]]
    g.feed = [(m, tuple(c), a) for m, c, a in d["feed"]]
    for s, e in zip(g.ships, d["ships"]):
        for k in SHIP_FIELDS:
            setattr(s, k, e[k])
        s.pos = np.array(e["pos"], F32)
        s.vel = np.array(e["vel"], F32)
        s.R = np.array(e["R"], F32).reshape(3, 3)
    ships = g.ships
    g.lasers = [Laser(np.array(v[0:3], F32), np.array(v[3:6], F32), ships[int(v[6])]) for v in d["lasers"]]
    ms = []
    for v in d["missiles"]:
        m = Missile(np.array(v[0:3], F32), np.array(v[3:6], F32), ships[int(v[7])],
                    None if v[8] < 0 else ships[int(v[8])])
        m.speed = v[6]
        ms.append(m)
    g.missiles = ms
    g.lights = [Light(np.array(v[0:3], F32), v[3:6], v[6], v[7]) for v in d["lights"]]
    for L, v in zip(g.lights, d["lights"]):
        L.max_life = v[8]
    if "ast" in d:
        a = d["ast"]
        g.ast_pos = np.array(a["ast_pos"], F32).reshape(-1, 3)
        g.ast_rad = np.array(a["ast_rad"], F32)
        g.ast_vel = np.array(a["ast_vel"], F32).reshape(-1, 3)
        g.ast_axis = np.array(a["ast_axis"], F32).reshape(-1, 3)
        g.ast_angle = np.array(a["ast_angle"], F32)
        g.ast_spin = np.array(a["ast_spin"], F32)
        g.ast_var = np.array(a["ast_var"], np.int64)
        g.ast_hp = np.zeros(len(g.ast_rad), F32)
    for n, pos, kw in d["fx"]:                      # replay visual effects locally
        g.particles.emit(n, pos, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in kw.items()})


def client_tick(g, dt):
    """Between snapshots: move things along so motion looks smooth."""
    g.time += dt
    if g.state == "countdown" or g.state == "play":
        g.state_time -= dt
    else:
        g.state_time += dt
    if g.paused:
        return
    for s in g.ships:
        if s.alive:
            s.pos = s.pos + s.vel * dt
    for L in g.lasers:
        L.pos = L.pos + L.vel * dt
    for m in g.missiles:
        m.pos = m.pos + m.dir * m.speed * dt
    if len(g.ast_rad):
        g.ast_pos += g.ast_vel * dt
        g.ast_angle += g.ast_spin * dt
    g.particles.update(dt)
    for L in g.lights:
        L.life -= dt
    g.lights = [L for L in g.lights if L.life > 0]
    g.feed = [(m, c, a - dt) for m, c, a in g.feed if a - dt > 0]

"""
=====================================================================
  VOID STRIKE  -  3D space dogfight  (Python + modern OpenGL 3.3)
=====================================================================
  Install:  pip install -r requirements.txt
  Run:      python main.py              -> start menu
            python main.py --host       -> host a LAN game straight away
            python main.py --join IP    -> join a LAN game at that IP
            python main.py --split      -> split-screen on one PC

  MODES
    1  Split-screen : 2 players, 1 PC
    2  Host         : this PC is BLUE and runs the game
    3  Join         : this PC is ORANGE and connects to the host

  GLFW only opens the window and reads the keyboard.
  Everything on screen is drawn by our own OpenGL code and shaders.
=====================================================================
"""
import sys
import time
import glfw
from OpenGL.GL import *

import meshes
import procgen
import net
from game import Game, BLUE, ORANGE
from renderer import Renderer

WIN_W, WIN_H = 1600, 900

KEYS = [
    {"pitch": ([glfw.KEY_W], [glfw.KEY_S]), "yaw": ([glfw.KEY_A], [glfw.KEY_D]),
     "roll": ([glfw.KEY_E], [glfw.KEY_Q]), "boost": [glfw.KEY_LEFT_SHIFT],
     "fire": [glfw.KEY_SPACE], "missile": [glfw.KEY_F]},
    {"pitch": ([glfw.KEY_I, glfw.KEY_UP], [glfw.KEY_K, glfw.KEY_DOWN]),
     "yaw": ([glfw.KEY_J, glfw.KEY_LEFT], [glfw.KEY_L, glfw.KEY_RIGHT]),
     "roll": ([glfw.KEY_O], [glfw.KEY_U]), "boost": [glfw.KEY_RIGHT_SHIFT],
     "fire": [glfw.KEY_ENTER, glfw.KEY_KP_ENTER], "missile": [glfw.KEY_RIGHT_CONTROL, glfw.KEY_SLASH]},
]


# ------------------------------------------------------------------
#  INPUT
# ------------------------------------------------------------------
def read_keyboard(win, layout):
    down = lambda ks: any(glfw.get_key(win, k) == glfw.PRESS for k in ks)
    out = {}
    for name, keys in layout.items():
        if isinstance(keys, tuple):
            out[name] = float(down(keys[0])) - float(down(keys[1]))
        else:
            out[name] = float(down(keys))
    return out


def merge(*dicts):
    """Combine two key layouts: the strongest value wins."""
    out = {}
    for d in dicts:
        if not d:
            continue
        for k, v in d.items():
            if abs(v) > abs(out.get(k, 0.0)):
                out[k] = v
    for k in ("pitch", "yaw", "roll"):
        out[k] = max(-1.0, min(1.0, out.get(k, 0.0)))
    return out


def split_inputs(win):
    """Split-screen: each player has their own keys."""
    return [read_keyboard(win, KEYS[0]), read_keyboard(win, KEYS[1])]


def solo_input(win):
    """Network play: one player per PC, so BOTH key layouts control you."""
    return merge(read_keyboard(win, KEYS[0]), read_keyboard(win, KEYS[1]))


# ------------------------------------------------------------------
#  APPLICATION (menu + the three play modes)
# ------------------------------------------------------------------
class App:
    def __init__(self, win, game, renderer):
        self.win, self.game, self.r = win, game, renderer
        self.mode = "menu"
        self.message = ""
        self.ip_text = ""
        self.host = None
        self.client = None
        self.connect_to = None
        self.prev_state = None

    # ---------------- mode switches ----------------
    def to_menu(self, message=""):
        if self.host:
            self.host.close()
        if self.client:
            self.client.close()
        self.host = self.client = None
        self.game.particle_factory = net.Particles
        self.game.ships[1].bot = False
        self.game.new_match()
        self.mode, self.message = "menu", message
        self.r.show_help = True

    def start_split(self):
        self.game.new_match()
        self.mode = "split"
        self.r.net_label = "SPLIT-SCREEN"
        self.r.show_help = True

    def start_host(self):
        try:
            self.host = net.Host()
        except OSError as e:
            self.message = f"COULD NOT HOST: PORT {net.GAME_PORT} BUSY ({e.errno})"
            return
        self.game.particle_factory = net.RecordingParticles
        self.game.new_match()
        self.had_client = False
        self.mode = "host"
        self.r.net_label = "HOST"
        self.r.show_help = True

    def start_join(self, ip=""):
        self.mode, self.ip_text, self.message = "join", ip, ""
        self.skip_char = True            # the '3' that opened this screen is not part of the IP
        if ip:
            self.connect_to = ip

    def do_connect(self, ip):
        try:
            self.client = net.Client(ip)
        except OSError:
            self.mode = "join"
            self.message = f"NO GAME FOUND AT {ip}"
            return
        self.game.new_match()
        self.mode = "client"
        self.r.net_label = f"CONNECTED TO {ip}"
        self.r.show_help = True

    # ---------------- keyboard ----------------
    def on_key(self, key, action):
        if action != glfw.PRESS:
            return
        g = self.game
        if key == glfw.KEY_ESCAPE:
            if self.mode == "menu":
                glfw.set_window_should_close(self.win, True)
            else:
                self.to_menu()
            return
        if self.mode == "menu":
            if key in (glfw.KEY_1, glfw.KEY_KP_1):
                self.start_split()
            elif key in (glfw.KEY_2, glfw.KEY_KP_2):
                self.start_host()
            elif key in (glfw.KEY_3, glfw.KEY_KP_3):
                self.start_join()
            return
        if self.mode == "join":
            if key == glfw.KEY_BACKSPACE:
                self.ip_text = self.ip_text[:-1]
            elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER) and self.ip_text:
                self.connect_to = self.ip_text
            return
        if key == glfw.KEY_TAB:
            self.r.show_help = not self.r.show_help
        elif key == glfw.KEY_P:
            if self.mode == "client":
                self.client.send_command("pause")
            else:
                g.paused = not g.paused
        elif key == glfw.KEY_N:
            if self.mode == "client":
                self.client.send_command("new")
            elif self.mode == "split" or (self.mode == "host" and g.state == "over"):
                g.new_match()
        elif key == glfw.KEY_B and self.mode == "split":
            g.ships[1].bot = not g.ships[1].bot

    def on_char(self, cp):
        if getattr(self, "skip_char", False):
            self.skip_char = False
            return
        if self.mode == "join":
            ch = chr(cp)
            if (ch.isdigit() or ch == ".") and len(self.ip_text) < 15:
                self.ip_text += ch

    # ---------------- one frame ----------------
    def frame(self, dt, w, h):
        g, r = self.game, self.r
        if self.prev_state == "countdown" and g.state == "play":
            r.show_help = False                      # hide help when the fight starts
        self.prev_state = g.state

        if self.mode == "menu":
            lines = [("VOID STRIKE", (0.5, 0.85, 1, 1), 3.4),
                     ("3D SPACE DOGFIGHT  -  PYTHON + OPENGL", (1, 1, 1, 1), 1.3),
                     ("", (1, 1, 1, 1), 1.0),
                     ("1   SPLIT-SCREEN   (2 PLAYERS ON THIS PC)", (1, 1, 1, 1), 1.5),
                     ("2   HOST NETWORK GAME   (THIS PC = BLUE)", (0.45, 0.75, 1, 1), 1.5),
                     ("3   JOIN NETWORK GAME   (THIS PC = ORANGE)", (1, 0.6, 0.3, 1), 1.5),
                     ("", (1, 1, 1, 1), 1.0),
                     ("BOTH PCS MUST BE ON THE SAME WI-FI / LAN", (0.7, 0.7, 0.7, 1), 1.0),
                     ("ESC QUIT", (0.7, 0.7, 0.7, 1), 1.0)]
            if self.message:
                lines += [("", (1, 1, 1, 1), 0.6), (self.message, (1, 0.4, 0.3, 1), 1.2)]
            r.render(w, h, dt, players=(0,), overlay=lines)

        elif self.mode == "split":
            g.update(dt, split_inputs(self.win))
            r.render(w, h, dt, players=(0, 1))

        elif self.mode == "host":
            host = self.host
            host.poll()
            if self.had_client and not host.connected:   # player 2 left (noticed while
                self.had_client = False                  # reading OR sending)
                g.new_match()                            # -> fresh match for the next player
                self.message = "PLAYER 2 LEFT - WAITING FOR A NEW PLAYER"
            if not host.connected:
                lines = [("HOSTING  -  WAITING FOR PLAYER 2", (0.45, 0.75, 1, 1), 2.0),
                         ("", (1, 1, 1, 1), 0.6),
                         (f"YOUR IP:  {host.ip}", (1, 1, 0.6, 1), 2.4),
                         (("IF THAT FAILS TRY:  " + "   ".join(host.ips[1:4])) if len(host.ips) > 1 else "",
                          (0.9, 0.9, 0.6, 1), 1.0),
                         ("", (1, 1, 1, 1), 0.6),
                         ("ON THE OTHER PC: RUN THE GAME AND PRESS 3 (JOIN).", (1, 1, 1, 1), 1.1),
                         ("THEN TYPE THE IP ABOVE AND PRESS ENTER.", (1, 1, 1, 1), 1.1),
                         ("IF WINDOWS ASKS ABOUT THE FIREWALL, CLICK ALLOW.", (0.8, 0.8, 0.8, 1), 1.0),
                         ("", (1, 1, 1, 1), 0.6),
                         ("ESC BACK TO MENU", (0.7, 0.7, 0.7, 1), 1.0)]
                if self.message:
                    lines.insert(1, (self.message, (1, 0.4, 0.3, 1), 1.2))
                r.render(w, h, dt, players=(0,), overlay=lines)
                return
            if not self.had_client:                      # a player just joined
                self.had_client = True
                self.message = ""
                host.commands.clear()
            for c in host.commands:                   # requests from player 2
                if c == "pause":
                    g.paused = not g.paused
                elif c == "new" and g.state == "over":
                    g.new_match()
            host.commands.clear()
            g.update(dt, [solo_input(self.win), host.remote_input])
            r.render(w, h, dt, players=(0,))
            host.send_snapshot(g)

        elif self.mode == "join":
            if self.connect_to:                       # connect (after drawing once)
                ip, self.connect_to = self.connect_to, None
                r.render(w, h, dt, players=(0,), overlay=[(f"CONNECTING TO {ip} ...", (1, 1, 1, 1), 2.0)])
                glfw.swap_buffers(self.win)
                self.do_connect(ip)
                return
            cursor = "-" if int(time.time() * 2) % 2 else " "
            lines = [("JOIN NETWORK GAME", (1, 0.6, 0.3, 1), 2.2),
                     ("", (1, 1, 1, 1), 0.6),
                     ("TYPE THE IP SHOWN ON THE HOST PC:", (0.8, 0.8, 0.8, 1), 1.1),
                     (f"{self.ip_text}{cursor}", (1, 1, 0.6, 1), 2.6),
                     ("", (1, 1, 1, 1), 0.6),
                     ("ENTER CONNECT   BACKSPACE DELETE   ESC BACK", (0.7, 0.7, 0.7, 1), 1.0)]
            if self.message:
                lines += [("", (1, 1, 1, 1), 0.6), (self.message, (1, 0.4, 0.3, 1), 1.2)]
            r.render(w, h, dt, players=(0,), overlay=lines)

        elif self.mode == "client":
            c = self.client
            c.poll(g)
            if not c.connected:
                self.to_menu("CONNECTION TO HOST LOST")
                return
            if c.got_snapshot:
                net.client_tick(g, dt)
            c.send_input(solo_input(self.win))
            overlay = None if c.got_snapshot else [("CONNECTED  -  WAITING FOR HOST...", (1, 1, 1, 1), 2.0)]
            r.render(w, h, dt, players=(c.team,), overlay=overlay)


# ------------------------------------------------------------------
def main():
    if not glfw.init():
        sys.exit("Could not initialise GLFW")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    win = glfw.create_window(WIN_W, WIN_H, "Void Strike - Python + OpenGL", None, None)
    if not win:
        glfw.terminate()
        sys.exit("Could not create an OpenGL 3.3 window (update your graphics driver)")
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    print("OpenGL", glGetString(GL_VERSION).decode(), "|", glGetString(GL_RENDERER).decode())
    print("Generating space... (a few seconds)")

    ships, guns = [], None
    for col in (BLUE, ORANGE):
        v, i, nozzles, guns = procgen.fighter_mesh(col)
        ships.append(meshes.Mesh(v, i))
    game = Game(guns)
    renderer = Renderer(game, ships)
    app = App(win, game, renderer)

    args = sys.argv[1:]
    if "--split" in args:
        app.start_split()
    elif "--host" in args:
        app.start_host()
    elif "--join" in args:
        k = args.index("--join")
        app.start_join(args[k + 1] if k + 1 < len(args) else "")

    glfw.set_key_callback(win, lambda w, key, sc, action, mods: app.on_key(key, action))
    glfw.set_char_callback(win, lambda w, cp: app.on_char(cp))

    last = glfw.get_time()
    while not glfw.window_should_close(win):
        now = glfw.get_time()
        dt = min(now - last, 0.05)
        last = now
        w, h = glfw.get_framebuffer_size(win)
        if w > 0 and h > 0:
            app.frame(dt, w, h)
        glfw.swap_buffers(win)
        glfw.poll_events()
    app.to_menu()
    glfw.terminate()


if __name__ == "__main__":
    main()

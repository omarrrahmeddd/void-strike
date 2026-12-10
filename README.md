# 🚀 Void Strike

**A 3D space dogfight for 2 players, written in Python with modern OpenGL 3.3 (GLSL shaders). No game engine.**

Two fighter pilots duel inside an asteroid field next to a gas giant. Fly freely in 3D, shoot lasers, lock on with homing missiles, hide behind asteroids. **First to 5 kills wins.**

Play on **one PC** (split-screen) or on **two PCs** over the same Wi-Fi / LAN.

[![Gameplay demo](docs/demo.gif)](docs/demo.mp4)

---

## 🎥 Demo video

▶️ **[Watch the full demo video (MP4)](docs/demo.mp4)**: split-screen dogfight with lock-on and homing missiles, recorded on Windows.

<!--
  OPTIONAL - to make the video play INSIDE this README:
  1. Click the pencil icon (Edit) on this README on GitHub.
  2. Drag docs/demo.mp4 from your PC onto the line below this comment.
  3. Click "Commit changes".
-->

---

## 📸 Screenshots

| Start menu | Help screen |
|---|---|
| ![Menu](docs/screenshots/menu.jpg) | ![Help](docs/screenshots/help.jpg) |
| **Dogfight (split-screen)** | **Network game (full screen per PC)** |
| ![Dogfight](docs/screenshots/dogfight.jpg) | ![Network](docs/screenshots/network_fullscreen.jpg) |
| **Host waiting for a player** | **Joining by IP** |
| ![Host](docs/screenshots/host_waiting.jpg) | ![Join](docs/screenshots/join_screen.jpg) |

---

## ⚙️ Requirements

- **Windows, Linux or macOS**
- **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/)). On Windows, tick **"Add python.exe to PATH"** when installing.
- A graphics card that supports **OpenGL 3.3** (any PC from roughly the last 10 years)

Libraries (installed automatically): `PyOpenGL`, `glfw`, `numpy`

---

## ▶️ Install and run

**Option A: double-click (Windows)**
1. Download this repository (**Code → Download ZIP**) and extract it.
2. Double-click **`START_GAME.bat`**. It installs the libraries and starts the game.

**Option B: terminal (any OS)**
```bash
git clone https://github.com/omarrrahmeddd/void-strike.git
cd void-strike
pip install -r requirements.txt
python main.py
```

The game takes a few seconds to start, because it generates the asteroids, textures and skybox with code.

---

## 🎮 How to play

### Goal
Destroy the other ship **5 times** before it destroys you. After being destroyed you respawn after 3 seconds, with a short spawn shield.

### Game modes (start menu)
| Key | Mode | Players |
|---|---|---|
| **1** | **Split-screen** | 2 players on one PC (press **B** to fight a bot instead) |
| **2** | **Host network game** | This PC is **Blue** and runs the game |
| **3** | **Join network game** | This PC is **Orange** and connects to the host |

### Controls

**Split-screen (one PC, two players):**

| Action | 🔵 Blue | 🟠 Orange |
|---|---|---|
| Pitch (nose up / down) | `W` / `S` | `I` / `K` or `↑` / `↓` |
| Turn left / right | `A` / `D` | `J` / `L` or `←` / `→` |
| Roll | `Q` / `E` | `U` / `O` |
| Boost | `Left Shift` | `Right Shift` |
| Fire lasers | `Space` | `Enter` |
| Fire missile | `F` | `Right Ctrl` or `/` |

**Network game (one player per PC):** both key layouts control your ship, so use whichever you like.

**General keys:**

| Key | Action |
|---|---|
| `Tab` | Show / hide the controls on screen |
| `P` | Pause |
| `N` | New match (after someone wins) |
| `B` | Turn the practice bot on/off (split-screen only) |
| `Esc` | Back to the menu / quit |

### Weapons
- **Lasers:** fast and accurate, but they **heat up**. Watch the **HEAT** bar. When it's full the guns overheat and stop for a moment.
- **Homing missiles:** you carry **3**, and 1 reloads every 7 seconds.
  1. Keep the enemy inside your view for **1 second** until the box turns red and shows **LOCKED**.
  2. Fire. The missile **follows** the enemy.
  3. Without a lock, it just flies straight.
  4. You can **dodge** an incoming missile by turning hard. A **MISSILE WARNING** appears when one is chasing you.

### Reading the screen (HUD)
| Element | Meaning |
|---|---|
| ✚ **Crosshair** | Where your guns aim |
| **Box around the enemy** | Enemy position and distance. It shrinks while locking and turns **red** when locked |
| ◇ **Diamond (lead pip)** | **Shoot here.** It predicts where the moving enemy will be when your lasers arrive |
| **Arrow on the screen edge** | Direction to the enemy when they're off-screen |
| **Radar** (bottom right) | Top-down view around you. Enemy dot, missiles in red, asteroids in grey. The line under a dot shows if it's above or below you |
| **SHIELD / HULL** | Shield absorbs damage first and recharges after 3 s without being hit. Hull at 0 = destroyed |
| **BOOST / HEAT** | Boost energy, laser heat |
| **Yellow "CENTRE" arrow** | You're near the edge of the combat zone. Turn back, or you take damage after 4 s outside |

### Tips
- Shoot at the **diamond**, not at the ship.
- **Asteroids** block lasers and missiles. Use them as cover, but crashing into them hurts.
- Shot asteroids **break into smaller rocks**.
- Use **boost** to escape or to close the distance quickly.

---

## 🌐 Playing on two PCs

1. Put both PCs on the **same network**. A **phone hotspot** works best, since university Wi-Fi often blocks PC-to-PC traffic.
2. **PC 1:** run the game → press **2** (Host). The screen shows **YOUR IP**, for example `192.168.43.25`.
   If Windows Firewall asks, tick both boxes and click **Allow access**.
3. **PC 2:** run the game → press **3** (Join) → type that IP → **Enter**.
4. The countdown starts on both screens. Fight!

**If PC 2 shows "NO GAME FOUND":**
- Try the other addresses listed under **"IF THAT FAILS TRY"** on PC 1.
- On PC 1, allow Python through the firewall: **Start → "Allow an app through Windows Firewall" → Change settings → tick Python (Private + Public)**.
- Make sure PC 1 is still on the *Waiting for player 2* screen.

Shortcuts: `python main.py --host`, `python main.py --join 192.168.43.25`, `python main.py --split`

---

## 🧠 Computer graphics techniques

| Technique | Where |
|---|---|
| Modern OpenGL 3.3 core profile: VAO / VBO / EBO, GLSL vertex + fragment shaders | `meshes.py`, `shaders.py` |
| Model / View / Projection matrices written by hand (`look_at`, `perspective`, `ortho`) | `mathutil.py` |
| Blinn-Phong lighting (ambient + diffuse + specular) and gamma correction | `shaders.py` |
| Dynamic point lights from explosions and laser hits | `shaders.py` |
| **Normal mapping** (tangent space / TBN matrix) on the ship hulls | `shaders.py`, `procgen.py` |
| **GPU instancing** (`glDrawElementsInstanced`) for the asteroid field and lasers | `meshes.py` |
| **Cubemap skybox** generated with 3D noise, plus a sun and stars | `procgen.py`, `shaders.py` |
| Procedural textures with mipmaps, triplanar mapping on asteroids | `procgen.py`, `shaders.py` |
| Procedural geometry: noise-shaped asteroids with craters, ships built from primitives | `procgen.py` |
| Particle system with alpha blending (smoke) and additive blending (fire) | `particles.py`, `renderer.py` |
| Split-screen (2 viewports), smoothed chase camera, camera shake | `renderer.py` |
| 6-DOF flight with rotation matrices | `game.py`, `mathutil.py` |
| 3D → 2D projection for the HUD (target box, lead pip, radar) | `renderer.py` |
| Collision detection: segment-sphere and sphere-sphere | `game.py` |

---

## 🌐 How the multiplayer works

- **Host-authoritative client/server:** the host runs the real game (physics, hits, scores).
- The client sends its **keyboard input** to the host every frame.
- The host sends back a **snapshot** of the world about 60 times per second, as length-prefixed **JSON over TCP** (port **50555**).
- Explosions and other effects are sent as small "emit" commands and recreated on the client, instead of sending thousands of particles.
- Between snapshots the client moves objects forward (`position += velocity × dt`) so motion stays smooth.

---

## 📁 Project structure

```
main.py          window, start menu, keyboard input, split / host / join modes
game.py          flight physics, weapons, missiles, asteroids, collisions, bot
renderer.py      3D drawing for each viewport + the HUD
shaders.py       GLSL shader programs
meshes.py        VAO/VBO/EBO meshes, instancing, shape builders
procgen.py       textures, normal map, skybox, asteroid and ship models (all made by code)
particles.py     particle system
net.py           LAN multiplayer (TCP client/server)
mathutil.py      matrices, rotations, vectors
font.py          pixel font for the HUD
START_GAME.bat   double-click launcher for Windows
```

No image or 3D model files are used. Everything is generated by code when the game starts.

---

## 👤 Author

**Omar Ahmed Ali**, Computer Engineering, AASTMT. Computer Graphics course project.

# Headless check of droplet_splash.py: step the fall and write a few frames.
import os

os.environ["DROPLET_HEADLESS"] = "1"

from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True,
        "width": 960,
        "height": 540,
        "renderer": "RaytracedLighting",
        "anti_aliasing": 0,
        "extra_args": ["--/exts/omni.services.transport.server.http/port=8111"],
    }
)

import math

import carb
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
from pxr import UsdGeom

from pathlib import Path
OUT = os.environ.get("DROPLET_OUT", str(Path(__file__).resolve().parents[2] / "droplet_out/impact_preview"))
SCRIPT = os.environ.get("DROPLET_SCRIPT", str(Path(__file__).with_name("droplet_splash.py")))
os.makedirs(OUT, exist_ok=True)

settings = carb.settings.get_settings()
settings.set("/physics/updateToUsd", True)
settings.set("/physics/updateVelocitiesToUsd", True)

for _ in range(5):
    simulation_app.update()

with open(SCRIPT, encoding="utf-8") as handle:
    exec(handle.read(), {"__name__": "__main__"})

stage = omni.usd.get_context().get_stage()
usd_path = os.path.join(OUT, "droplet_splash.usd")
stage.GetRootLayer().Export(usd_path)
print(f"wrote {usd_path}", flush=True)

instancer = UsdGeom.PointInstancer.Get(stage, "/World/droplet")
timeline = omni.timeline.get_timeline_interface()
timeline.set_current_time(0.0)
timeline.play()
simulation_app.update()

viewport = get_active_viewport()
shot_env = os.environ.get("DROPLET_SHOTS")
shots = tuple(float(item) for item in shot_env.split(",")) if shot_env else (0.02, 0.22, 0.34, 0.48, 0.70, 0.95, 1.25)
shot_i = 0
metrics = []
stuck = 0
last_t = -1.0

while simulation_app.is_running() and shot_i <= len(shots):
    simulation_app.update()
    t = timeline.get_current_time()
    if abs(t - last_t) < 1e-6:
        stuck += 1
        if stuck > 120:
            print(f"timeline stalled at {t:.3f}", flush=True)
            break
    else:
        stuck = 0
        last_t = t

    if shot_i < len(shots) and t + 1e-4 >= shots[shot_i]:
        pts = np.asarray(instancer.GetPositionsAttr().Get(), dtype=np.float64)
        radial = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        low = pts[pts[:, 2] < 0.08]
        crown = (pts[:, 2] > 0.10) & (radial > 0.06)
        ang = np.arctan2(pts[crown, 1], pts[crown, 0]) if crown.any() else np.zeros(0)
        hist = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0] if ang.size else []
        line = (
            f"t={t:.3f}s  z=[{pts[:, 2].min():.4f},{pts[:, 2].max():.4f}]  "
            f"spread={radial.max():.4f}m  "
            f"pool_center=({low[:, 0].mean():.4f},{low[:, 1].mean():.4f})  "
            f"crown={int(crown.sum())} hist={list(map(int, hist))}"
        )
        print(line, flush=True)
        metrics.append(line)
        frame_path = os.path.join(OUT, f"frame_{shot_i:02d}.png")
        if viewport is not None:
            timeline.pause()
            capture_viewport_to_file(viewport, frame_path)
            for _ in range(8):
                simulation_app.update()
            timeline.play()
            print(f"captured {frame_path}", flush=True)
        shot_i += 1

    if t > 1.7:
        break

with open(os.path.join(OUT, "metrics.txt"), "w", encoding="utf-8") as handle:
    handle.write("\n".join(metrics) + "\n")

print("run finished", flush=True)
timeline.stop()
simulation_app.close()

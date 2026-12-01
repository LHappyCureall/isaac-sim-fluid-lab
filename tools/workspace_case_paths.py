"""Resolve the explicitly relocated local scripts without changing published paths."""
from pathlib import Path


WATER = (
    "apply_water_material.py", "droplet_milkcrown.py", "droplet_milkcrown_newton.py",
    "droplet_milkcrown_newton_play.py", "droplet_milkcrown_newton_surface.py",
    "droplet_milkcrown_newton_view.py", "droplet_run.py", "droplet_splash.py",
)
RELOCATED = {name: "training_lab/water_droplets/" + name for name in WATER}
RELOCATED["robot_preview.py"] = "training_lab/robot_preview/robot_preview.py"


def workspace_file(root: Path, relative: str) -> Path:
    """Support both categorized and older flat source workspaces."""
    if relative in RELOCATED:
        destination = root / RELOCATED[relative]
        if destination.parent.is_dir():
            return destination
    return root / relative

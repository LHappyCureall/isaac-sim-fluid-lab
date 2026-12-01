"""Prepare the repository's official Panda USD using its existing local URDF importer."""
import asyncio
from pathlib import Path
import sys

from isaacsim import SimulationApp

if __name__=="__main__":
    app=SimulationApp({"headless":True})
    status=0
    try:
        root=Path(__file__).resolve().parents[2]
        sys.path.insert(0,str(root))
        sys.path.insert(0,str(root/"assets/robot_testtube_pour/scripts"))
        from robot import _offline_franka_asset
        task=asyncio.ensure_future(_offline_franka_asset())
        while not task.done():
            app.update()
        print("Panda USD:",task.result(),flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        status=1
    finally:
        app.close(exit_code=status)

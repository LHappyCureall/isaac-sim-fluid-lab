"""Load the OpenUSD libraries bundled with this Isaac Sim installation."""
import os
from pathlib import Path
import sys


def bootstrap(root):
    usd_ext, = (root/"extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext/"bin"
    # Python keeps DLL search directories active only while these handles live.
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir,root/"kit",root/"kit/python")]
    os.environ["PXR_PLUGINPATH_NAME"] = str(bin_dir/"usd")
    sys.path.insert(0,str(usd_ext))
    return handles

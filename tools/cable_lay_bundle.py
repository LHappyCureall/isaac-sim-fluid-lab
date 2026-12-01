"""Publication list for the qualified seabed cable lays.

The three simulation sources are copied from the workspace with the Isaac Sim
installation resolved at runtime. Measured pass/fail numbers are the record.
Random-reef policies and the separate grasp test are not in this list.
"""
import hashlib
import json
from pathlib import Path


WORKSPACE_FILES = (
    "projects/cable_lay_gully/lay_gully.py",
    "projects/cable_lay_gully/lay_cases.py",
    "projects/cable_lay_gully/add_g1.py",
)
PUBLISHED_PYTHON = tuple(WORKSPACE_FILES)
RESULT = "results/cable_lay_20261201.json"
DOC = "docs/CABLE_LAY_20261201.md"
MANIFEST = "tools/cable_lay_20261201_manifest.json"
RECORD = {
    "date": "2026-12-01",
    "ship_speed_m_s": 0.45,
    "h1": "kinematic playback; hand joints disabled; not a learned locomotion or grasp policy",
    "gully": {
        "pass_rule": "unsupported span <= 2 m, bend radius >= 1.5 m, center gap <= 0.25 m",
        "constant": {"free_span_m": 10.89, "min_bend_radius_m": 24.10, "floor_gap_m": 2.75, "passed": False},
        "slack": {"slack_ratio": 1.25, "sheave_z_m": 1.15, "free_span_m": 0.00,
                  "min_bend_radius_m": 2.11, "floor_gap_m": 0.04, "passed": True},
    },
    "cases": {
        "pass_rule": "flat offset <= 0.30 m; reefs clearance >= 0.45 m and bend >= 1.5 m; slope and current stay in a 0.5 m corridor",
        "flat": {"max_offset_m": 0.211, "min_radius_m": 1.903, "passed": True},
        "reefs": {"clearance_m": 0.746, "min_radius_m": 1.532, "passed": True,
                  "path": "fixed 0.75 m sine around three fixed reefs"},
        "slope": {"max_offset_m": 0.160, "settle_drift_m": -0.001, "passed": True},
        "current": {"water_velocity_m_s": [0.0, 0.3, 0.0], "max_offset_m": 0.331,
                    "settle_drift_m": 0.001, "passed": True},
    },
    "omitted": "Later random-reef controllers and the fixed-joint grasp test are omitted because the laid cable or the body did not meet the stated bar.",
}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected cable publication anchor")
    return text.replace(old, new, 1)


def public_python(name, data):
    src = data.decode("utf-8-sig").replace("\r\n", "\n")
    if name.endswith("lay_gully.py"):
        src = replace_once(
            src,
            """    usd_ext, = (ROOT / "extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext / "bin"
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir, ROOT / "kit", ROOT / "kit" / "python")]""",
            """    from lab_paths import require_isaac_sim_root
    sdk = require_isaac_sim_root()
    usd_ext, = (sdk / "extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext / "bin"
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir, sdk / "kit", sdk / "kit" / "python")]""")
    elif name.endswith("add_g1.py"):
        src = replace_once(
            src,
            "The laid cable on the seabed stays as simulated.",
            "The laid cable on the seabed stays as simulated. The H1 walk is authored joint poses, not a learned policy.")
        src = replace_once(src, "sys.path.insert(0, str(HERE))",
                           "sys.path.insert(0, str(ROOT))\nsys.path.insert(0, str(HERE))")
        src = replace_once(
            src,
            'H1_USD = ROOT / "assets/isaac_6.2/Isaac/Robots/Unitree/H1/h1.usd"\n',
            '''def h1_usd():
    """Unitree H1 from the Isaac Sim asset pack. This repo does not vendor the model."""
    from lab_paths import require_isaac_sim_root
    return require_isaac_sim_root() / "assets/isaac_6.2/Isaac/Robots/Unitree/H1/h1.usd"


''')
        src = replace_once(
            src,
            """    usd_ext, = (ROOT / "extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext / "bin"
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir, ROOT / "kit", ROOT / "kit" / "python")]""",
            """    from lab_paths import require_isaac_sim_root
    sdk = require_isaac_sim_root()
    usd_ext, = (sdk / "extscache").glob("omni.usd.libs-*")
    bin_dir = usd_ext / "bin"
    handles = [os.add_dll_directory(str(path)) for path in (bin_dir, sdk / "kit", sdk / "kit" / "python")]""")
        src = replace_once(src, "Usd.Stage.Open(str(H1_USD))", "Usd.Stage.Open(str(h1_usd()))")
        src = replace_once(src, "os.path.relpath(H1_USD, dest.parent)", "os.path.relpath(h1_usd(), dest.parent)")
    elif name.endswith("lay_cases.py"):
        src = replace_once(
            src,
            "H1 walks that path with the reserve in its hands.",
            "H1 walks that path with the reserve in its hands. The robot poses are kinematic.")
        src = replace_once(src, "CROUCH, H1_USD, ROBOT, bootstrap,", "CROUCH, h1_usd, ROBOT, bootstrap,")
        src = replace_once(src, "os.path.relpath(H1_USD, dest.parent)", "os.path.relpath(h1_usd(), dest.parent)")
    else:
        raise ValueError("Unknown cable source: " + name)
    if "C:\\" in src or "mathlab" in src or "AppData" in src:
        raise ValueError("Private path survived publication: " + name)
    compile(src, name, "exec")
    return src.rstrip().encode() + b"\n"


def document():
    return """# 海底铺缆

船速 0.45 m/s。单沟和另外四种海底是分开仿真的。场景里的宇树 H1 按时间摆好关节，手部关节已关掉。这不是学会的行走或抓握策略。

usd、逐步日志和机器人模型留在本地。后面随机礁的控制器和掌心固定关节测试没有放进来，因为铺下去的缆或机体没有达到原来的合格线。

## 单沟

沟宽约 8 m、深 2 m。合格：悬空不超过 2 m，弯曲半径不小于 1.5 m，沟心离底不超过 0.25 m。

匀速放缆、导缆口保持 3.2 m：悬空 10.89 m，弯曲半径 24.10 m，沟心离底 2.75 m，不合格。

沟上将放缆加快到船速的 1.25 倍，并把导缆口降到 1.15 m：悬空 0 m，弯曲半径 2.11 m，沟心离底 0.04 m，合格。

## 另外四种

| 工况 | 结果 |
| --- | --- |
| 平沙 | 横向偏离 0.211 m，弯曲半径 1.903 m，合格 |
| 三块礁 | 事先画的 0.75 m 正弦绕过固定礁位。离礁心 0.746 m，弯曲半径 1.532 m，合格 |
| 15° 横坡 | 偏离 0.160 m，停船后侧向漂移 -0.001 m，合格 |
| 0.3 m/s 横流 | 偏离 0.331 m，停船后漂移 0.001 m，合格 |

源码在 `projects/cable_lay_gully/`。运行前设置 `ISAAC_SIM_ROOT`。输出写到本仓库的 `droplet_out/cable_lay_gully/`，该目录不进入版本管理。H1 模型使用 Isaac Sim 资源包里的 `h1.usd`，不随本仓库发布。

```powershell
$env:ISAAC_SIM_ROOT = "C:\\path\\to\\isaac-sim"
& "$env:ISAAC_SIM_ROOT\\kit\\python\\python.exe" -B -u projects/cable_lay_gully/lay_gully.py
& "$env:ISAAC_SIM_ROOT\\kit\\python\\python.exe" -B -u projects/cable_lay_gully/lay_cases.py
& "$env:ISAAC_SIM_ROOT\\kit\\python\\python.exe" -B -u projects/cable_lay_gully/add_g1.py
```

数字见 [精选结果](../results/cable_lay_20261201.json)。
"""


def collect(root):
    inputs = {}
    for name in WORKSPACE_FILES:
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Outside cable publication source root: " + name)
        inputs[name] = path.read_bytes()
    output = {name: public_python(name, inputs[name]) for name in PUBLISHED_PYTHON}
    output[RESULT] = encoded(RECORD)
    output[DOC] = document().replace("\r\n", "\n").rstrip().encode() + b"\n"
    return inputs, output


def write_tree(root, project):
    inputs, output = collect(root)
    for name, blob in output.items():
        dest = project / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
    manifest = {
        "inputs": {name: digest(raw) for name, raw in inputs.items()},
        "published": {name: digest(raw) for name, raw in output.items()},
    }
    (project / MANIFEST).write_bytes(encoded(manifest))
    return manifest


def check(project):
    manifest = json.loads((project / MANIFEST).read_text(encoding="utf8"))
    expected = {*PUBLISHED_PYTHON, RESULT, DOC}
    if set(manifest["published"]) != expected or set(manifest["inputs"]) != set(WORKSPACE_FILES):
        raise ValueError("Incomplete cable publication list")
    record = json.loads((project / RESULT).read_text(encoding="utf8"))
    if (record["gully"]["slack"]["passed"] is not True or record["gully"]["constant"]["passed"] is not False
            or record["gully"]["slack"]["free_span_m"] != 0.0
            or any(record["cases"][name]["passed"] is not True for name in ("flat", "reefs", "slope", "current"))):
        raise ValueError("Cable record does not match the qualified cases")
    if "random" in json.dumps(record).lower() and "omitted" not in record:
        raise ValueError("Cable record must keep the omitted-policy note")
    for name, sha in manifest["published"].items():
        data = (project / name).read_bytes().replace(b"\r\n", b"\n")
        if digest(data) != sha:
            raise ValueError("Published cable file differs: " + name)
        if name.endswith(".py"):
            compile(data, name, "exec")
            text = data.decode("utf-8")
            if "C:\\" in text or "mathlab" in text or "AppData" in text:
                raise ValueError("Private path in published cable source: " + name)

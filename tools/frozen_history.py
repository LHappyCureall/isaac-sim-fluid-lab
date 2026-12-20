"""Explicitly read-only verification of already-published November/December studies.

The two pins for each group cover the public archive and the surviving local
evidence, respectively. Neither pin authenticates a missing trace. This module
does not derive any publishable bytes, write files, or refresh its own pins.
"""
import hashlib
import importlib
import json
import stat

import case_catalog_bundle as catalog
from workspace_case_paths import workspace_file


# Public files were reviewed at 2458f7f. Local pins describe the retained files
# after the December cleanup. Never learn replacement hashes during a sync.
PINS = {
    "fine_v9": (
        "de2f0d53392a0c50082bbacd3e2642a34b5b79df9e2f63aa7ea4111e7a4c35ab",
        "aa6524772d2f28359003173e53c2b8bb877706f5a8ffd05a434fcaf9fd5c70f8",
    ),
    "adaptive_response": (
        "faca87fd09e6f0af6530a24a1ff6735c03496bbee44de13dc013d968e9dceeb6",
        "55acd566b42d4d10a8a37023e2f2beb8d8f3efe30bb96e5390288f70c392337a",
    ),
    "easy20": (
        "6df35fad45b49f2f0f2d172789197287719103f7ba76c2dbd9e381c454582df4",
        "32f25d505a31c2cafc6f075f53d2593b54d2e82ac2fa6348ae99f7c040a766fe",
    ),
    "refine20": (
        "e1c297fe386553ed97c2dee510a9cc64c434eeee8f6b35dfd723c8fd81c75692",
        "a6add6568fa53376915b89b7161610bf93f3375f830131b94f4234d660444358",
    ),
    "retry20": (
        "e07dd081fa22e5bbe563a2ac00f151cfd16e6dbaca2b690ab4cf6013bb5f81e6",
        "5d4c78baa6f2b0461a4cff5362b3cdc18aa42ced91984dd862d1ca791c60d9f0",
    ),
    "retry3040": (
        "e17714022135dd809cce58f6eabf331406f77b6d7bb1631dde28bf084e700e62",
        "525f270cab03045c22f63cf0c8199a7e995accef24fbe82e575e449f44730347",
    ),
    "first40": (
        "05d4351897be6d2a1b468f5d70a419d6abedc9755e382de04233dbc23716761f",
        "f76acde50adaeb54a5f3728aea7797ead17ae2ffe6d3229c96195dd1517b149b",
    ),
    "coarse40": (
        "07f3f19b680b626172f45b0e90204c26b8c2122d5710b01ab00022b8598f8181",
        "f5579b33e9591497221a06b97c12d286e83fc4b70d534f2dd01d1cae6b66660d",
    ),
    "balanced40": (
        "c0ba0fcdba0cc102a7b850a9cb6b339c7dac3962ab84928516adbe136238bc1d",
        "11455655e0dadaa5f2b4b0c7dde30976e8d7022ee952f402033eef7831eb8fd1",
    ),
    "upstream40": (
        "bd0e2459846e0dfe281dc9f630cdea7c8097940a323f6fceadd23629ec156d0f",
        "f3aaa0cd06002d7519c6c4a90fe086f2c5e8d17a00e263c70abd4d29ac458afa",
    ),
}
# The old Windows checkout has CRLF only in results/fine_v9_20261127.json.
# Pin that exact tree separately. Never normalize SHA-bound files on read.
V9_WINDOWS_SHA = "3e32c6626655d94c7adc003bf49fd43e876eb466b517b46d1099743371026f61"
CATALOG_SHA = "2f11804cfd2829279f0b18e5dd3814c6648cadd58581cc7629c58a475de01af1"
UPSTREAM = "droplet_out/pour_policy_upstream40/"
UPSTREAM_INPUTS = (
    "diagnostic_001", "gate10_001", "gate6_001", "gate8_001", "gentle30_001",
    "local29r8_001", "local29r8_seen_001", "phase1_audit.json", "phase1_finalization.json",
)


def _checked(base, name):
    path = base / name
    if not path.is_relative_to(base) or path.resolve(strict=True) != path:
        raise ValueError(f"Unsafe frozen history path: {name}")
    return path


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inventory(base, names):
    """Hash only explicitly named study roots. Nothing collected here is published."""
    entries = {}

    def visit(path):
        name = path.relative_to(base).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Link inside archived study: {name}")
        if stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                if child.name != "__pycache__" and child.suffix not in {".pyc", ".log"}:
                    visit(child)
        elif stat.S_ISREG(info.st_mode):
            entries[name] = _sha(path)
        else:
            raise ValueError(f"Expected an ordinary historical file: {name}")

    for name in names:
        visit(_checked(base, name))
    return entries


def _digest(entries):
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _study(name):
    if name == "fine_v9":
        import sync_from_workspace as sync
        images = ["docs/images/fine_v9_20261127_" + filename for filename in (
            "fine_training_curve.png", "fine_paired_errors.png", "fine_time_spill.png")]
        return [sync.FINE_PUBLIC, sync.FINE_REPORT, *images], [sync.FINE_RUN, *sync.FINE_TOOL_SOURCES], []

    bundle = importlib.import_module(name + "_bundle")
    published = [bundle.PUBLIC, bundle.REPORT, bundle.PLOT_PUBLIC]
    original = [bundle.RUN]
    checks = [bundle]
    if name == "adaptive_response":
        # V12 and V13 share a directory and V13 binds V12's source manifest.
        import prefix_calibration_bundle as prefix
        published.append(prefix.REPORT)
        original.extend([bundle.GOAL, bundle.FIT, bundle.PLOTS, prefix.RUN])
        checks.append(prefix)
    elif name == "upstream40":
        original.extend(UPSTREAM + item for item in UPSTREAM_INPUTS)
    return published, original, checks


def _verify_study(workspace, project, name):
    published, original, checks = _study(name)
    pinned_public, pinned_local = PINS[name]
    public = _inventory(project, published)
    allowed = {pinned_public, V9_WINDOWS_SHA} if name == "fine_v9" else {pinned_public}
    if _digest(public) not in allowed:
        raise ValueError(f"Published {name} differs from its frozen archive")
    if _digest(_inventory(workspace, original)) != pinned_local:
        raise ValueError(f"Retained {name} evidence changed or was restored; review before syncing")
    for bundle in checks:
        bundle.verify_public(project)
        manifest = getattr(bundle, "MANIFEST", bundle.PUBLIC + "source_manifest.json")
        for item in json.loads((project / manifest).read_bytes())["files"]:
            source = item["original_file"]
            # Runtime snapshots are already pinned inside the original run folders.
            if "posthoc" in item["role"] or item["role"] == "actual_frozen_configuration_or_plan":
                path = _checked(workspace, source)
            elif source == "fresh_seed_scan.json":
                path = _checked(workspace, bundle.HERE + source)
            else:
                continue
            if _sha(path) != item["original_sha256"]:
                raise ValueError(f"Frozen {name} input changed: {source}")
    return public


def _verify_catalog(workspace, project):
    # The five conveyor run journals and the old result are individually pinned.
    # Do not infer the number of previously unjournaled trials from empty folders.
    path = _checked(project, catalog.MANIFEST)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CATALOG_SHA:
        raise ValueError("Frozen inventory manifest changed")
    reference = json.loads(raw)
    for name, expected in reference["inputs"].items():
        path = _checked(workspace, workspace_file(workspace, name))
        if _sha(path) != expected:
            raise ValueError(f"Frozen inventory input changed: {name}")
        if name in catalog.CODE:
            transformed = catalog.public_source(name, path.read_bytes())
            if catalog.sha(transformed) != reference["published"][catalog.CODE[name]]:
                raise ValueError(f"Frozen inventory transformation changed: {name}")
        if name.startswith(catalog.LINE_RUN) and name.endswith("/episodes.jsonl"):
            if any(p.name.endswith(".jsonl.gz") for p in path.parent.iterdir()):
                raise ValueError("Conveyor trace files reappeared; review before syncing")
    for name, expected in reference["published"].items():
        if _sha(_checked(project, name)) != expected:
            raise ValueError(f"Published inventory file changed: {name}")
    return {catalog.MANIFEST: CATALOG_SHA, **reference["published"]}


def verify(workspace, project):
    locked = _verify_catalog(workspace, project)
    for name in PINS:
        locked.update(_verify_study(workspace, project, name))
    return locked


def writable_only(project, prepared, locked):
    """A shared destination must match the pin exactly and must never be written."""
    protected = {project / name: expected for name, expected in locked.items()}
    live = []
    for name, data in prepared:
        destination = (project / name).resolve()
        if destination not in protected:
            live.append((name, data))
        elif hashlib.sha256(data).hexdigest() != protected[destination]:
            raise ValueError(f"Proposed change to frozen history: {name}")
    return live

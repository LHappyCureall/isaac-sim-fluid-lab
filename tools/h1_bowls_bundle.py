"""Publish selected H1 bowl audits only. Never copy private run directories."""
import hashlib
import json
import re
from pathlib import Path

GUIDE = "docs/H1_BOWL_EVOLUTION.md"
RESULTS = "results/h1_bowl_evolution.json"
CHART = "docs/images/h1_bowl_p24_comparison.png"
RESULTS_SHA = "f7fe3efa1e6af7a05609c2a15baba521672122148bf27860468a1d2872c82adb"
GUIDE_SHA = "c09dca1cf8c5c62c8f4e80fb49400791c5d90f87f3cbc57e9c4aba34a7ead999"
CHART_SHA = "ca9c602ae140c6600775bd4eac6d2f0036a5b9077ef295706a59a1c4c12cf648"
# Version, verification date, local study, run, SHA-256 of the original audit.
# P4 hashes decision.json followed by the three pair files in batch order.
RUNS = (
    ("P4", "2026-12-26", "pose60", 2115298800, "1787be696217dd4859fd7e9c958a8385cd7c9c035f990756291baf89e9721103"),
    ("P5", "2026-12-26", "handoff60", 1963721000, "c46ac87948fbc902fb44c5d9a59f87c4e34550091cef00a7c70405677acb6341"),
    ("P6a", "2026-12-26", "support60", 1876152000, "b95b13b94391b59e3aaf5415cada0b19fd29d7ed3245a1054756ed4fb26077ba"),
    ("P6b", "2026-12-26", "support60", 1882576000, "b7d7743278fc248bd1ea0412101048a507fa17b9a871b22a45595509f7e8a91b"),
    ("P7", "2026-12-26", "blend60", 1853410000, "226a9f2f361adf8612068f3a03c89fb411eed3da58b767e011ead1fdc59b24e2"),
    ("P8", "2026-12-26", "threshold60", 1814380000, "cb2a81e2447bcd3fb8dee7448e85196413beb301dea01f480b0119df275810d1"),
    ("P9", "2026-12-26", "release60", 1774240000, "2410fc52e59b89f9137765a70ee82a532d4da3d3a6c08cb7b08cd1c37a3d758d"),
    ("P10", "2026-12-27", "staged60", 1734210000, "73acccfa44a4f177ad0d5129b70ee053ca699f72f9fa09eb1f21651afd6234d0"),
    ("P11", "2026-12-27", "pace60", 1694210000, "ddb003835953a67cb8665b3043411004d237ada9f34b0d3914ec8760f1a0e009"),
    ("P12", "2026-12-27", "forecast60", 1654210000, "f0d1b565bdcd3fe77000181d90700c7a131de7e7dd790ed521be3b37facc551a"),
    ("P13", "2026-12-28", "balance60", 1614210000, "c2a88a915cadae11670a27f05a01d80d4912b5e57d3eece7ba14ca8ad07d7f88"),
    ("P14", "2026-12-28", "guarded60", 1574210000, "844b17d192b4736a8596d9dd4a10d4eb7459435024ac59705894ecfbe10ed0ac"),
    ("P15", "2026-12-28", "approach60", 1534210000, "6638ec235741c5452915d197929ff69c81a0abbcfa0658ed8bf2c6a3d41feb85"),
    ("P16", "2026-12-28", "rebound60", 1494210000, "529110f5c7b4202deb20a1283f9bf23f90d135283997b14f23e4fd4fd292ba27"),
    ("P17", "2026-12-29", "ramp60", 1454210000, "7a00c2f37a9fb3ac1f7e164dbcf50a9cb28d4f2f1793076c1e527901b5c536f2"),
    ("P18", "2026-12-29", "extend60", 1414210000, "542cc4209bce2b00d709853a5f979a6146f760904ca9b425539c1d3f9a7b1a36"),
    ("P19", "2026-12-29", "bilateral60", 1374210000, "fbe289257a75b4811b6ed69dd87bb8ab0a1c65266a470156a4f7fd1c53b1912c"),
    ("P20", "2026-12-29", "continuity60", 1324210000, "3610a225d2815dd9838ccf166ceaf9341c57fc7496dcbfdbd3fa6c6713222e97"),
    ("P21", "2026-12-29", "recovery21_60", 1284210000, "78324a6227d5f9b639762991b19d8a03fafc9a6c23f5ca16f5ba70c024409b61"),
    ("P22", "2026-12-30", "adaptive22_60", 1234210000, "8cb5d9a2a023352cbec25d17f6d96c4b50a1deb76c11a2e9b76be191600c4343"),
    ("P23", "2026-12-30", "transfer23_60", 1184210000, "307516df3fec24a2633fc38ce1dad0c4f96135cbedc9ae17188bbba32d5f599b"),
    ("P24", "2026-12-30", "relief24_60", 1134210000, "4de55292e9a02f824d57539917bd09ab65ccd6e4f92d807aed8052e2b4575d2c"),
    ("P25", "2026-12-30", "preview25_60", 1084210000, "4fd3c536c078cb9bf5bb0e319ded0ea3033133790f7ac6979bbdf069f23cee60"),
    ("P26", "2026-12-30", "trim26_60", 1034210000, "4cd405a8c981604f0e33559f6a45d99cfed9c487fe1b726a0767fe7ab9bebb21"),
    ("P27", "2026-12-30", "handover27_60", 984210000, "0abd45af7f5e39612bf4603996cc1e03f58c2b9216c8edfb71cfd3249817510b"),
    ("P28", "2026-12-30", "adaptive28_60", 934210000, "ebc20b135351d0de85f5340adb0bcb2cd79c59481a5d523aa92625ac17e9ee97"),
    ("P29", "2026-12-31", "anticipate29_60", 884210000, "f99d7d5acdd6b055f303f6e972abe0245acbc4c04760dc42fca768e7ccd95ae2"),
)
FROZEN = {
    "P26": "7ac52f4847fa6823f2434813dfd9b4643b8d26fc93ac21602afc7adc85776a5b",
    "P27": "0e8aeab373d609bb1dd2e9e864943e037fc8715a58d4b1cb01bf8d16ba0d33fa",
    "P28": "63592e9f9d4ad13ce35006549d066d283b083f5aeef70602f8436487d774a8bd",
    "P29": "dc74d03c0de3e8ae40bcc7654a7cf5fba28545715e723114e074a9c9f5fd2038",
}
# Evidence cited only in the notes. These replays never increase the holdout count.
DIAGNOSTICS = {
    "handover27_replay/run_984210000/incidents.json": "d646e7c8b40d97efb8aed57722777c81460694ce6184884aac77ed448f83e1ef",
    "handover27_entry_probe/run_984210400/probe.json": "c632c582f8726fcb3f8ac91ed686275760c2fbe811b9cb704b2bc5acecd21f04",
    "adaptive28_middle_probe/run_934210400/probe.json": "34c4488e470b0d44c0c8098a4e21e1d4723678affe00dff274cfefae86da76e1",
    "anticipate29_support_probe/run_884210400/probe.json": "7b04a6648923af109aaec7cf24c339f59d6caae51c50c096758ff333ce3c796a",
}
P4 = ("random", "hard", "confirm")
EARLY = ("random", "confirm")
FRESH = tuple(f"fresh_{i:02d}" for i in range(1, 6))
COUNTS = ("strict", "stable", "thumb_over", "slip", "fell")
OLD_KEYS = {"thumb_over": "thumb", "slip": "slipped"}
BASELINES = {"P4": "original", "P5": "P4", "P6a": "P5", "P6b": "P5"}


def require(ok, context):
    if not ok:
        raise ValueError(f"H1 bowl archive mismatch: {context}")


def pinned(data, digest, label):
    require(hashlib.sha256(data).hexdigest() == digest, label)
    return data


def count(value, n):
    require(type(value) is int and 0 <= value <= n, "invalid count")
    return value


def arm_name(tag, arm):
    if arm == "current":
        return BASELINES[tag]
    if arm == "candidate":
        return tag
    if arm == "pressure" and tag == "P20":
        return "pressure"
    require(re.fullmatch(r"p[1-9][0-9]*", arm), "unknown comparison")
    return arm.upper()


def aggregate(tag, source, folder, repeat=False):
    prefix = "repeat_" if repeat else ""
    batches = P4 if tag == "P4" else EARLY if "random" in source[prefix + "splits"] else FRESH
    totals = source[prefix + "totals"] if tag != "P4" else None
    if totals is not None:
        require(tuple(source[prefix + "splits"]) == batches, tag)
        require(source["unseen_conditions"] == len(batches) * 60, tag)
    rows = {}
    for b in batches:
        path = folder / (b + ("_repeat" if repeat else "")) / "pair.json"
        pair = json.loads(path.read_bytes())
        for arm in (totals if totals is not None else ("current", "candidate")):
            label = arm_name(tag, arm)
            data = pair[arm]
            require(data["n"] == 60, (tag, b))
            row = rows.setdefault(label, {field: 0 for field in COUNTS} | {"strict_by_batch": []})
            for field in COUNTS:
                key = OLD_KEYS.get(field, field) if tag == "P4" else field
                value = count(data[key], 60)
                if totals is not None:
                    require(value == source[prefix + "splits"][b][arm][key], (tag, b, arm, key))
                row[field] += value
            row["strict_by_batch"].append(data["strict"])
    if totals is None:
        require(source["n"] == 180 and source["strict"] == rows[tag]["strict"], tag)
        require(rows[tag]["strict"] - rows["original"]["strict"] == source["strict_delta"], tag)
    else:
        for arm, total in totals.items():
            require(total["n"] == 60 * len(batches), tag)
            for field in COUNTS:
                require(total[field] == rows[arm_name(tag, arm)][field], (tag, arm, field))
    require(tag in rows and len(rows) > 1, tag)
    return {"batches": list(batches), "n_per_arm": 60 * len(batches), "arms": rows}


def verify_frozen_batches(folder, tag, seed, source):
    """Check the chosen arm and the original pass flags without exporting per-station data."""
    frozen = json.loads(pinned((folder / "frozen.json").read_bytes(), FROZEN[tag], tag))
    setup = json.loads((folder / "setup.json").read_bytes())
    idx = frozen["selected"]
    require(setup["run"] == seed and setup["policies"] == frozen["groups"], tag)
    require(setup["policies"][idx] == frozen["name"] == source["policy"], tag)
    require(setup["gains"][idx] == frozen["gains"] and source["deployed"] is False, tag)
    seeds = {name: seed + 100 + i for i, name in enumerate(FRESH)}
    require(tuple(setup["splits"]) == FRESH and setup["test_seeds"] == list(seeds.values()), tag)
    if tag == "P29":
        require(source["stress_conditions"] == 60, tag)
        seeds["stress"] = seed + 90
    for name, expected_seed in seeds.items():
        batch = folder / name
        pair = json.loads((batch / "pair.json").read_bytes())
        expected = source["stress"] if name == "stress" else source["splits"][name]
        require(pair == expected and pair["seed"] == expected_seed, (tag, name))
        for arm in source["totals"]:
            result = json.loads((batch / arm / "hf_result.json").read_bytes())
            # P28/P29 also record the settings after wrist adaptation.
            digest = pair["arm_inputs_sha256"][arm] if "arm_inputs_sha256" in pair else pair["matched_inputs_sha256"]
            require(result["seed"] == expected_seed and result["matched_inputs_sha256"] == digest, (tag, name, arm))
            flags = result["strict_pass"]
            require(len(flags) == 60 and all(type(v) is bool for v in flags), (tag, name, arm))
            require(sum(flags) == result["strict"] == pair[arm]["strict"], (tag, name, arm))
            require([i for i, ok in enumerate(flags) if not ok] == pair["failed"][arm], (tag, name, arm))
            require(result["stable_slot"] == pair[arm]["stable"], (tag, name, arm))


def summarize(root, record):
    tag, date, study, seed, sha = record
    folder = root / study / f"run_{seed}"
    raw = (folder / ("decision.json" if tag == "P4" else "summary.json")).read_bytes()
    extra = b"".join((folder / b / "pair.json").read_bytes() for b in P4) if tag == "P4" else b""
    pinned(raw + extra, sha, tag)
    source = json.loads(raw)
    policy = "per_order_selector" if tag == "P4" else source["policy"]
    require(policy == "trim_110" if tag == "P26" else re.fullmatch(r"[a-z_]{1,32}", policy), tag)
    if tag in FROZEN:
        verify_frozen_batches(folder, tag, seed, source)
    result = {"version": tag, "date": date, "candidate_setting": policy,
              **aggregate(tag, source, folder)}
    if tag == "P10":
        result["repeat_same_inputs"] = aggregate(tag, source, folder, True)["arms"]
    return result


def encode(runs):
    # One row per arm keeps the paired comparisons readable in a plain text diff.
    lines = ['{', '  "batch_size": 60,', '  "runs": [']
    for r in runs:
        lines.append('    {')
        for key, value in r.items():
            if key in ("arms", "repeat_same_inputs"):
                lines.append(f'      "{key}": {{')
                lines.append(",\n".join(f'        "{a}": {json.dumps(x)}' for a, x in value.items()))
                lines.append('      },')
            else:
                lines.append(f'      "{key}": {json.dumps(value)},')
        lines[-1] = lines[-1][:-1]
        lines.append('    },')
    lines[-1] = lines[-1][:-1]
    return ("\n".join(lines + ['  ]', '}', ''])).encode()


def prepare(workspace):
    root = Path(workspace) / "droplet_out/h1_kitchen/peak_ppo"
    notes = Path(workspace) / "training_lab/h1_kitchen/H1_BOWL_EVOLUTION.md"
    guide = pinned(notes.read_text(encoding="utf-8").encode(), GUIDE_SHA, GUIDE)
    chart = root / "relief24_60/run_1134210000/comparison.png"
    for relative, sha in DIAGNOSTICS.items():
        pinned((root / relative).read_bytes(), sha, relative)
    results = encode([summarize(root, record) for record in RUNS])
    return [(GUIDE, guide), (RESULTS, pinned(results, RESULTS_SHA, RESULTS)),
            (CHART, pinned(chart.read_bytes(), CHART_SHA, CHART))]


def check(repo):
    """Portable release check. No private inputs required."""
    pinned((repo / GUIDE).read_text(encoding="utf-8").encode(), GUIDE_SHA, GUIDE)
    pinned((repo / CHART).read_bytes(), CHART_SHA, CHART)
    data = json.loads(pinned((repo / RESULTS).read_text(encoding="utf-8").encode(), RESULTS_SHA, RESULTS))
    require(data["batch_size"] == 60, RESULTS)
    require([(r["version"], r["date"]) for r in data["runs"]] == [r[:2] for r in RUNS], RESULTS)
    for row in data["runs"]:
        n = row["n_per_arm"]
        require(n == 60 * len(row["batches"]), row["version"])
        for arm in [*row["arms"].values(), *row.get("repeat_same_inputs", {}).values()]:
            require(set(arm) == set(COUNTS) | {"strict_by_batch"}, RESULTS)
            for field in COUNTS:
                count(arm[field], n)
            require(len(arm["strict_by_batch"]) == len(row["batches"]), RESULTS)
            require(sum(count(v, 60) for v in arm["strict_by_batch"]) == arm["strict"], RESULTS)
    check_demo(repo, next(row for row in data["runs"] if row["version"] == "P24"))


def check_demo(repo, p24):
    """Validate the one approved clip separately from daily research exports."""
    path = repo / "results/h1_bowl_relief_p24_20261230.json"
    summary = json.loads(pinned(path.read_text(encoding="utf-8").encode(),
                                "a2cc036ca4f8af77e087c01dc0d2e23cb3ae0ca9c1f90f7da641987a9c785996", path))
    for arm, scores in p24["arms"].items():
        key = arm.lower() + "_strict"
        require(summary["totals"][key] == scores["strict"], key)
        require([b[key] for b in summary["paired_holdout"]] == scores["strict_by_batch"], key)
    for key, relative in (
        ("mp4_sha256", "docs/demos/h1_bowl_relief_p24.mp4"),
        ("preview_gif_sha256", "docs/demos/h1_bowl_relief_p24_preview.gif"),
        ("view_jpg_sha256", "docs/images/h1_bowl_relief_p24_view.jpg"),
    ):
        pinned((repo / relative).read_bytes(), summary["playback"][key], relative)

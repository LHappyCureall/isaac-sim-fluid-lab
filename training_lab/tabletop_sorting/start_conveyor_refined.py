"""Start a fresh conveyor outline round or reuse a specified physical collection."""
import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def collect():
    marker = "OUTLINE COLLECTION "
    directory = None
    count = 0
    cmd = [sys.executable, "-X", "utf8", "-B", "-u", str(HERE / "collect_conveyor_outlines.py")]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as job:
        for line in job.stdout:
            print(line, end="", flush=True)
            if line.startswith(marker):
                count += 1
                directory = Path(line[len(marker):].rstrip("\r\n"))
        status = job.wait()
    if status:
        raise SystemExit(status)
    if count != 1 or not directory.is_absolute() or not (directory / "summary.json").is_file():
        raise SystemExit("The collection did not report exactly one completed output directory.")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path,
                        help="Reuse a completed 264-piece source collection; the trainer verifies its recorded hashes.")
    args = parser.parse_args()
    directory = collect() if args.collection is None else args.collection.resolve()
    print("Training with collection:", directory, flush=True)
    return subprocess.call([sys.executable, "-X", "utf8", "-B", "-u",
                            str(HERE / "train_conveyor_refined.py"), "--collection", str(directory)])


if __name__ == "__main__":
    sys.exit(main())

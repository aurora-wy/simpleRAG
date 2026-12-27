"""Run from the cluster with python -B phase7a/start.py."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/phase7a"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT.parent/".phase7a.lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Phase 7A is already running.")
        with (OUT/"console.log").open("a",encoding="utf8") as log:
            for args in (["test_policy.py"], ["experiment.py","smoke"], ["experiment.py","all"]):
                cmd = [sys.executable,"-B","-u", "phase7a/"+args[0], *args[1:]]
                with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,encoding="utf8",errors="replace") as proc:
                    for line in proc.stdout:
                        print(line,end="",flush=True)
                        log.write(line)
                        log.flush()
                    if proc.wait():
                        raise SystemExit("Stopped. See runs/phase7a/console.log. Retry with the same command.")
        dest = ROOT/"phase7a_results.tar.gz"
        if dest.exists():
            dest = ROOT/datetime.now().strftime("phase7a_results_%Y%m%d_%H%M%S_%f.tar.gz")
        with tarfile.open(dest,"x:gz") as tar:
            for folder in (ROOT/"phase7a",OUT):
                for path in sorted(folder.rglob("*")):
                    if path.is_file() and "__pycache__" not in path.parts and not path.is_symlink():
                        tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
        with tarfile.open(dest,"r:gz") as tar:
            tar.getmember("runs/phase7a/overview.csv")
            tar.getmember("phase7a/solution.py")
        print("READY:",dest)


if __name__=="__main__":
    main()

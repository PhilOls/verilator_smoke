from __future__ import annotations
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

load_dotenv(override=True)
print(os.environ.get(key="LANGSMITH_PROJECT"))

BASE_DIR = Path("/home/philo/verilator_smoke")
SIM_BIN = BASE_DIR / "obj_dir" / "Vcounter"
HOLES1_JSON = BASE_DIR / "cov" / "fcov_holes1.json"
HOLES2_JSON = BASE_DIR / "cov" / "fcov_holes2.json"
CMD_FILE = BASE_DIR / "cmd.txt"
CMD_ORIG = BASE_DIR / "cmd.txt.orig"

llm = ChatOllama(model="gemma3:270m", temperature=0)
chain = llm

def hole_key(h: dict) -> tuple[str, str]:
    return (h.get("hierarchy", ""), h.get("bin", ""))


def load_holes(path: Path) -> tuple[int, set[tuple[str, str]], dict[tuple[str, str], dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    holes = data.get("holes", [])
    keys = {hole_key(h) for h in holes}
    by_key = {hole_key(h): h for h in holes}
    return int(data.get("hole_count", len(holes))), keys, by_key


def wait_for_fresh_file(path: Path, since_mtime: float, proc: subprocess.Popen, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            st = path.stat()
            if st.st_mtime >= since_mtime and st.st_size > 0:
                return
        if proc.poll() is not None:
            raise RuntimeError(f"Vcounter exited early with code {proc.returncode} before {path} appeared")
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def compose_cmd_file(holes1_path: Path, dest: Path, template: Path = CMD_ORIG) -> None:
    """Dedicated hook: currently copies cmd.txt.orig atomically; swap in AI logic later."""
    if not template.exists():
        raise FileNotFoundError(f"Missing template: {template}")
    tmp = dest.with_suffix(".txt.tmp")
    shutil.copyfile(template, tmp)
    os.replace(tmp, dest)  # atomic on POSIX/WSL2 same-filesystem

def main():
    print("Hello from verilator-smoke!")
    response = chain.invoke("Hello, how are you?")
    print(response)


def main() -> int:
    if not SIM_BIN.exists():
        print(f"Binary not found: {SIM_BIN} (run make first)", file=sys.stderr)
        return 2

    # Remove stale cmd.txt so we don't accidentally trigger before pass 1 finishes
    if CMD_FILE.exists():
        CMD_FILE.unlink()

    start_ts = time.time()
    proc = subprocess.Popen(
        [str(SIM_BIN)],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    try:
        wait_for_fresh_file(HOLES1_JSON, start_ts, proc)
        count1, keys1, meta1 = load_holes(HOLES1_JSON)
        print(f"[pass 1] {count1} coverage hole(s) in {HOLES1_JSON.name}")
        for k in sorted(keys1):
            print(f"  - {meta1[k]['bin']} ({meta1[k]['hierarchy']})")

        if count1 == 0:
            rc = proc.wait(timeout=30)
            print("No holes to close; simulation finished.")
            return rc

        # Wait briefly for Vcounter to enter wait_and_run_cmd_file, then drop cmd.txt atomically
        time.sleep(0.1)
        compose_cmd_file(HOLES1_JSON, CMD_FILE, CMD_ORIG)
        print(f"[loop] Composed {CMD_FILE.name} from {CMD_ORIG.name}")

        wait_for_fresh_file(HOLES2_JSON, start_ts, proc)
        rc = proc.wait(timeout=30)

        count2, keys2, _ = load_holes(HOLES2_JSON)
        removed = sorted(keys1 - keys2)
        remaining = sorted(keys2)

        print(f"[pass 2] {count2} coverage hole(s) remaining (rc={rc})")
        print(f"[diff] Removed {len(removed)} hole(s):")
        for k in removed:
            print(f"  + CLOSED: {meta1[k]['bin']} ({meta1[k]['hierarchy']})")
        if remaining:
            print("[diff] Still open:")
            for _, b in remaining:
                print(f"  ! OPEN:   {b}")

        return rc
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
        if proc.stdout:
            out = proc.stdout.read()
            if out:
                print("--- Vcounter output ---")
                print(out.rstrip())


if __name__ == "__main__":
    raise SystemExit(main())

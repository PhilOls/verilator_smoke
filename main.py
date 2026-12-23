from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langsmith import Client, traceable
from openai import APIConnectionError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field

load_dotenv(override=True)
print(os.environ.get(key="LANGSMITH_PROJECT"))

LS_CLIENT = Client()

BASE_DIR = Path("/home/philo/verilator_smoke")
SIM_BIN = BASE_DIR / "obj_dir" / "Vcounter"
COV_DIR = BASE_DIR / "cov"
ARCHIVE_DIR = COV_DIR / "history"
CMD_FILE = BASE_DIR / "cmd.txt"
CMD_FALLBACK = BASE_DIR / "cmd.txt.fallback"

COUNTER_SV = BASE_DIR / "counter.sv"
COUNTER_FCOV_SVH = BASE_DIR / "counter_fcov.svh"

VALID_CMD_RE = re.compile(r"^(?:exit|DONE|tick|set\s+(?:rst_n|en)\s+[01])$")
EXPAND_RE = re.compile(
    r"^(set\s+(?:rst_n|en)\s*[= ]?\s*[01]|tick)\s*(?:x|\*\s*|\s+times?\s*)(\d+)$",
    re.I,
)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent Verilator coverage driver.")
    parser.add_argument(
        "--rounds",
        type=int,
        default=8,
        help="Max rounds on the live DUT (default: 8; 0 = unlimited until 0 holes, exit, or Ctrl-C).",
    )
    parser.add_argument("--hint-level", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--model", type=str, default="gemma3:12b")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=("minimal", "low", "medium", "high"),
        default="medium",
        help="Reasoning effort for OpenAI reasoning models (default: medium).",
    )
    parser.add_argument("--num-ctx", type=int, default=2048)
    return parser.parse_args(argv)



class CmdPlan(BaseModel):
    cmds: list[str] = Field(
        description=(
            "Ordered simulator commands for THIS round on the live DUT. "
            "Each item must be 'set rst_n 0', 'set rst_n 1', 'set en 0', "
            "'set en 1', 'tick', or 'exit'."
        )
    )


def flush_langsmith_tracers(timeout: float | None = None) -> None:
    LS_CLIENT.flush(timeout=timeout)


def is_openai_model(model_name: str) -> bool:
    name = model_name.strip().lower()
    return name.startswith(("gpt-", "o1", "o3", "o4", "openai/"))


def build_structured_llm(
    model_name: str,
    temperature: float = 0.0,
    num_ctx: int = 2048,
    keep_alive: str = "10m",
    reasoning_effort: str = "medium",
):
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
    if is_openai_model(model_name):
        llm = ChatOpenAI(
            model=model_name,
            timeout=120.0,
            use_responses_api=True,
            reasoning={"effort": reasoning_effort},
        )
        return llm.with_structured_output(CmdPlan, method="json_schema", strict=True)

    llm = ChatOllama(
        model=model_name,
        temperature=temperature,
        num_ctx=num_ctx,
        keep_alive=keep_alive,
        client_kwargs={"timeout": timeout},
    )
    return llm.with_structured_output(CmdPlan, method="json_schema")


@traceable(run_type="llm", client=LS_CLIENT)
def _invoke_llm_once(
    structured_llm: Any,
    prompt: str,
    metadata: dict[str, Any],
) -> CmdPlan:
    return structured_llm.invoke(prompt, config={"metadata": metadata})


def invoke_with_retry(
    structured_llm: Any,
    prompt: str,
    run_config: dict[str, Any],
    retries: int = 2,
) -> CmdPlan:
    last_exc: Exception | None = None
    base_name = run_config.get("run_name", "llm_call")
    base_tags = list(run_config.get("tags", []))
    base_meta = dict(run_config.get("metadata", {}))

    for attempt in range(1, retries + 1):
        attempt_meta = {**base_meta, "attempt": attempt}
        try:
            return _invoke_llm_once(
                structured_llm,
                prompt,
                attempt_meta,
                langsmith_extra={
                    "name": f"{base_name}_try{attempt}",
                    "tags": [*base_tags, f"try:{attempt}"],
                    "metadata": attempt_meta,
                },
            )
        except (
            httpx.RemoteProtocolError,
            httpx.ConnectError,
            httpx.ReadError,
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
        ) as exc:
            last_exc = exc
            print(f"[warn] LLM transport error (try {attempt}/{retries}): {exc}")
            time.sleep(0.5 * attempt)
    assert last_exc is not None
    raise last_exc


def hole_key(h: dict[str, Any]) -> tuple[str, str]:
    return (h.get("hierarchy", ""), h.get("bin", ""))


def load_holes(
    path: Path,
) -> tuple[int, set[tuple[str, str]], dict[tuple[str, str], dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    holes = data.get("holes", [])
    keys = {hole_key(h) for h in holes}
    by_key = {hole_key(h): h for h in holes}
    return int(data.get("hole_count", len(holes))), keys, by_key


def archive_holes_file(src: Path, idx: int) -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    dst = ARCHIVE_DIR / f"fcov_holes{idx}.json"
    shutil.copyfile(src, dst)
    return dst


def print_hole_diff(
    label: str,
    prev_keys: set[tuple[str, str]],
    curr_keys: set[tuple[str, str]],
    meta: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    removed = sorted(prev_keys - curr_keys)
    added = sorted(curr_keys - prev_keys)
    remaining = sorted(curr_keys)

    print(f"[diff {label}] -{len(removed)} / +{len(added)} (open={len(remaining)})")
    for k in removed:
        h = meta.get(k, {})
        print(f"  + CLOSED: {h.get('bin', k[1])} ({h.get('hierarchy', k[0])})")
    for k in added:
        h = meta.get(k, {})
        print(f"  ~ REOPEN: {h.get('bin', k[1])} ({h.get('hierarchy', k[0])})")
    return removed, remaining


def clear_stale_cmd_files() -> None:
    for p in (CMD_FILE, CMD_FILE.with_suffix(".txt.tmp")):
        if p.exists():
            p.unlink()
            print(f"[prep] Removed stale {p.name}")


def clear_stale_cov_files(cov_dir: Path = COV_DIR) -> None:
    if not cov_dir.exists():
        return
    removed = 0
    for p in cov_dir.glob("fcov_holes*.json"):
        if p.is_file():
            p.unlink()
            removed += 1
    if removed:
        print(f"[prep] Removed {removed} stale fcov_holes*.json file(s) from {cov_dir}")


def holes_json_path(idx: int) -> Path:
    return COV_DIR / f"fcov_holes{idx}.json"


def wait_for_holes_file(
    path: Path,
    since_mtime: float,
    proc: subprocess.Popen[str],
    timeout: float = 120.0,
) -> bool:
    """Wait for sim_main.cpp to write fcov_holes<N>.json. Returns False if process exited."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            st = path.stat()
            if st.st_mtime >= since_mtime and st.st_size > 0:
                return True
        if proc.poll() is not None:
            return False
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def write_cmd_atomic(lines: list[str], dest: Path = CMD_FILE) -> None:
    tmp = dest.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, dest)


def wait_for_cmd_consumed(proc: subprocess.Popen[str], timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while CMD_FILE.exists() and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)


def normalize_cmd_lines(raw_text: str, max_repeat: int = 64) -> list[str]:
    out: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("```") or "|" in line:
            continue
        if line.lower() in {"exit", "done"}:
            return ["exit"]
        parts = (
            [p.strip() for p in line.split(" + ")]
            if " times" not in line.lower()
            else [line]
        )
        for part in parts:
            part = re.sub(r"\b(rst_n|en)\s*=\s*([01])\b", r"\1 \2", part)
            m = EXPAND_RE.match(part)
            if m:
                base = re.sub(
                    r"\b(rst_n|en)\s*=\s*([01])\b", r"\1 \2", m.group(1).strip()
                )
                n = min(int(m.group(2)), max_repeat)
                if VALID_CMD_RE.match(base) and base.lower() not in {"exit", "done"}:
                    out.extend([base] * n)
                continue
            if VALID_CMD_RE.match(part):
                out.append("exit" if part == "DONE" else part)
    return out


def ensure_tick_budget(cmds: list[str], min_ticks: int = 8, max_cmds: int = 64) -> list[str]:
    if cmds == ["exit"]:
        return cmds
    ticks = sum(1 for c in cmds if c == "tick")
    if ticks < min_ticks:
        cmds = [*cmds, *(["tick"] * (min_ticks - ticks))]
    return cmds[:max_cmds]


def max_tick_streak(cmds: list[str]) -> int:
    best = cur = 0
    for c in cmds:
        if c == "tick":
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def build_feedback(
    step: int,
    source: str,
    used_cmds: list[str],
    closed_bins: list[str],
    remaining_bins: list[str],
    prev_cmds: list[str] | None = None,
) -> dict[str, Any]:
    tick_count = sum(1 for c in used_cmds if c == "tick")
    set_count = len(used_cmds) - tick_count
    rst0_count = sum(1 for c in used_cmds if c == "set rst_n 0")
    exact_repeat = prev_cmds is not None and used_cmds == prev_cmds
    return {
        "step": step,
        "source": source,
        "closed_bins": closed_bins,
        "remaining_bins": remaining_bins,
        "cmd_stats": {
            "total": len(used_cmds),
            "set_cmds": set_count,
            "tick_cmds": tick_count,
            "rst0_cmds": rst0_count,
            "max_tick_streak": max_tick_streak(used_cmds),
        },
        "exact_repeat": exact_repeat,
        "stagnation_warning": (
            "Exact repeat of previous round cmds; change cadence on the live DUT."
            if exact_repeat
            else ("Zero holes closed this round." if not closed_bins else None)
        ),
    }


@traceable(run_type="chain", client=LS_CLIENT)
def compose_cmd_file(
    structured_llm: Any,
    holes_path: Path,
    dest: Path,
    template: Path = CMD_FALLBACK,
    hint_level: int = 2,
    prior_feedback: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
) -> tuple[str, int, list[str]]:
    holes_json = holes_path.read_text(encoding="utf-8")
    rtl_text = COUNTER_SV.read_text(encoding="utf-8") if COUNTER_SV.exists() else ""
    fcov_text = COUNTER_FCOV_SVH.read_text(encoding="utf-8") if COUNTER_FCOV_SVH.exists() else ""

    hints = {
        0: "No extra hints.",
        1: "rst_n=0 resets; rst_n=1 runs; en=1 advances; en=0 holds.",
        2: (
            "Set 'rst_n' and 'en' according to the state each open coverage hole needs. "
            "Vary their combinations across rounds—such as active counting (rst_n=1, en=1), "
            "hold (rst_n=1, en=0), and brief reset pulses (rst_n=0)—followed by "
            "consecutive 'tick' entries (8-16 per round)."
        ),
    }[hint_level]

    prompt = (
        "Objective is to close all open coverage holes in the DUT counter. "
        "Generate the next command chunk in `cmds` for the ALREADY-RUNNING simulator.\n"
        "Allowed: 'set rst_n 0', 'set rst_n 1', 'set en 0', 'set en 1', 'tick', 'exit'.\n"
        f"Hint: {hints}\n\n"
        f"DUT RTL (counter.sv):\n```systemverilog\n{rtl_text.strip()}\n```\n\n"
        f"Coverage definitions (counter_fcov.svh):\n```systemverilog\n{fcov_text.strip()}\n```\n\n"
        f"Current open coverage holes:\n{holes_json}\n"
        + (
            f"\nPrevious round feedback:\n{json.dumps(prior_feedback, indent=2)}\n"
            if prior_feedback is not None
            else ""
        )
    )

    cmds: list[str] = []

    try:
        plan = invoke_with_retry(
            structured_llm,
            prompt,
            run_config=run_config or {"run_name": "llm_step", "metadata": {}},
            retries=2,
        )
        cmds = ensure_tick_budget(normalize_cmd_lines("\n".join(plan.cmds)))
    except Exception as exc:
        print(f"[warn] Structured LLM call failed ({exc}); falling back to {template.name}")

    if cmds:
        write_cmd_atomic(cmds, dest)
        source_label = "LLM"
        used_cmds = cmds
    else:
        if not template.exists():
            raise FileNotFoundError(f"Missing fallback template: {template}")
        fallback_lines = [
            line.strip()
            for line in template.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        write_cmd_atomic(fallback_lines, dest)
        source_label = template.name
        used_cmds = fallback_lines

    return source_label, len(used_cmds), used_cmds


def select_temperature(prior_feedback: dict[str, Any] | None, repeat_streak: int) -> float:
    if prior_feedback is None:
        return 0.0
    if prior_feedback.get("exact_repeat"):
        return min(0.9, 0.5 + 0.2 * repeat_streak)
    if not prior_feedback.get("closed_bins"):
        return 0.4
    return 0.0


def _drain_sim_stdout(proc: subprocess.Popen[str]) -> None:
    if proc.stdout is None:
        return
    for line in proc.stdout:
        text = line.rstrip()
        if text:
            print(f"[sim] {text}", flush=True)


@traceable(run_type="chain", name="verilator_cov_session", client=LS_CLIENT)
def run_session(args: argparse.Namespace) -> dict[str, Any]:
    clear_stale_cmd_files()
    clear_stale_cov_files()
    session_start = time.time() - 0.01

    proc = subprocess.Popen(
        [str(SIM_BIN)],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    reader = threading.Thread(target=_drain_sim_stdout, args=(proc,), daemon=True)
    reader.start()

    cov_idx = 1
    prior_feedback: dict[str, Any] | None = None
    prev_cmds: list[str] | None = None
    prev_state: tuple[int, set[tuple[str, str]], dict[tuple[str, str], dict[str, Any]]] | None = None
    repeat_streak = 0
    rounds_done = 0
    exit_reason = "process_exited"
    last_hole_count: int | None = None

    try:
        while args.rounds == 0 or rounds_done < args.rounds:
            holes_path = holes_json_path(cov_idx)
            if not wait_for_holes_file(holes_path, session_start, proc):
                break

            count, keys, meta = load_holes(holes_path)
            last_hole_count = count
            snap = archive_holes_file(holes_path, cov_idx)
            print(f"[cov {cov_idx}] {count} hole(s) -> {snap.name}", flush=True)

            if prev_state is not None:
                prev_idx, prev_keys, prev_meta = prev_state
                print_hole_diff(f"cov {prev_idx} -> cov {cov_idx}", prev_keys, keys, {**prev_meta, **meta})

            if count == 0:
                write_cmd_atomic(["exit"], CMD_FILE)
                wait_for_cmd_consumed(proc)
                exit_reason = "coverage_closed"
                print(f"[done] All holes closed at cov {cov_idx}; sent 'exit'.")
                break

            if prior_feedback and prior_feedback.get("exact_repeat"):
                repeat_streak += 1
            else:
                repeat_streak = 0

            temp = select_temperature(prior_feedback, repeat_streak)
            llm = build_structured_llm(
                args.model,
                temperature=temp,
                num_ctx=args.num_ctx,
                reasoning_effort=args.reasoning_effort,
            )
            run_config = {
                "run_name": f"llm_cov_{cov_idx}",
                "tags": ["verilator_smoke", "persistent_sim", f"cov:{cov_idx}"],
                "metadata": {
                    "cov_idx": cov_idx,
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "num_ctx": args.num_ctx,
                    "temperature": temp,
                    "repeat_streak": repeat_streak,
                },
            }
            source, n_lines, used_cmds = compose_cmd_file(
                structured_llm=llm,
                holes_path=holes_path,
                dest=CMD_FILE,
                template=CMD_FALLBACK,
                hint_level=args.hint_level,
                prior_feedback=prior_feedback,
                run_config=run_config,
                langsmith_extra={
                    "name": f"round_{cov_idx}_compose_cmd",
                    "tags": ["verilator_smoke", "compose_cmd", f"cov:{cov_idx}"],
                    "metadata": {
                        "cov_idx": cov_idx,
                        "hole_count": count,
                        "holes_file": holes_path.name,
                        "reasoning_effort": args.reasoning_effort,
                        "temperature": temp,
                        "repeat_streak": repeat_streak,
                    },
                },
            )
            print(f"[loop] Wrote {n_lines} cmd(s) from {source} (cmd.txt)", flush=True)

            closed_bins = []
            if prev_state is not None:
                _, prev_keys, prev_meta = prev_state
                closed_bins = [
                    {**prev_meta, **meta}[k].get("bin", k[1]) for k in sorted(prev_keys - keys)
                ]
            prior_feedback = build_feedback(
                step=cov_idx,
                source=source,
                used_cmds=used_cmds,
                closed_bins=closed_bins,
                remaining_bins=[meta[k].get("bin", k[1]) for k in sorted(keys)],
                prev_cmds=prev_cmds,
            )
            prev_cmds = used_cmds
            prev_state = (cov_idx, keys, meta)

            wait_for_cmd_consumed(proc)
            rounds_done += 1
            cov_idx += 1

            if used_cmds == ["exit"]:
                exit_reason = "llm_exit"
                print(f"[done] LLM requested 'exit' at cov {cov_idx - 1}.")
                break

        if proc.poll() is None and not CMD_FILE.exists():
            write_cmd_atomic(["exit"], CMD_FILE)
            wait_for_cmd_consumed(proc, timeout=15.0)
            if exit_reason == "process_exited":
                exit_reason = "round_cap_or_loop_end"

        final_holes_str = (
            str(last_hole_count) if last_hole_count is not None else "unknown"
        )
        print(
            f"[done] Exiting ({exit_reason}); final coverage holes: {final_holes_str}",
            flush=True,
        )

        rc = proc.wait(timeout=30)
        return {
            "returncode": rc,
            "rounds_done": rounds_done,
            "final_cov_idx": cov_idx,
            "final_hole_count": last_hole_count,
            "exit_reason": exit_reason,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
        reader.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"[main] Starting Verilator coverage session", flush=True)
    print("[args]")
    for key, value in sorted(vars(args).items()):
        print(f"  --{key.replace('_', '-')}={value!r}")

    repo_dir = Path(__file__).resolve().parent
    make_cmd = ["make", "clean", "compile"]
    print(f"[prep] Running {' '.join(make_cmd)} in {repo_dir}")
    proc = subprocess.run(make_cmd, cwd=repo_dir, check=False)
    if proc.returncode != 0:
        print(f"[error] {' '.join(make_cmd)} failed with exit code {proc.returncode}")
        return proc.returncode

    if not SIM_BIN.exists():
        print(f"Binary not found: {SIM_BIN}", file=sys.stderr)
        return 2

    try:
        summary = run_session(
            args,
            langsmith_extra={
                "metadata": {
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "num_ctx": args.num_ctx,
                    "hint_level": args.hint_level,
                    "rounds_cap": args.rounds,
                }
            },
        )
        return int(summary["returncode"])
    finally:
        flush_langsmith_tracers()


if __name__ == "__main__":
    raise SystemExit(main())

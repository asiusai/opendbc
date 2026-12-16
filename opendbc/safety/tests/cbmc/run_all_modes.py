#!/usr/bin/env python3
"""Parallel CBMC verification runner across all 28 safety modes and all 23 per-mode deep proof files."""
import concurrent.futures
import glob
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
CBMC = shutil.which("cbmc") or os.path.expanduser("~/.local/bin/cbmc")
if not os.path.exists(CBMC):
  sys.exit("error: cbmc binary not found")

ALL_MODES = [
  "SAFETY_SILENT", "SAFETY_NOOUTPUT", "SAFETY_ALLOUTPUT", "SAFETY_ELM327", "SAFETY_BODY",
  "SAFETY_TOYOTA", "SAFETY_HONDA_NIDEC", "SAFETY_HONDA_BOSCH",
  "SAFETY_HYUNDAI", "SAFETY_HYUNDAI_LEGACY", "SAFETY_HYUNDAI_CANFD",
  "SAFETY_GM", "SAFETY_FORD", "SAFETY_CHRYSLER", "SAFETY_CHRYSLER_CUSW",
  "SAFETY_TESLA", "SAFETY_SUBARU", "SAFETY_SUBARU_PREGLOBAL",
  "SAFETY_MAZDA", "SAFETY_NISSAN", "SAFETY_RIVIAN",
  "SAFETY_VOLKSWAGEN_MQB", "SAFETY_VOLKSWAGEN_MEB", "SAFETY_VOLKSWAGEN_MLB", "SAFETY_VOLKSWAGEN_PQ",
  "SAFETY_PSA", "SAFETY_BYD", "SAFETY_MG",
]

MODE_FNS = [
  "proof_mode_init",
  "proof_mode_rx_ub_and_invariants",
  "proof_mode_tx_ub_whitelist_and_relay",
  "proof_mode_fwd_and_tick",
]

CADICAL_RX_MODES = {
  "SAFETY_TOYOTA", "SAFETY_HONDA_NIDEC", "SAFETY_HONDA_BOSCH",
  "SAFETY_HYUNDAI", "SAFETY_GM",
}

# Modes enabled in release builds (without -DALLOW_DEBUG); run their init & release-gated TX checks in release mode too.
RELEASE_ENABLED_MODE_FILES = {
  "proof_body.c",
  "proof_chrysler.c",
  "proof_elm327.c",
  "proof_ford.c",
  "proof_gm.c",
  "proof_honda.c",
  "proof_hyundai.c",
  "proof_hyundai_canfd.c",
  "proof_rivian.c",
  "proof_subaru.c",
  "proof_tesla.c",
  "proof_toyota.c",
  "proof_volkswagen_mqb.c",
}

PROOF_FN_RE = re.compile(r"^void\s+(proof_[a-zA-Z0-9_]+)\s*\(\s*void\s*\)", re.MULTILINE)


def discover_mode_proofs():
  """Discover every proof_* function in modes/proof_*.c."""
  jobs = []
  mode_files = sorted(glob.glob(os.path.join(HERE, "modes", "proof_*.c")))
  for path in mode_files:
    fname = os.path.basename(path)
    rel = os.path.join("modes", fname)
    with open(path, encoding="utf-8") as f:
      fns = PROOF_FN_RE.findall(f.read())
    for fn in fns:
      jobs.append((f"{fname[:-2]}::{fn}", rel, fn, ["-DALLOW_DEBUG"]))
      if fname in RELEASE_ENABLED_MODE_FILES and (
        fn.endswith("_init_and_config")
        or "_tx_whitelist" in fn
        or "_tx_longitudinal" in fn
        or "_tx_acc" in fn
      ):
        jobs.append((f"{fname[:-2]}::{fn}[release]", rel, fn, []))
  return jobs


UNWINDSET = ",".join([
  "safety_states_equal.0:1024",
  "get_addr_check_index.1:13",
  "tick_copy.0:13",
  "set_all_rx_valid_generic.0:13",
  "proof_mode_init.1:13",
  "rx_hook_copy.0:30",
  "tx_msg_safety_check.0:30",
  "fwd_hook_copy.0:30",
  "proof_mode_rx_ub_and_invariants.0:30",
  "proof_mode_fwd_and_tick.0:30",
])


def run_cbmc(label, src, fn, extra_flags, timeout_s=300):
  cmd = [
    CBMC, f"-I{ROOT}", "--object-bits", "10",
    "--unwinding-assertions", "--unwind", "65",
    "--unwindset", UNWINDSET,
    "--float-div-by-zero-check", "--nan-check", "--float-overflow-check",
    "--verbosity", "4",
    *extra_flags,
    "--function", fn, os.path.join(HERE, src),
  ]
  t0 = time.monotonic()
  try:
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
    dt = time.monotonic() - t0
    fails = [line for line in r.stdout.splitlines() if "FAILURE" in line or "error:" in line]
    return (label, r.returncode, dt, fails)
  except subprocess.TimeoutExpired:
    return (label, 124, float(timeout_s), ["TIMEOUT"])


def main() -> int:
  workers = min(8, os.cpu_count() or 4)
  t_all = time.monotonic()
  jobs = []

  for fn in MODE_FNS:
    for mode in ALL_MODES:
      # Hyundai CAN-FD CRC-16 RX UB across lengths 8/16/24/32 is verified in modes/proof_hyundai_canfd.c
      if mode == "SAFETY_HYUNDAI_CANFD" and fn == "proof_mode_rx_ub_and_invariants":
        continue
      extra = ["-DALLOW_DEBUG", f"-DTEST_MODE={mode}"]
      if fn == "proof_mode_rx_ub_and_invariants" and mode in CADICAL_RX_MODES:
        extra += ["--sat-solver", "cadical"]
      jobs.append((f"{mode}::{fn}", "proof_all_modes.c", fn, extra))

  jobs.extend(discover_mode_proofs())

  num_jobs = int(os.environ.get("NUM_JOBS", "1"))
  job_id = int(os.environ.get("JOB_ID", "0"))
  if num_jobs > 1:
    jobs = jobs[job_id::num_jobs]

  results = {}
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    fut_map = {
      ex.submit(run_cbmc, label, src, fn, extra): label
      for label, src, fn, extra in jobs
    }
    for fut in concurrent.futures.as_completed(fut_map):
      label = fut_map[fut]
      results[label] = fut.result()

  proof_pass = proof_fail = 0
  print(f"== Universal 28-mode sweep + all 23 per-mode deep suites ({len(jobs)} proofs) ==")
  for label, _, _, _ in jobs:
    _, rc, dt, fails = results[label]
    if rc == 0:
      proof_pass += 1
    else:
      proof_fail += 1
      print(f"  FAIL(rc={rc}) {label} ({dt:.1f}s)")
      for line in fails[:6]:
        print("    ", line)

  slowest = sorted(results.values(), key=lambda x: x[2], reverse=True)[:5]
  print("Slowest proofs:", ", ".join(f"{lbl} ({dt:.1f}s)" for lbl, _, dt, _ in slowest))
  print(f"Proofs: {proof_pass}/{proof_pass + proof_fail} PASS")
  print(f"Total wall time: {time.monotonic() - t_all:.1f}s")
  return 1 if proof_fail > 0 else 0


if __name__ == "__main__":
  sys.exit(main())

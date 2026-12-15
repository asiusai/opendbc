#!/usr/bin/env python3
"""Parallel CBMC verification runner across all 28 safety modes, brand TX proofs, and bug witnesses."""
import concurrent.futures
import os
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

BRAND_FNS = [
  "proof_toyota_tx_safety",
  "proof_honda_tx_safety",
  "proof_hyundai_tx_safety",
  "proof_hyundai_canfd_rx_and_tx_safety",
  "proof_gm_tx_safety",
  "proof_ford_tx_safety",
  "proof_chrysler_subaru_mazda_nissan_rivian_tx_safety",
  "proof_vw_mqb_mlb_pq_byd_mg_tx_safety",
  "proof_body_tx_safety",
]

FIXED_BUG_FNS = [
  "proof_fix_vw_meb_disengaged_steering",
  "proof_fix_psa_torque_factor",
  "proof_fix_hyundai_canfd_lka_long_0x50",
  "proof_fix_toyota_lta_alt_brake",
  "proof_fix_chrysler_cusw_cancel_resume",
  "proof_fix_ignition_tesla_power_off",
]

CADICAL_RX_MODES = {
  "SAFETY_TOYOTA", "SAFETY_HONDA_NIDEC", "SAFETY_HONDA_BOSCH",
  "SAFETY_HYUNDAI", "SAFETY_GM",
}


def run_cbmc(label, src, fn, extra_flags, timeout_s=300):
  cmd = [
    CBMC, f"-I{ROOT}", "-DALLOW_DEBUG", "--object-bits", "10",
    "--unwinding-assertions", "--unwind", "65",
    "--unwindset", "safety_states_equal.0:1024",
    "--float-div-by-zero-check", "--nan-check", "--float-overflow-check",
    "--verbosity", "4",
    *extra_flags,
    "--function", fn, os.path.join(HERE, src),
  ]
  t0 = time.monotonic()
  try:
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
    dt = time.monotonic() - t0
    fails = [l for l in r.stdout.splitlines() if "FAILURE" in l or "error:" in l]
    return (label, r.returncode, dt, fails)
  except subprocess.TimeoutExpired:
    return (label, 124, float(timeout_s), ["TIMEOUT"])


def main() -> int:
  workers = min(8, os.cpu_count() or 4)
  t_all = time.monotonic()
  jobs = []

  for mode in ALL_MODES:
    for fn in MODE_FNS:
      # Hyundai CAN-FD CRC-16 RX UB is checked directly in proof_hyundai_canfd_rx_and_tx_safety
      if mode == "SAFETY_HYUNDAI_CANFD" and fn == "proof_mode_rx_ub_and_invariants":
        continue
      extra = [f"-DTEST_MODE={mode}"]
      if fn == "proof_mode_rx_ub_and_invariants" and mode in CADICAL_RX_MODES:
        extra += ["--sat-solver", "cadical"]
      jobs.append((f"{mode}::{fn}", "proof_all_modes.c", fn, extra, "proof"))

  for fn in BRAND_FNS:
    jobs.append((f"brand::{fn}", "proof_brands.c", fn, [], "proof"))

  for fn in FIXED_BUG_FNS:
    jobs.append((f"fix::{fn}", "proof_fixed_bugs.c", fn, [], "proof"))

  results = {}
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    fut_map = {
      ex.submit(run_cbmc, label, src, fn, extra): (label, kind)
      for label, src, fn, extra, kind in jobs
    }
    for fut in concurrent.futures.as_completed(fut_map):
      label, kind = fut_map[fut]
      results[label] = (kind, *fut.result())

  proof_pass = proof_fail = 0

  print("== All-modes universal, brand & fixed-bug regression proofs ==")
  for label, _, _, _, kind in jobs:
    if kind != "proof":
      continue
    _, _, rc, dt, fails = results[label]
    if rc == 0:
      proof_pass += 1
    else:
      proof_fail += 1
      print(f"  FAIL(rc={rc}) {label} ({dt:.1f}s)")
      for l in fails[:6]:
        print("    ", l)

  print(f"Proofs: {proof_pass}/{proof_pass + proof_fail} PASS")
  print(f"\nTotal wall time: {time.monotonic() - t_all:.1f}s")
  return 1 if proof_fail > 0 else 0


if __name__ == "__main__":
  sys.exit(main())

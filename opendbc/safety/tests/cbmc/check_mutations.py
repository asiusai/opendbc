#!/usr/bin/env python3
"""Verify that the CBMC proofs reject real safety regressions (non-vacuity check).

Copies the repo into a temporary directory, injects one safety bug at a time,
and confirms that the corresponding CBMC proof FAILS.
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))

CBMC = shutil.which("cbmc") or os.path.expanduser("~/.local/bin/cbmc")
if not os.path.exists(CBMC):
  sys.exit("error: cbmc binary not found")

MUTATIONS = [
  (
    "drop_controls_allowed_on_angle_steer",
    "opendbc/safety/lateral.h",
    "const bool controls_violation = !safety.controls_allowed && steer_control_enabled;",
    "const bool controls_violation = false;",
    "modes/proof_tesla.c",
    "proof_tesla_tx_steering_0x488",
    [],
  ),
  (
    "drop_tesla_autopark_tx_block",
    "opendbc/safety/modes/tesla.h",
    "if (safety.tesla_autopark) {\n    violation = true;\n  }",
    "if (false) {\n    violation = true;\n  }",
    "modes/proof_tesla.c",
    "proof_tesla_tx_whitelist_relay_autopark",
    [],
  ),
  (
    "drop_tesla_prevent_reverse",
    "opendbc/safety/modes/tesla.h",
    "if ((raw_accel_max < inactive_accel) && (raw_accel_min < inactive_accel)) {",
    "if (false) {",
    "modes/proof_tesla.c",
    "proof_tesla_tx_longitudinal_0x2b9",
    ["-DALLOW_DEBUG"],
  ),
  (
    "drop_tesla_no_aeb_tx",
    "opendbc/safety/modes/tesla.h",
    "if (aeb_event != 0U) {",
    "if (false) {",
    "modes/proof_tesla.c",
    "proof_tesla_tx_longitudinal_0x2b9",
    [],
  ),
  (
    "drop_rx_invalid_exit_controls",
    "opendbc/safety/safety.h",
    "if (!valid) {\n    exit_controls();\n  }",
    "if (!valid) {\n  }",
    "modes/proof_tesla.c",
    "proof_tesla_rx_bad_checksum_counter_qf_blocks",
    [],
  ),
  (
    "drop_relay_malfunction_tx_gate",
    "opendbc/safety/safety.h",
    "return !safety.relay_malfunction && whitelisted && safety_allowed;",
    "return whitelisted && safety_allowed;",
    "modes/proof_tesla.c",
    "proof_tesla_tx_whitelist_relay_autopark",
    [],
  ),
]


def main() -> int:
  failures = 0
  for name, rel_path, old, new, harness, fn, extra in MUTATIONS:
    with tempfile.TemporaryDirectory() as tmp:
      shutil.copytree(
        os.path.join(ROOT, "opendbc", "safety"),
        os.path.join(tmp, "opendbc", "safety"),
      )
      target = os.path.join(tmp, rel_path)
      with open(target, encoding="utf-8") as f:
        src = f.read()
      assert old in src, f"pattern not found in {rel_path} for {name}"
      with open(target, "w", encoding="utf-8") as f:
        f.write(src.replace(old, new, 1))

      cmd = [
        CBMC,
        f"-I{tmp}",
        "--unwinding-assertions",
        "--unwind", "65",
        "--unwindset", "safety_states_equal.0:1024",
        "--float-div-by-zero-check",
        "--verbosity", "4",
        *extra,
        "--function", fn,
        os.path.join(tmp, "opendbc", "safety", "tests", "cbmc", harness),
      ]
      r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
      killed = r.returncode != 0 and "VERIFICATION FAILED" in r.stdout
      status = "KILLED" if killed else "SURVIVED"
      print(f"{name:40s} -> {status}")
      if not killed:
        failures += 1
        print(r.stdout[-500:])

  print(f"\nMutation check: {len(MUTATIONS) - failures}/{len(MUTATIONS)} killed")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())

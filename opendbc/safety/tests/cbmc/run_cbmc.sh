#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../../../.." && pwd)"

CBMC="${CBMC:-cbmc}"
if ! command -v "$CBMC" >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/cbmc" ]; then
    CBMC="$HOME/.local/bin/cbmc"
  else
    echo "error: cbmc not found in PATH or ~/.local/bin/cbmc" >&2
    exit 1
  fi
fi

# CBMC v6 standard checks are enabled by default:
#   bounds-check, pointer-check, div-by-zero-check, signed-overflow-check, undefined-shift-check.
# --unwinding-assertions guarantees every loop unwind bound is complete (unbounded proof).
COMMON_FLAGS=(
  -I"$ROOT"
  --unwinding-assertions
  --unwind 65
  --unwindset safety_states_equal.0:1024
  --float-div-by-zero-check
  --verbosity 4
)

PASS=0
FAIL=0
START_ALL=$(date +%s)

run_proof() {
  local extra="$1"
  local file="$2"
  local fn="$3"
  local label="$fn"
  if [ -n "$extra" ]; then
    label="$fn [$extra]"
  fi

  printf "%-58s " "$label"
  local t0 t1 out status
  t0=$(date +%s%3N)
  set +e
  if [ -n "$extra" ]; then
    out=$("$CBMC" "${COMMON_FLAGS[@]}" $extra --function "$fn" "$DIR/$file" 2>&1)
  else
    out=$("$CBMC" "${COMMON_FLAGS[@]}" --function "$fn" "$DIR/$file" 2>&1)
  fi
  status=$?
  set -e
  t1=$(date +%s%3N)

  if [ "$status" -eq 0 ]; then
    PASS=$((PASS + 1))
    printf "PASS (%5d ms)\n" "$((t1 - t0))"
  else
    FAIL=$((FAIL + 1))
    printf "FAIL (%5d ms)\n" "$((t1 - t0))"
    echo "$out" | grep -E "FAILURE|error:|VERIFICATION" | head -n 30
  fi
}

echo "CBMC: $("$CBMC" --version)"
echo "Repo: $ROOT"
echo ""

echo "== Core helpers (helpers.h, can.h, safety.h utilities) =="
run_proof "" proof_helpers.c proof_min_max_clamp
run_proof "" proof_helpers.c proof_ts_elapsed
run_proof "" proof_helpers.c proof_msg_matches
run_proof "" proof_helpers.c proof_can_bit_and_byte_extractors
run_proof "" proof_helpers.c proof_signed_conversions
run_proof "" proof_helpers.c proof_update_sample
run_proof "" proof_helpers.c proof_crc8_update
run_proof "" proof_helpers.c proof_safety_interpolate

echo ""
echo "== Core longitudinal (longitudinal.h) =="
run_proof "" proof_longitudinal.c proof_longitudinal_accel_checks
run_proof "" proof_longitudinal.c proof_longitudinal_speed_checks
run_proof "" proof_longitudinal.c proof_longitudinal_gas_checks
run_proof "" proof_longitudinal.c proof_longitudinal_brake_checks

echo ""
echo "== Core lateral (lateral.h) =="
run_proof "" proof_lateral.c proof_dist_to_meas_and_rt_limits
run_proof "" proof_lateral.c proof_steer_torque_cmd_checks
run_proof "" proof_lateral.c proof_steer_angle_cmd_checks_vm
run_proof "" proof_lateral.c proof_steer_curvature_cmd_checks

echo ""
echo "== Core safety state machine & redundancy (safety.h) =="
run_proof "" proof_safety_core.c proof_nooutput_and_silent_block_all_tx
run_proof "" proof_safety_core.c proof_generic_rx_disengage
run_proof "" proof_safety_core.c proof_pcm_cruise_check
run_proof "" proof_safety_core.c proof_speed_mismatch_check
run_proof "" proof_safety_core.c proof_heartbeat_timeout
run_proof "" proof_safety_core.c proof_dual_copy_redundancy_and_seu

echo ""
echo "== Ignition (ignition.h) =="
run_proof "" proof_ignition.c proof_ignition_no_ub
run_proof "" proof_ignition.c proof_ignition_tesla_counter_protection
run_proof "" proof_ignition.c proof_ignition_tesla_gear_and_park_offroad
run_proof "" proof_ignition.c proof_ignition_rivian_vw_psa_counter_protection

echo ""
echo "== Tesla safety mode (modes/tesla.h — release & ALLOW_DEBUG) =="
run_proof ""              proof_tesla.c proof_tesla_init_and_config
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_init_and_config
run_proof ""              proof_tesla.c proof_tesla_tx_whitelist_relay_autopark
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_tx_whitelist_relay_autopark
run_proof ""              proof_tesla.c proof_tesla_tx_dual_copy
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_tx_dual_copy
run_proof ""              proof_tesla.c proof_tesla_tx_steering_0x488
run_proof ""              proof_tesla.c proof_tesla_tx_longitudinal_0x2b9
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_tx_longitudinal_0x2b9
run_proof ""              proof_tesla.c proof_tesla_rx_no_ub_and_validation
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_rx_no_ub_and_validation
run_proof ""              proof_tesla.c proof_tesla_rx_bad_checksum_counter_qf_blocks
run_proof ""              proof_tesla.c proof_tesla_rx_disengage_and_latches
run_proof ""              proof_tesla.c proof_tesla_fwd_and_tick
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_fwd_and_tick
run_proof "-DALLOW_DEBUG" proof_tesla.c proof_tesla_end_to_end_rx_then_tx

END_ALL=$(date +%s)
echo ""
echo "Summary: $PASS passed, $FAIL failed ($((END_ALL - START_ALL))s total)"
exit "$FAIL"

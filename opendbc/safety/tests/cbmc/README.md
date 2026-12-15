# CBMC formal proofs for opendbc safety (core + all 28 modes)

Formal verification of `opendbc/safety` C code with [CBMC](https://github.com/diffblue/cbmc) (6.11.0).

## Run

```bash
# Core + Ignition + Tesla deep suite (42 proofs)
opendbc/safety/tests/cbmc/run_cbmc.sh

# All 28 modes universal UB/invariant sweep + brand functional proofs + fixed-bug regressions (126 proofs)
python3 opendbc/safety/tests/cbmc/run_all_modes.py

# Non-vacuity mutation check (6/6 killed)
python3 opendbc/safety/tests/cbmc/check_mutations.py
```

## What is proved

Every harness runs with CBMC's undefined-behavior checks (`--bounds-check`, `--pointer-check`, `--div-by-zero-check`, `--signed-overflow-check`, `--undefined-shift-check`), `--float-div-by-zero-check`, and `--unwinding-assertions` (no truncated loops). The all-modes runner also enables `--nan-check` and `--float-overflow-check`.

1. **Core helpers (`proof_helpers.c`):** `safety_min_int`, `safety_max_int`, `safety_min_uint8`, `safety_clamp_int`, `safety_max_limit_check`, `safety_get_ts_elapsed`, `msg_matches`, `GET_BIT`, `GET_BYTES_LE`/`BE`/`64_LE`, `to_signed`, `sign_magnitude`, `from_offset`, `update_sample`, `crc8_update`, `safety_interpolate`.
2. **Longitudinal (`proof_longitudinal.c`):** `longitudinal_accel_checks`, `longitudinal_speed_checks`, `longitudinal_gas_checks`, `longitudinal_brake_checks`.
3. **Lateral (`proof_lateral.c`):** `dist_to_meas_check`, `rt_torque_rate_limit_check`, `steer_torque_cmd_checks`, `steer_angle_cmd_checks_vm` (exact IEEE-754 float vehicle model), and `steer_curvature_cmd_checks`.
4. **Core state machine & redundancy (`proof_safety_core.c`):** `SAFETY_NOOUTPUT`/`SAFETY_SILENT`, `generic_rx_checks`, `pcm_cruise_check`, `speed_mismatch_check`, 3-tick heartbeat timeout, and dual-copy (`safety_a`/`safety_b`) equality + SEU bit-flip detection.
5. **Ignition (`proof_ignition.c`):** Zero UB on arbitrary 64-byte packets, counter-progression checks on Tesla (`0x221`/`0x311`/`0x118`), Rivian, VW MEB, and PSA, plus Asius's Tesla gear/park/door ignition and `wake_on_can` gating.
6. **Tesla deep proofs (`proof_tesla.c`):** Full release and `-DALLOW_DEBUG` proofs of Asius's Tesla fork (8 RX checks, `0x257` bit 34 gas pressed, `tesla_accel_checks`, 5 Nm instant override torque on `0x370`, any-nonzero `0x488` stock passthrough latch, TX whitelist, `relay_malfunction`, `tesla_autopark`, IEEE-754 ISO lateral accel/jerk, forwarding, 1 s stale tick, and end-to-end RX/tick-to-TX chains).
7. **All 28 modes (`proof_all_modes.c`, `proof_brands.c`):** Zero UB (including NaN and float overflow), RX check table integrity for all 65,536 `param` values, TX whitelist & `relay_malfunction` enforcement, forwarding & 1 s stale tick invariants, and brand-specific actuation/limit checks — including Asius's Golf Mk6 PQ35 bus-1 mode (`FLAG_VOLKSWAGEN_PQ_PT_BUS_1 = 4`).
8. **Fixed-bug regressions (`proof_fixed_bugs.c`):** VW MEB disengaged steering & wind-down curvature cap (`lateral.h`), PSA non-zero `TORQUE_FACTOR` (`modes/psa.h`), Hyundai CAN-FD `LKA_STEER_MSG | LONG` `0x50` gating (`modes/hyundai_canfd.h`), Toyota `LTA | ALT_BRAKE` (`modes/toyota.h`), Chrysler CUSW `ACC_Cancel | ACC_Resume` (`modes/chrysler_cusw.h`), and Tesla `VEHICLE_POWER_STATE_OFF` gear clearing (`ignition.h`).

## Scope & assumptions

- Proofs verify the C code and IEEE-754 float math; they do not verify that DBC signal bit offsets or per-car constants match physical hardware.
- `SAFETY_SUBARU_PREGLOBAL` (`ALLOW_DEBUG`) intentionally relays Eyesight's `ES_Distance` (`0x161`) wholesale to inject cruise cancel, so `0x161` is not restricted to zero throttle/brake.

# CBMC formal proofs for opendbc safety (core + all 28 modes)

Formal verification of `opendbc/safety` C code with [CBMC](https://github.com/diffblue/cbmc) (6.11.0).

## Run

```bash
# Core + Ignition proofs (25 proofs)
opendbc/safety/tests/cbmc/run_cbmc.sh

# Universal 28-mode sweep + all 23 independent per-mode deep suites
python3 opendbc/safety/tests/cbmc/run_all_modes.py

# Non-vacuity mutation check (6/6 killed)
python3 opendbc/safety/tests/cbmc/check_mutations.py
```

## Layout

Every proof runs with CBMC's undefined-behavior checks (`--bounds-check`, `--pointer-check`, `--div-by-zero-check`, `--signed-overflow-check`, `--undefined-shift-check`), `--float-div-by-zero-check`, and `--unwinding-assertions` (no truncated loops). The all-modes runner also enables `--nan-check` and `--float-overflow-check`.

### Core proofs
1. `proof_helpers.c`: `safety_min_int`, `safety_max_int`, `safety_min_uint8`, `safety_clamp_int`, `safety_max_limit_check`, `safety_get_ts_elapsed`, `msg_matches`, `GET_BIT`, `GET_BYTES_LE`/`BE`/`64_LE`, `to_signed`, `sign_magnitude`, `from_offset`, `update_sample`, `crc8_update`, `safety_interpolate`.
2. `proof_longitudinal.c`: `longitudinal_accel_checks`, `longitudinal_speed_checks`, `longitudinal_gas_checks`, `longitudinal_brake_checks`.
3. `proof_lateral.c`: `dist_to_meas_check`, `rt_torque_rate_limit_check`, `steer_torque_cmd_checks`, `steer_angle_cmd_checks_vm` (exact IEEE-754 float vehicle model), and `steer_curvature_cmd_checks`.
4. `proof_safety_core.c`: `SAFETY_NOOUTPUT`/`SAFETY_SILENT`, `generic_rx_checks`, `pcm_cruise_check`, `speed_mismatch_check`, 3-tick heartbeat timeout, and dual-copy (`safety_a`/`safety_b`) equality + SEU bit-flip detection.
5. `proof_ignition.c`: zero UB on arbitrary 64-byte packets and counter-progression checks on Tesla (`0x221`), Rivian, VW MEB, and PSA.
6. `proof_all_modes.c`: universal 28-mode sweep covering init, RX check table integrity for all 65,536 `param` values, TX whitelist & `relay_malfunction` enforcement, forwarding, and 1 s stale-RX timeout.

### Per-mode deep proofs (`modes/proof_<mode>.c`)
Each of the 23 mode headers in `opendbc/safety/modes/` has its own dedicated proof file mirroring `opendbc/safety/tests/test_<mode>.py`:

`body`, `byd`, `chrysler`, `chrysler_cusw`, `elm327`, `ford`, `gm`, `honda`, `hyundai`, `hyundai_canfd`, `mazda`, `mg`, `nissan`, `psa`, `rivian`, `subaru`, `subaru_preglobal`, `tesla`, `toyota`, `volkswagen_meb`, `volkswagen_mlb`, `volkswagen_mqb`, `volkswagen_pq`.

Each mode suite verifies init/config flags (release and `ALLOW_DEBUG`), TX whitelist and `relay_malfunction`, steering/longitudinal/AEB/UDS/button actuation gating and limits, RX checksum/counter/quality-flag validation and disengage signals, forwarding rules and 1 s stale tick, end-to-end RX-to-TX chains, Asius fork specifics (Tesla gas on `0x257`, Golf Mk6 PQ35 bus-1 mode), and regressions for all fixed safety bugs (VW MEB disengaged steering & wind-down curvature cap, PSA non-zero `TORQUE_FACTOR`, Hyundai CAN-FD `LKA_STEER_MSG | LONG` + `ALT` `0x50`, Toyota `LTA | ALT_BRAKE` & rejected LTA `0x191` rate bypass, Honda Nidec rejected `0x1FA` AEB suppression, Ford rejected lateral `desired_last` poisoning, Nissan rejected `0x169` rate bypass, Chrysler CUSW `0x2FA` button masking).

## Scope & assumptions

- Proofs verify the C code and IEEE-754 float math; they do not verify that DBC signal bit offsets or per-car constants match physical hardware.
- `SAFETY_SUBARU_PREGLOBAL` (`ALLOW_DEBUG`) intentionally relays Eyesight's `ES_Distance` (`0x161`) wholesale to inject cruise cancel, so `0x161` is not restricted to zero throttle/brake.

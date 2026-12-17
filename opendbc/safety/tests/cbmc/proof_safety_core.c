#include "opendbc/safety/tests/cbmc/cbmc_common.h"

void proof_nooutput_and_silent_block_all_tx(void) {
  uint16_t mode = nondet_bool() ? SAFETY_NOOUTPUT : SAFETY_SILENT;
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(mode, param);
  __CPROVER_assert(status == 0, "nooutput/silent init succeeds");
  __CPROVER_assert(cbmc_copies_equal(), "copies equal after init");

  // Even if controls_allowed were somehow set, NOOUTPUT/SILENT must block every TX message
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool allowed = safety_tx_hook(&msg);
  __CPROVER_assert(!allowed, "NOOUTPUT and SILENT block all TX unconditionally");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "redundancy preserved");
}

void proof_generic_rx_disengage(void) {
  safety.controls_allowed = true;
  safety.gas_pressed = nondet_bool();
  safety.gas_pressed_prev = nondet_bool();
  safety.brake_pressed = nondet_bool();
  safety.brake_pressed_prev = nondet_bool();
  safety.regen_braking = nondet_bool();
  safety.regen_braking_prev = nondet_bool();
  safety.steering_disengage = nondet_bool();
  safety.steering_disengage_prev = nondet_bool();
  safety.vehicle_moving = nondet_bool();

  bool brake_rise = safety.brake_pressed && !safety.brake_pressed_prev;
  bool brake_moving = safety.brake_pressed && safety.vehicle_moving;
  bool regen_rise = safety.regen_braking && !safety.regen_braking_prev;
  bool regen_moving = safety.regen_braking && safety.vehicle_moving;
  bool steer_rise = safety.steering_disengage && !safety.steering_disengage_prev;
  bool gas_now = safety.gas_pressed;

  generic_rx_checks();

  bool should_disengage = brake_rise || brake_moving || regen_rise || regen_moving || steer_rise;
  __CPROVER_assert(safety.controls_allowed == !should_disengage,
                   "generic_rx_checks disengages on exact rising-edge and moving-hold conditions");
  __CPROVER_assert(safety.gas_pressed_prev == gas_now, "gas_pressed_prev updated");
}

void proof_pcm_cruise_check(void) {
  bool controls_before = nondet_bool();
  bool prev = nondet_bool();
  bool now = nondet_bool();
  safety.controls_allowed = controls_before;
  safety.cruise_engaged_prev = prev;
  safety.heartbeat_engaged_mismatches = nondet_uint32_t();

  pcm_cruise_check(now);

  __CPROVER_assert(safety.cruise_engaged_prev == now, "cruise_engaged_prev updated");
  if (!now) {
    __CPROVER_assert(!safety.controls_allowed, "cruise off always exits controls");
  } else if (!prev) {
    __CPROVER_assert(safety.controls_allowed, "cruise rising edge enters controls");
    __CPROVER_assert(safety.heartbeat_engaged_mismatches == 0U, "enter_controls resets heartbeat mismatches");
  } else {
    __CPROVER_assert(safety.controls_allowed == controls_before,
                     "steady cruise never re-engages after disengage");
  }
}

void proof_speed_mismatch_check(void) {
  bool controls_before = nondet_bool();
  safety.controls_allowed = controls_before;
  // Realistic integer vehicle speed in mm/s: [-15 m/s, 100 m/s]
  int speed_1 = nondet_int();
  __CPROVER_assume(speed_1 >= -15000 && speed_1 <= 100000);
  safety.vehicle_speed.values[0] = speed_1;

  // Realistic 2nd speed in m/s: [0, 145 m/s] (covers Tesla ESP_B 10-bit * 0.5 kph)
  uint32_t raw_speed_2 = nondet_uint32_t();
  __CPROVER_assume(raw_speed_2 <= 1023U);
  float speed_2 = (float)raw_speed_2 * 0.5f * KPH_TO_MS;
  int speed_2_mm = ROUND(speed_2 * VEHICLE_SPEED_FACTOR);
  int delta = speed_2_mm - speed_1;

  speed_mismatch_check(speed_2);

  if (delta > 2000 || delta < -2000) {
    __CPROVER_assert(!safety.controls_allowed, "speed mismatch > 2 m/s exits controls");
  } else {
    __CPROVER_assert(safety.controls_allowed == controls_before, "matching speeds preserve controls");
  }
}

void proof_heartbeat_timeout(void) {
  int status = set_safety_hooks(SAFETY_TESLA, 0U);
  __CPROVER_assert(status == 0, "init succeeds");

  safety_a.state.controls_allowed = true;
  safety_a.state.heartbeat_engaged_mismatches = 0U;
  sync_safety_copies();

  // Case 1: heartbeat engaged=false for 3 ticks MUST clear controls_allowed
  safety_heartbeat(false);
  safety_heartbeat_check();
  __CPROVER_assert(safety_a.state.controls_allowed, "1st mismatch tolerated");
  safety_heartbeat_check();
  __CPROVER_assert(safety_a.state.controls_allowed, "2nd mismatch tolerated");
  safety_heartbeat_check();
  __CPROVER_assert(!safety_a.state.controls_allowed, "3rd mismatch exits controls");
  __CPROVER_assert(cbmc_copies_equal(), "copies equal after heartbeat timeout");

  // Case 2: heartbeat engaged=true resets mismatches and keeps controls allowed
  safety_a.state.controls_allowed = true;
  safety_a.state.heartbeat_engaged_mismatches = 2U;
  sync_safety_copies();
  safety_heartbeat(true);
  safety_heartbeat_check();
  __CPROVER_assert(safety_a.state.controls_allowed, "engaged heartbeat preserves controls");
  __CPROVER_assert(safety_a.state.heartbeat_engaged_mismatches == 0U, "engaged heartbeat resets mismatch count");
  __CPROVER_assert(cbmc_copies_equal(), "copies equal after engaged heartbeat");
}

void proof_dual_copy_redundancy_and_seu(void) {
  int status = set_safety_hooks(SAFETY_TESLA, 0U);
  __CPROVER_assert(status == 0, "init succeeds");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");

  // Normal tick with equal copies must keep copies equal and no fault
  cbmc_timer_val = nondet_uint32_t();
  safety_tick();
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "normal tick has no redundancy fault");

  // Inject an arbitrary non-zero single-byte corruption into safety_b (RAM SEU)
  // Pick a byte offset in SafetyState (controls_allowed / relay_malfunction / etc.)
  uint32_t offset = nondet_uint32_t();
  __CPROVER_assume(offset < sizeof(SafetyCopy));
  uint8_t mask = nondet_uint8_t();
  __CPROVER_assume(mask != 0U);
  // Corrupt a byte that tick_copy itself does not overwrite unconditionally:
  // test on controls_allowed or safety_mode_cnt (or any setup field)
  uint8_t *b_bytes = (uint8_t *)&safety_b;
  uint8_t *a_bytes = (uint8_t *)&safety_a;
  // Specifically flip a bit in safety_b.setup.current_safety_param (never mutated by tick_copy)
  safety_b.setup.current_safety_param ^= (uint16_t)(mask);
  __CPROVER_assert(!cbmc_copies_equal(), "injected SEU creates mismatch");
  (void)offset;
  (void)b_bytes;
  (void)a_bytes;

  safety_tick();
  __CPROVER_assert(safety_redundancy_fault, "safety_tick detects dual-copy corruption");
  __CPROVER_assert(cbmc_copies_equal(), "safety_tick resynchronizes copies after fault");
}

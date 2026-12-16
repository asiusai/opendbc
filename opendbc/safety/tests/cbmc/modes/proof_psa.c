#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid PSA 4-bit nibble checksum in byte 5 low nibble.
static void psa_set_valid_checksum(CANPacket_t *msg) {
  uint8_t chk = (uint8_t)psa_compute_checksum(msg);
  msg->data[5] = (uint8_t)((msg->data[5] & 0xF0U) | (chk & 0x0FU));
}

// Helper: set expected 4-bit counter on PSA checksummed/counted RX messages.
static void psa_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == PSA_HS2_DAT_MDD_CMD_452) {
    msg->data[3] = (uint8_t)((msg->data[3] & 0x0FU) | ((cnt & 0x0FU) << 4));
  } else if (msg->addr == PSA_HS2_DYN_ABR_38D) {
    msg->data[5] = (uint8_t)((msg->data[5] & 0x0FU) | ((cnt & 0x0FU) << 4));
  }
}

// Helper: mark all 6 PSA RX checks valid and fresh at cbmc_timer_val.
static void psa_set_all_rx_valid(void) {
  for (int i = 0; i < safety_a.setup.current_safety_config.rx_checks_len; i++) {
    safety_a.state.rx_status[i].msg_seen = true;
    safety_a.state.rx_status[i].index = 0U;
    safety_a.state.rx_status[i].valid_checksum = true;
    safety_a.state.rx_status[i].valid_quality_flag = true;
    safety_a.state.rx_status[i].wrong_counters = 0;
    safety_a.state.rx_status[i].lagging = false;
    safety_a.state.rx_status[i].last_timestamp = cbmc_timer_val;
    safety_a.state.rx_status[i].last_counter = 0U;
  }
  sync_safety_copies();
}

void proof_psa_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_PSA, param);

  __CPROVER_assert(status == 0, "SAFETY_PSA init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 6, "6 PSA RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 1, "1 PSA TX message");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[0].addr == PSA_LANE_KEEP_ASSIST &&
                   safety_a.setup.current_safety_config.tx_msgs[0].bus == PSA_MAIN_BUS &&
                   safety_a.setup.current_safety_config.tx_msgs[0].len == 8U &&
                   safety_a.setup.current_safety_config.tx_msgs[0].check_relay,
                   "PSA TX is 0x3F2 on bus 0 len 8 with check_relay");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_psa_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  int speed_min = nondet_int();
  __CPROVER_assume(speed_min >= 0 && speed_min <= 80000);
  safety_a.state.vehicle_speed.min = speed_min;
  safety_a.state.vehicle_speed.max = speed_min;
  safety_a.state.vehicle_speed.values[0] = speed_min;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool relay_before = safety_a.state.relay_malfunction;
  bool is_whitelisted = msg_matches(&msg, PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all PSA TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in PSA TX");
  }
}

void proof_psa_tx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  // Concrete mid-range speed (16 m/s => fudged 15 m/s) exercises interpolation while avoiding
  // duplicate symbolic float-division SAT blowup; all symbolic speeds are proved in proof_psa_tx_steering_0x3f2.
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 16000;
  }
  safety_a.state.vehicle_speed.min = 16000;
  safety_a.state.vehicle_speed.max = 16000;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool is_whitelisted = msg_matches(&msg, PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
  bool allowed = safety_tx_hook(&msg);

  if (!is_whitelisted || safety_a.state.relay_malfunction) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted and relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_psa_tx_steering_0x3f2(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  // steer_angle_cmd_checks depends only on vehicle_speed.min; cover every value in [0, 80000].
  int speed_min = nondet_int();
  __CPROVER_assume(speed_min >= 0 && speed_min <= 80000);
  safety_a.state.vehicle_speed.min = speed_min;
  safety_a.state.vehicle_speed.max = speed_min;
  safety_a.state.vehicle_speed.values[0] = speed_min;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);

  CANPacket_t msg = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  int desired_angle = to_signed(GET_BYTES_BE(&msg, 6, 2) >> 2, 14);
  uint8_t torque_factor = msg.data[5] >> 1;
  bool lka_active = torque_factor != 0U;
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int angle_last_before = safety_a.state.desired_angle_last;
  int speed_min_before = safety_a.state.vehicle_speed.min;
  int max_inact = safety_clamp_int(safety_a.state.angle_meas.max, -3900, 3900) + 1;
  int min_inact = safety_clamp_int(safety_a.state.angle_meas.min, -3900, 3900) - 1;
  int expected_reset = safety_clamp_int(safety_a.state.angle_meas.values[0], -3900, 3900);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Relay malfunction blocks steering
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks PSA steering TX");
  }
  // Rule 2 (fixed-bug regression): ANY non-zero TORQUE_FACTOR (1..127) is active and blocked when disengaged
  if (!controls_before && torque_factor != 0U) {
    __CPROVER_assert(!allowed, "PSA blocks every non-zero TORQUE_FACTOR when controls disallowed");
  }
  // Rule 3: Inactive steering (TORQUE_FACTOR == 0) must stay within +/-1 of clamped measured angle
  if (!lka_active && (desired_angle > max_inact || desired_angle < min_inact)) {
    __CPROVER_assert(!allowed, "inactive angle outside measured window blocked");
  }
  // Rule 4: Active steering rate bounds across all speeds and tight highway rate bounds
  if (allowed && lka_active) {
    int delta = desired_angle - angle_last_before;
    // Universal upper/lower rate bounds (max rate at 0 m/s: up=2.5 deg -> 26, down=5.0 deg -> 51)
    __CPROVER_assert(delta >= -51 && delta <= 51, "active angle delta never exceeds 0 m/s down rate");
    if (angle_last_before > 0) {
      __CPROVER_assert(delta <= 26, "winding up from positive angle never exceeds 26");
    }
    if (angle_last_before < 0) {
      __CPROVER_assert(delta >= -26, "winding up from negative angle never exceeds 26");
    }
    // At highway speed (min speed >= 26 m/s => fudged_speed >= 25 m/s): up=0.2 deg -> 3, down=0.3 deg -> 4
    if (speed_min_before >= 26000) {
      int hi = angle_last_before + ((angle_last_before > 0) ? 3 : 4);
      int lo = angle_last_before - ((angle_last_before >= 0) ? 4 : 3);
      __CPROVER_assert(desired_angle >= lo && desired_angle <= hi,
                       "highway speed enforces exact 3/4 CAN-unit rate limits");
    }
  }
  // Rule 5: Reset desired_angle_last on violation or !controls_allowed
  if (!controls_before || (!relay_before && !allowed)) {
    __CPROVER_assert(safety_a.state.desired_angle_last == expected_reset,
                     "desired_angle_last resets to clamped current angle");
  }
  // Rule 6: Non-vacuity — valid active 0-deg command while engaged is allowed
  if (controls_before && !relay_before && lka_active && desired_angle == 0 && angle_last_before == 0) {
    __CPROVER_assert(allowed, "valid active 0-deg PSA command allowed (non-vacuous)");
  }
}

void proof_psa_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  psa_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);

  CANPacket_t msg = nondet_can_packet();
  safety_ts = cbmc_timer_val;
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  // Verify rx_hook_copy over all 65,536 raw speed values without duplicate float-to-int SAT blowup;
  // dual-copy safety_rx_hook wrapper is verified in proof_psa_rx_dual_copy.
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid PSA RX exits controls");
  }
  bool relay_tx_seen = (msg.bus == PSA_MAIN_BUS) && (msg.addr == PSA_LANE_KEEP_ASSIST);
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x3F2 on bus 0 sets relay_malfunction");
  }
  if (!relay_tx_seen) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "other RX does not set relay_malfunction");
  }
}

void proof_psa_rx_dual_copy(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, 0U) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  psa_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  // Pin speed bytes on 0x38D to concrete representative speed so dual-copy float conversion stays fast;
  // full 16-bit speed range is verified in proof_psa_rx_no_ub_and_validation.
  if (msg_matches(&msg, PSA_HS2_DYN_ABR_38D, PSA_MAIN_BUS, 8U)) {
    msg.data[0] = 0x27U;  // 10000 => 100.00 kph
    msg.data[1] = 0x10U;
  }

  bool valid = safety_rx_hook(&msg);
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid PSA RX exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_psa_rx_bad_checksum_counter_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  psa_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  // Checksummed/counted PSA RX messages are indices 0 (0x452 on bus 1 len 6) and 1 (0x38D on bus 0 len 8)
  uint8_t idx = nondet_bool() ? 0U : 1U;
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  if (nondet_bool()) {
    // Bad checksum
    uint32_t comp = psa_compute_checksum(&msg);
    __CPROVER_assume((msg.data[5] & 0x0FU) != (uint8_t)comp);
  } else {
    // 5th wrong counter
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();
    uint8_t actual_cnt = psa_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    psa_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad checksum or 5th wrong counter rejects PSA RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected PSA RX exits controls");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after rejected RX");
}

void proof_psa_rx_disengage_and_signals(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  psa_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);

  if (scenario == 0U) {
    // Cruise state (PSA_HS2_DAT_MDD_CMD_452 on ADAS bus 1 len 6)
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(PSA_HS2_DAT_MDD_CMD_452, PSA_ADAS_BUS, 6U);
    psa_set_counter_on_msg(&msg, 1U);
    psa_set_valid_checksum(&msg);
    bool cruise_on = GET_BIT(&msg, 23U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x452 accepted");
    if (!cruise_on) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise off exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "steady cruise preserves controls_allowed");
    }
  } else if (scenario == 1U) {
    // Brake (PSA_DAT_BSI on CAM bus 2 len 8)
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(PSA_DAT_BSI, PSA_CAM_BUS, 8U);
    bool brk = GET_BIT(&msg, 5U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x412 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "brake_pressed matches bit 5");
    if (brk && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 2U) {
    // Speed (PSA_HS2_DYN_ABR_38D on MAIN bus 0 len 8): use rx_hook_copy for full 16-bit float speed range
    CANPacket_t msg = nondet_can_packet_for(PSA_HS2_DYN_ABR_38D, PSA_MAIN_BUS, 8U);
    psa_set_counter_on_msg(&msg, 1U);
    psa_set_valid_checksum(&msg);
    uint32_t raw_speed = GET_BYTES_BE(&msg, 0, 2);

    safety_ts = cbmc_timer_val;
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x38D accepted");
    __CPROVER_assert(safety_a.state.vehicle_speed.values[0] >= 0, "converted vehicle_speed non-negative");
    __CPROVER_assert(safety_a.state.vehicle_moving == (raw_speed > 0U), "vehicle_moving exact");
    sync_safety_copies();
  } else if (scenario == 3U) {
    // Gas pedal (PSA_DYN_CMM on MAIN bus 0 len 8)
    CANPacket_t msg = nondet_can_packet_for(PSA_DYN_CMM, PSA_MAIN_BUS, 8U);
    bool expected_gas = msg.data[3] > 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x208 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "gas_pressed matches byte 3 > 0");
  } else {
    // Steering angle (PSA_STEERING_ALT on MAIN bus 0 len 7)
    CANPacket_t msg = nondet_can_packet_for(PSA_STEERING_ALT, PSA_MAIN_BUS, 7U);
    int expected_angle = to_signed(GET_BYTES_BE(&msg, 0, 2), 16);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x305 len 7 accepted");
    __CPROVER_assert(safety_a.state.angle_meas.values[0] == expected_angle,
                     "angle_meas updates from big-endian 16-bit signed signal");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after signal RX");
}

void proof_psa_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, 0U) == 0, "init succeeds");

  // Part 1: Exact forwarding rules for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus (including ADAS bus 1) blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool static_block = ((uint32_t)addr == PSA_LANE_KEEP_ASSIST);
    __CPROVER_assert(dst == (static_block ? -1 : 0),
                     "bus 2 statically blocks 0x3F2 and forwards others to bus 0");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: 1s stale RX timeout across all 6 RX checks (including PSA_STEERING 757)
  cbmc_timer_val = 2000000U;
  psa_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 6U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_psa_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  psa_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.safety_mode_cnt = 5U;
  safety_a.state.angle_meas = nondet_valid_sample(-3900, 3900);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 15000;
  }
  safety_a.state.vehicle_speed.min = 15000;
  safety_a.state.vehicle_speed.max = 15000;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);

  if (event == 0U) {
    // 1. Brake press on bus 2 0x412 -> any non-zero TORQUE_FACTOR on 0x3F2 blocked
    CANPacket_t rx = nondet_can_packet_for(PSA_DAT_BSI, PSA_CAM_BUS, 8U);
    rx.data[0] |= (1U << 5);
    __CPROVER_assert(safety_rx_hook(&rx), "brake RX accepted");

    CANPacket_t tx = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
    __CPROVER_assume((tx.data[5] >> 1) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx), "brake disengage blocks subsequent active steering TX");
  } else if (event == 1U) {
    // 2. Cruise off on bus 1 0x452 -> any non-zero TORQUE_FACTOR blocked
    CANPacket_t rx = nondet_can_packet_for(PSA_HS2_DAT_MDD_CMD_452, PSA_ADAS_BUS, 6U);
    rx.data[2] &= (uint8_t)~(1U << 7);  // bit 23 = 0
    psa_set_counter_on_msg(&rx, 1U);
    psa_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off RX accepted");

    CANPacket_t tx = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
    __CPROVER_assume((tx.data[5] >> 1) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx), "cruise off blocks subsequent active steering TX");
  } else if (event == 2U) {
    // 3. Bad checksum on bus 0 0x38D -> any non-zero TORQUE_FACTOR blocked
    CANPacket_t rx = nondet_can_packet_for(PSA_HS2_DYN_ABR_38D, PSA_MAIN_BUS, 8U);
    uint8_t bad_chk = (uint8_t)((psa_compute_checksum(&rx) ^ 0x0FU) & 0x0FU);
    rx.data[5] = (uint8_t)((rx.data[5] & 0xF0U) | bad_chk);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");

    CANPacket_t tx = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
    __CPROVER_assume((tx.data[5] >> 1) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx), "bad checksum blocks subsequent active steering TX");
  } else if (event == 3U) {
    // 4. Stock 0x3F2 on bus 0 -> relay_malfunction blocks ALL 0x3F2 TX (even inactive)
    CANPacket_t rx = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
    (void)safety_rx_hook(&rx);
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x3F2 on bus 0 sets relay_malfunction");

    CANPacket_t tx = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
    __CPROVER_assert(!safety_tx_hook(&tx), "relay_malfunction blocks all subsequent 0x3F2 TX");
  } else {
    // 5. Stale RX (>1s) on safety_tick -> any non-zero TORQUE_FACTOR blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
    __CPROVER_assume((tx.data[5] >> 1) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx), "stale RX tick blocks subsequent active steering TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}

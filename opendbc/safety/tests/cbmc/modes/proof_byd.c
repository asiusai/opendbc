#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid BYD byte-7 checksum (0xFF - sum(data[0..6])).
static void byd_set_valid_checksum(CANPacket_t *msg) {
  msg->data[7] = (uint8_t)byd_compute_checksum(msg);
}

// Helper: set expected 4-bit counter on BYD checksummed/counted RX messages.
static void byd_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == 0x1F0U) {
    msg->data[6] = (uint8_t)((msg->data[6] & 0x0FU) | ((cnt & 0x0FU) << 4));
  } else {
    msg->data[6] = (uint8_t)((msg->data[6] & 0xF0U) | (cnt & 0x0FU));
  }
}

// Helper: mark all 4 BYD RX checks valid and fresh at cbmc_timer_val.
static void byd_set_all_rx_valid(void) {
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

void proof_byd_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_BYD, param);

  __CPROVER_assert(status == 0, "SAFETY_BYD init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 4, "4 BYD RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[0].msg[0].addr == 0x11FU &&
                   safety_a.setup.current_safety_config.rx_checks[0].msg[0].len == 5U,
                   "STEER_MODULE_2 0x11F checked with length 5");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "3 BYD TX messages");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[0].check_relay &&
                   safety_a.setup.current_safety_config.tx_msgs[1].check_relay &&
                   !safety_a.setup.current_safety_config.tx_msgs[2].check_relay,
                   "0x1E2 and 0x316 check relay while 0x3B0 does not");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_byd_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  int speed_min = nondet_int();
  __CPROVER_assume(speed_min >= 0 && speed_min <= 80000);
  safety_a.state.vehicle_speed.min = speed_min;
  safety_a.state.vehicle_speed.max = speed_min;
  safety_a.state.vehicle_speed.values[0] = speed_min;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool relay_before = safety_a.state.relay_malfunction;
  bool is_hud = msg_matches(&msg, 0x316U, 0U, 8U);
  bool is_whitelisted = msg_matches(&msg, 0x1E2U, 0U, 8U) ||
                        is_hud ||
                        msg_matches(&msg, 0x3B0U, 0U, 8U);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all BYD TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in BYD TX");
  }
  if (is_hud) {
    __CPROVER_assert(allowed == !relay_before, "0x316 LKAS_HUD_ADAS allowed if and only if no relay fault");
  }
}

void proof_byd_tx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  // Concrete highway speed (25 m/s) exercises active VM limits while keeping dual-copy SAT tractable;
  // full continuous speed range [0, 80000] is verified in proof_byd_tx_steering_0x1e2.
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 25000;
  }
  safety_a.state.vehicle_speed.min = 25000;
  safety_a.state.vehicle_speed.max = 25000;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool is_whitelisted = msg_matches(&msg, 0x1E2U, 0U, 8U) ||
                        msg_matches(&msg, 0x316U, 0U, 8U) ||
                        msg_matches(&msg, 0x3B0U, 0U, 8U);
  bool allowed = safety_tx_hook(&msg);

  if (!is_whitelisted || safety_a.state.relay_malfunction) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted and relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_byd_tx_steering_0x1e2(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  // steer_angle_cmd_checks_vm reads only vehicle_speed.min; cover every value in [0, 80000].
  int speed_min = nondet_int();
  __CPROVER_assume(speed_min >= 0 && speed_min <= 80000);
  safety_a.state.vehicle_speed.min = speed_min;
  safety_a.state.vehicle_speed.max = speed_min;
  safety_a.state.vehicle_speed.values[0] = speed_min;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();

  CANPacket_t msg = nondet_can_packet_for(0x1E2U, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  int desired_angle = to_signed(GET_BYTES_LE(&msg, 3, 2), 16);
  bool steer_req = GET_BIT(&msg, 21U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  uint32_t rt_msgs_before = safety_a.state.rt_angle_msgs;
  int angle_last_before = safety_a.state.desired_angle_last;
  int max_inact = safety_clamp_int(safety_a.state.angle_meas.max, -3900, 3900) + 1;
  int min_inact = safety_clamp_int(safety_a.state.angle_meas.min, -3900, 3900) - 1;
  int expected_reset = safety_clamp_int(safety_a.state.angle_meas.values[0], -3900, 3900);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Relay malfunction blocks steering
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x1E2 TX");
  }
  // Rule 2: No active steering when controls disallowed
  if (!controls_before && steer_req) {
    __CPROVER_assert(!allowed, "active steering blocked when controls disallowed");
  }
  // Rule 3: Inactive steering must track measured angle within +/-1 (clamped to +/-3900)
  if (!steer_req && (desired_angle > max_inact || desired_angle < min_inact)) {
    __CPROVER_assert(!allowed, "inactive angle outside measured window blocked");
  }
  // Rule 4: RT message flood (> rt_max_msgs(50) == 16) blocked when active
  if (controls_before && steer_req && rt_msgs_before > 16U) {
    __CPROVER_assert(!allowed, "RT steering message flood blocked");
  }
  // Rule 5: Reset desired_angle_last on violation or !controls_allowed
  if (!controls_before || (!relay_before && !allowed)) {
    __CPROVER_assert(safety_a.state.desired_angle_last == expected_reset,
                     "desired_angle_last resets to clamped current angle");
  }
  // Rule 6: Non-vacuity — valid active 0-deg command while engaged is allowed
  if (controls_before && !relay_before && steer_req && desired_angle == 0 &&
      angle_last_before == 0 && rt_msgs_before == 0U) {
    __CPROVER_assert(allowed, "valid active 0-deg BYD command allowed (non-vacuous)");
  }
}

void proof_byd_tx_steering_0x1e2_highway(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  // Highway speed sweep: every integer speed in [31, 80] m/s => fudged_speed in [30, 79] m/s.
  // Continuous [0, 80000] mm/s UB/NaN/overflow and gating are proved in proof_byd_tx_steering_0x1e2.
  int speed_ms = nondet_int();
  __CPROVER_assume(speed_ms >= 31 && speed_ms <= 80);
  int speed_min = speed_ms * 1000;
  safety_a.state.vehicle_speed.min = speed_min;
  safety_a.state.vehicle_speed.max = speed_min;
  safety_a.state.vehicle_speed.values[0] = speed_min;
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);
  safety_a.state.rt_angle_msgs = 0U;
  safety_a.state.ts_angle_check_last = 0U;

  CANPacket_t msg = nondet_can_packet_for(0x1E2U, 0U, 8U);
  msg.data[2] |= (1U << 5);  // STEER_REQ = 1 (active steering)
  cbmc_timer_val = 20000U;
  safety_ts = cbmc_timer_val;

  int desired_angle = to_signed(GET_BYTES_LE(&msg, 3, 2), 16);
  int angle_last_before = safety_a.state.desired_angle_last;

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Tight IEEE-754 ISO lateral accel and jerk bounds across all highway speeds [31, 80] m/s
  if (allowed) {
    __CPROVER_assert(desired_angle >= -150 && desired_angle <= 150,
                     "BYD highway steer angle strictly bounded by ISO lateral accel (<=15 deg)");
    int delta = desired_angle - angle_last_before;
    __CPROVER_assert(delta >= -5 && delta <= 5,
                     "BYD highway steer rate strictly bounded by ISO lateral jerk (<=0.5 deg/frame)");
    if (speed_ms == 31) {
      __CPROVER_assert(desired_angle >= -144 && desired_angle <= 144,
                       "BYD exact 30 m/s ISO lateral accel cap (+/-14.4 deg)");
      __CPROVER_assert(delta >= -3 && delta <= 3,
                       "BYD exact 30 m/s ISO lateral jerk cap (+/-0.3 deg/frame)");
    }
  }
}

void proof_byd_tx_pcm_buttons_0x3b0(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x3B0U, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  bool cruise_before = safety_a.state.cruise_engaged_prev;
  bool other_buttons = GET_BIT(&msg, 3U) || GET_BIT(&msg, 4U) || GET_BIT(&msg, 6U) ||
                       GET_BIT(&msg, 15U) || GET_BIT(&msg, 16U);
  bool cancel = GET_BIT(&msg, 19U);

  bool allowed = safety_tx_hook(&msg);
  bool expected = !relay_before && !other_buttons && (!cancel || cruise_before);

  __CPROVER_assert(allowed == expected,
                   "PCM_BUTTONS 0x3B0 exact allow spec: no other buttons, cancel only when cruise engaged");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x3B0 TX");
}

void proof_byd_rx_no_ub_and_validation(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  byd_set_all_rx_valid();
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
  // dual-copy safety_rx_hook wrapper is verified in proof_byd_rx_dual_copy.
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid BYD RX exits controls");
  }
  bool relay_tx_seen = (msg.bus == 0U) && (msg.addr == 0x1E2U || msg.addr == 0x316U);
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x1E2 or 0x316 on bus 0 sets relay_malfunction");
  }
  if (!relay_tx_seen) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "other RX (including 0x3B0) does not set relay_malfunction");
  }
}

void proof_byd_rx_dual_copy(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  byd_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  // Pin speed bytes on 0x1F0 to concrete representative speed so dual-copy float conversion stays fast;
  // full 16-bit speed range is verified in proof_byd_rx_no_ub_and_validation.
  if (msg_matches(&msg, 0x1F0U, 0U, 8U)) {
    msg.data[0] = 0xE8U;  // 1000 => 100.0 kph
    msg.data[1] = 0x03U;
  }

  bool valid = safety_rx_hook(&msg);
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid BYD RX exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_byd_rx_bad_checksum_counter_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  byd_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  // Checksummed/counted BYD RX messages are indices 1 (0x1F0 bus 0 len 8) and 3 (0x32D bus 2 len 8)
  uint8_t idx = nondet_bool() ? 1U : 3U;
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  if (nondet_bool()) {
    // Bad checksum
    uint32_t comp = byd_compute_checksum(&msg);
    __CPROVER_assume(msg.data[7] != (uint8_t)comp);
  } else {
    // 5th wrong counter
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();
    uint8_t actual_cnt = byd_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    byd_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad checksum or 5th wrong counter rejects BYD RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected BYD RX exits controls");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after rejected RX");
}

void proof_byd_rx_disengage_and_signals(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  byd_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 4U);

  if (scenario == 0U) {
    // Cruise state (0x32D bus 2 len 8): ACC_STATE == 3 or 5 engages; all others exit controls
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x32DU, 2U, 8U);
    byd_set_counter_on_msg(&msg, 1U);
    byd_set_valid_checksum(&msg);
    uint8_t acc_state = (msg.data[2] >> 3) & 0x7U;
    bool acc_on = (acc_state == 3U) || (acc_state == 5U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x32D accepted");
    if (!acc_on) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "ACC_STATE not in {3,5} exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "ACC_STATE rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "steady ACC_STATE preserves controls_allowed");
    }
  } else if (scenario == 1U) {
    // Gas & brake (0x242 bus 0 len 8)
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x242U, 0U, 8U);
    bool brk = GET_BIT(&msg, 37U);
    bool gas = (msg.data[3] & 0x7FU) > 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x242 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "brake_pressed matches bit 37");
    __CPROVER_assert(safety_a.state.gas_pressed == gas, "gas_pressed matches byte 3 low 7 bits > 0");
    if (brk && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 2U) {
    // Speed (0x1F0 bus 0 len 8): use rx_hook_copy for full 16-bit float speed range
    CANPacket_t msg = nondet_can_packet_for(0x1F0U, 0U, 8U);
    byd_set_counter_on_msg(&msg, 1U);
    byd_set_valid_checksum(&msg);
    uint32_t speed = GET_BYTES_LE(&msg, 0, 2);

    safety_ts = cbmc_timer_val;
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x1F0 accepted");
    __CPROVER_assert(safety_a.state.vehicle_speed.values[0] >= 0, "converted vehicle_speed non-negative");
    __CPROVER_assert(safety_a.state.vehicle_moving == (speed > 0U), "vehicle_moving exact");
    sync_safety_copies();
  } else {
    // Steering angle (0x11F bus 0 len 5)
    CANPacket_t msg = nondet_can_packet_for(0x11FU, 0U, 5U);
    int expected_angle = to_signed(GET_BYTES_LE(&msg, 0, 2), 16);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x11F len 5 accepted");
    __CPROVER_assert(safety_a.state.angle_meas.values[0] == expected_angle,
                     "angle_meas updates from little-endian 16-bit signed signal");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after signal RX");
}

void proof_byd_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");

  // Part 1: Exact forwarding rules for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool static_block = ((uint32_t)addr == 0x1E2U) || ((uint32_t)addr == 0x316U);
    __CPROVER_assert(dst == (static_block ? -1 : 0),
                     "bus 2 statically blocks 0x1E2 and 0x316 and forwards 0x3B0 and others to bus 0");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: 1s stale RX timeout across all 4 RX checks
  cbmc_timer_val = 2000000U;
  byd_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 4U);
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

void proof_byd_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BYD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  byd_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.safety_mode_cnt = 5U;
  safety_a.state.angle_meas = nondet_valid_sample(-3900, 3900);
  // Concrete highway speed (25 m/s) keeps dual-copy VM checks fast; all speeds proved in proof_byd_tx_steering_0x1e2.
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 25000;
  }
  safety_a.state.vehicle_speed.min = 25000;
  safety_a.state.vehicle_speed.max = 25000;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);

  if (event == 0U) {
    // 1. Brake press on 0x242 -> active 0x1E2 steering TX blocked
    CANPacket_t rx = nondet_can_packet_for(0x242U, 0U, 8U);
    rx.data[4] |= (1U << 5);  // bit 37 = BRAKE_PRESSED
    __CPROVER_assert(safety_rx_hook(&rx), "brake RX accepted");

    CANPacket_t tx = nondet_can_packet_for(0x1E2U, 0U, 8U);
    tx.data[2] |= (1U << 5);  // bit 21 = STEER_REQ
    __CPROVER_assert(!safety_tx_hook(&tx), "brake disengage blocks subsequent active 0x1E2 TX");
  } else if (event == 1U) {
    // 2. Cruise off on bus 2 0x32D -> active 0x1E2 steering AND 0x3B0 cancel button BOTH blocked
    CANPacket_t rx = nondet_can_packet_for(0x32DU, 2U, 8U);
    rx.data[2] = (uint8_t)(rx.data[2] & ~(0x7U << 3));  // ACC_STATE = 0 (OFF)
    byd_set_counter_on_msg(&rx, 1U);
    byd_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off RX accepted");

    CANPacket_t tx_steer = nondet_can_packet_for(0x1E2U, 0U, 8U);
    tx_steer.data[2] |= (1U << 5);  // STEER_REQ = 1
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "cruise off blocks active 0x1E2 TX");

    CANPacket_t tx_cancel = nondet_can_packet_for(0x3B0U, 0U, 8U);
    tx_cancel.data[2] |= (1U << 3);  // bit 19 = ACC_ON_BTN (cancel)
    __CPROVER_assert(!safety_tx_hook(&tx_cancel), "cruise off blocks 0x3B0 cancel button spoof");
  } else if (event == 2U) {
    // 3. Bad checksum on 0x1F0 -> active 0x1E2 steering blocked
    CANPacket_t rx = nondet_can_packet_for(0x1F0U, 0U, 8U);
    rx.data[7] = (uint8_t)(byd_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");

    CANPacket_t tx = nondet_can_packet_for(0x1E2U, 0U, 8U);
    tx.data[2] |= (1U << 5);
    __CPROVER_assert(!safety_tx_hook(&tx), "bad checksum blocks subsequent active 0x1E2 TX");
  } else if (event == 3U) {
    // 4. Stock 0x1E2 on bus 0 -> relay_malfunction blocks ALL BYD TX
    CANPacket_t rx = nondet_can_packet_for(0x1E2U, 0U, 8U);
    (void)safety_rx_hook(&rx);
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x1E2 on bus 0 sets relay_malfunction");

    CANPacket_t tx = nondet_can_packet();
    __CPROVER_assert(!safety_tx_hook(&tx), "relay_malfunction blocks all subsequent BYD TX");
  } else {
    // 5. Stale RX (>1s) on safety_tick -> active 0x1E2 steering blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx = nondet_can_packet_for(0x1E2U, 0U, 8U);
    tx.data[2] |= (1U << 5);
    __CPROVER_assert(!safety_tx_hook(&tx), "stale RX tick blocks subsequent active 0x1E2 TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}

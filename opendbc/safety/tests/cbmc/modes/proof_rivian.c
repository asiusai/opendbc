#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid Rivian CRC-8 checksum in byte 0.
static void rivian_set_valid_checksum(CANPacket_t *msg) {
  msg->data[0] = (uint8_t)rivian_compute_checksum(msg);
}

// Helper: set expected 4-bit counter (mod 15: 0..14) in byte 1 low nibble.
static void rivian_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[1] = (uint8_t)((msg->data[1] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: set valid quality flag on 0x208, 0x150, or 0x38F.
static void rivian_set_valid_qf(CANPacket_t *msg) {
  if (msg->addr == 0x208U) {
    msg->data[3] = (uint8_t)((msg->data[3] & ~(0x03U << 3)) | (0x01U << 3));
  } else if (msg->addr == 0x150U) {
    msg->data[1] = (uint8_t)((msg->data[1] & 0x3FU) | (0x01U << 6));
  } else if (msg->addr == 0x38FU) {
    msg->data[2] = (uint8_t)((msg->data[2] & ~(0x03U << 5)) | (0x01U << 5));
  } else {
  }
}

// Helper: set all 5 Rivian RX checks to valid and fresh at cbmc_timer_val.
static void rivian_set_all_rx_valid(void) {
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

// Helper: check whether a packet is in Rivian's active TX whitelist for param.
static bool rivian_is_tx_whitelisted(const CANPacket_t *msg, uint16_t param) {
  bool common = msg_matches(msg, 0x120U, 0U, 8U) ||
                msg_matches(msg, 0x321U, 2U, 7U);
#ifdef ALLOW_DEBUG
  if ((param & 1U) == 1U) {
    return common || msg_matches(msg, 0x160U, 0U, 5U);
  }
#else
  SAFETY_UNUSED(param);
#endif
  return common || msg_matches(msg, 0x162U, 2U, 8U);
}

void proof_rivian_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_RIVIAN, param);

  __CPROVER_assert(status == 0, "SAFETY_RIVIAN init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Rivian RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "3 Rivian TX messages");
#ifdef ALLOW_DEBUG
  bool is_long = (param & 1U) == 1U;
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[2].addr == (is_long ? 0x160U : 0x162U),
                   "ALLOW_DEBUG longitudinal flag selects 0x160 vs 0x162");
#else
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[2].addr == 0x162U,
                   "release build never enables 0x160 longitudinal TX");
#endif
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_rivian_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.torque_driver = nondet_valid_sample(-2050, 2045);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -350 && safety_a.state.desired_torque_last <= 350);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -350 && safety_a.state.rt_torque_last <= 350);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = rivian_is_tx_whitelisted(&msg, param);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Rivian TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Rivian TX");
  }
}

void proof_rivian_tx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  int speed_choices[4] = {0, 10000, 14000, 25000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 4U);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_choices[sidx];
  }
  safety_a.state.vehicle_speed.min = speed_choices[sidx];
  safety_a.state.vehicle_speed.max = speed_choices[sidx];
  safety_a.state.torque_driver = nondet_valid_sample(-2050, 2045);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -350 && safety_a.state.desired_torque_last <= 350);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -350 && safety_a.state.rt_torque_last <= 350);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = rivian_is_tx_whitelisted(&msg, param);

  bool allowed = safety_tx_hook(&msg);
  if (!whitelisted || relay_before) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted and relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_rivian_tx_steering_0x120(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.torque_driver = nondet_valid_sample(-2050, 2045);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -350 && safety_a.state.desired_torque_last <= 350);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -350 && safety_a.state.rt_torque_last <= 350);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet_for(0x120U, 0U, 8U);
  int desired_torque = from_offset(GET_BYTES_BE(&msg, 2, 2) >> 5U, 1024);
  bool steer_req = GET_BIT(&msg, 28U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int speed_min_before = safety_a.state.vehicle_speed.min;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x120 TX");
  }
  if (!controls_before) {
    if (desired_torque != 0) {
      __CPROVER_assert(!allowed, "non-zero torque blocked when controls disallowed");
    }
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque state resets when controls disallowed");
  }
  if (!steer_req && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque without steer_req blocked");
  }
  if (allowed) {
    __CPROVER_assert(desired_torque >= -350 && desired_torque <= 350, "Rivian torque within +/-350");
    // Dynamic speed-dependent max torque: at >= 18 m/s (fudged >= 17 m/s), cap is 250 + 1 = 251
    if (speed_min_before >= 18000) {
      __CPROVER_assert(desired_torque >= -251 && desired_torque <= 251,
                       "Rivian highway torque capped by dynamic lookup (251)");
    }
    // Midpoint: at >= 14 m/s (fudged >= 13 m/s), interp <= 300 -> cap <= 301
    if (speed_min_before >= 14000) {
      __CPROVER_assert(desired_torque >= -301 && desired_torque <= 301,
                       "Rivian mid-speed torque capped by dynamic lookup (301)");
    }
    if (controls_before) {
      __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + 3 &&
                       desired_torque >= safety_min_int(last_before, 0) - 3,
                       "Rivian torque rate-up <= 3");
      __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + 125 &&
                       desired_torque >= safety_min_int(rt_before, 0) - 125,
                       "Rivian RT torque delta <= 125");
    }
  }
  // Non-vacuity: clean active command is allowed
  if (controls_before && !relay_before && steer_req && desired_torque == 2 &&
      last_before == 0 && rt_before == 0 &&
      safety_a.state.torque_driver.min == 0 && safety_a.state.torque_driver.max == 0) {
    __CPROVER_assert(allowed, "clean active Rivian steering command is allowed (non-vacuous)");
  }
}

void proof_rivian_tx_longitudinal_0x160(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x160U, 0U, 5U);
  int raw_accel = from_offset(GET_BYTES_BE(&msg, 2, 2) >> 5U, 1024);
  bool relay_before = safety_a.state.relay_malfunction;
  bool long_allowed = safety_a.state.controls_allowed && !safety_a.state.gas_pressed_prev;
#ifdef ALLOW_DEBUG
  bool is_long = (param & 1U) == 1U;
#else
  bool is_long = false;
#endif

  bool allowed = safety_tx_hook(&msg);
  bool expected = is_long && !relay_before &&
                  ((raw_accel == 0) || (long_allowed && raw_accel >= -350 && raw_accel <= 200));

  __CPROVER_assert(allowed == expected, "Rivian 0x160 longitudinal exact allow/block specification");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x160 TX");
}

void proof_rivian_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  rivian_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 182042);
  safety_a.state.torque_driver = nondet_valid_sample(-2050, 2045);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
#ifdef ALLOW_DEBUG
  bool is_long = (param & 1U) == 1U;
#else
  bool is_long = false;
#endif

  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Rivian RX always exits controls");
  }
  bool relay_tx_seen = ((msg.bus == 0U) && (msg.addr == 0x120U)) ||
                       ((msg.bus == 2U) && (msg.addr == 0x321U)) ||
                       (is_long && (msg.bus == 0U) && (msg.addr == 0x160U)) ||
                       (!is_long && (msg.bus == 2U) && (msg.addr == 0x162U));
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr triggers relay_malfunction");
  }
}

void proof_rivian_rx_dual_copy(void) {
  uint16_t param = 1U;
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  rivian_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = 2U;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 20000;
  }
  safety_a.state.vehicle_speed.min = 20000;
  safety_a.state.vehicle_speed.max = 20000;
  sync_safety_copies();

  // Fixed len=8 exercises the longest monitored Rivian CRC-8 and keeps loop bound constant (8, not 64)
  CANPacket_t msg = nondet_can_packet();
  msg.data_len_code = 8U;
  // Representative payload bytes keep 10x CRC-8 + float dual-copy SAT comparison fast
  // (full unconstrained 64-byte payload is proved in proof_rivian_rx_no_ub_and_validation)
  msg.data[3] = nondet_bool() ? 1U : 0U;
  msg.data[4] = 0U;
  msg.data[5] = 0U;
  msg.data[6] = nondet_bool() ? 1U : 0U;
  msg.data[7] = 0U;

  bool valid = safety_rx_hook(&msg);
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Rivian RX exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "Rivian RX preserves dual-copy equality");
}

static void rivian_verify_bad_rx_for(uint8_t idx, uint32_t addr, uint8_t bus, uint8_t len, bool has_qf) {
  CANPacket_t msg = nondet_can_packet_for(addr, bus, len);
  uint8_t fault = nondet_uint8_t();
  __CPROVER_assume(fault < (has_qf ? 3U : 2U));

  if (fault == 0U) {
    rivian_set_valid_qf(&msg);
    rivian_set_counter_on_msg(&msg, 1U);
    uint32_t comp = rivian_compute_checksum(&msg);
    __CPROVER_assume(msg.data[0] != (uint8_t)comp);
  } else if (fault == 1U) {
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 14U;
    rivian_set_valid_qf(&msg);
    uint8_t actual_cnt = rivian_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 0U);  // expected mod-15 wraparound is 0
    rivian_set_valid_checksum(&msg);
  } else {
    if (addr == 0x208U) {
      __CPROVER_assume(((msg.data[3] >> 3) & 0x3U) != 1U);
    } else if (addr == 0x150U) {
      __CPROVER_assume((msg.data[1] >> 6) != 1U);
    } else {
      __CPROVER_assume(((msg.data[2] >> 5) & 0x3U) != 1U);
    }
    rivian_set_counter_on_msg(&msg, 1U);
    rivian_set_valid_checksum(&msg);
  }

  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(!valid, "bad checksum, mod-15 counter, or quality flag rejects Rivian RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected Rivian RX always exits controls");
}

void proof_rivian_rx_bad_checksum_counter_qf_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  rivian_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;

  // Constant addr and len inside each call keeps rivian_checksum loop bound exact (5..8, not 65)
  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 5U);
  if (idx == 0U) {
    rivian_verify_bad_rx_for(0U, 0x208U, 0U, 8U, true);
  } else if (idx == 1U) {
    rivian_verify_bad_rx_for(1U, 0x150U, 0U, 7U, true);
  } else if (idx == 2U) {
    rivian_verify_bad_rx_for(2U, 0x38FU, 0U, 6U, true);
  } else if (idx == 3U) {
    rivian_verify_bad_rx_for(3U, 0x380U, 0U, 5U, false);
  } else {
    rivian_verify_bad_rx_for(4U, 0x100U, 2U, 8U, false);
  }
}

void proof_rivian_rx_disengage_and_updates(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  rivian_set_all_rx_valid();
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 4U);

  if (scenario == 0U) {
    // Brake pressed (0x38F, bit 23)
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x38FU, 0U, 6U);
    rivian_set_valid_qf(&msg);
    rivian_set_counter_on_msg(&msg, 1U);
    rivian_set_valid_checksum(&msg);
    bool pressed = GET_BIT(&msg, 23U);

    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x38F accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == pressed, "0x38F sets brake_pressed exact");
    if (pressed && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 1U) {
    // Cruise state (0x100 on bus 2)
    bool prev_engaged = nondet_bool();
    safety_a.state.controls_allowed = prev_engaged;
    safety_a.state.cruise_engaged_prev = prev_engaged;

    CANPacket_t msg = nondet_can_packet_for(0x100U, 2U, 8U);
    rivian_set_counter_on_msg(&msg, 1U);
    rivian_set_valid_checksum(&msg);
    bool active = (msg.data[2] >> 5U) == 1U;

    __CPROVER_assert(rx_hook_copy(&msg), "valid bus-2 0x100 accepted");
    __CPROVER_assert(safety_a.state.controls_allowed == active, "0x100 feature_status==1 controls engagement");
  } else if (scenario == 2U) {
    // Driver torque (0x380)
    CANPacket_t msg = nondet_can_packet_for(0x380U, 0U, 5U);
    rivian_set_counter_on_msg(&msg, 1U);
    rivian_set_valid_checksum(&msg);
    int expected = from_offset(GET_BYTES_BE(&msg, 2, 2) >> 4, 2050);

    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x380 accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected, "0x380 updates torque_driver exact");
  } else {
    // Mod-15 counter wraparound: last_counter=14 -> cnt=0 accepted with wrong_counters=0, cnt=15 increments
    safety_a.state.rx_status[3].last_counter = 14U;
    safety_a.state.rx_status[3].wrong_counters = 0;

    CANPacket_t msg = nondet_can_packet_for(0x380U, 0U, 5U);
    uint8_t cnt = nondet_bool() ? 0U : 15U;
    rivian_set_counter_on_msg(&msg, cnt);
    rivian_set_valid_checksum(&msg);

    __CPROVER_assert(rx_hook_copy(&msg), "single wrong counter still valid");
    __CPROVER_assert(safety_a.state.rx_status[3].wrong_counters == ((cnt == 0U) ? 0 : 1),
                     "mod-15 wraparound accepts 0 and flags 15");
  }
}

void proof_rivian_rx_speed_gas_and_mismatch(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  rivian_set_all_rx_valid();
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;

  if (nondet_bool()) {
    // ESP speed & vehicle_moving (0x208)
    CANPacket_t msg = nondet_can_packet_for(0x208U, 0U, 8U);
    rivian_set_valid_qf(&msg);
    rivian_set_counter_on_msg(&msg, 1U);
    rivian_set_valid_checksum(&msg);
    uint32_t raw_spd = GET_BYTES_BE(&msg, 6, 2);

    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x208 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == (raw_spd > 0U), "0x208 sets vehicle_moving exact");
    int spd_mm = safety_a.state.vehicle_speed.values[0];
    __CPROVER_assert(spd_mm >= 0 && spd_mm <= 182043, "0x208 speed bounded and non-negative");
    if (raw_spd == 0U) {
      __CPROVER_assert(spd_mm == 0, "0 kph maps to 0 mm/s");
    }
    if (raw_spd == 3600U) {
      __CPROVER_assert(spd_mm == 10000, "36.00 kph maps to 10000 mm/s");
    }
  } else {
    // Gas pressed & VDM/ESP speed mismatch (0x150) across representative ESP speed tiers
    safety_a.state.controls_allowed = true;
    int esp_choices[4] = {0, 10000, 20000, 40000};
    uint8_t sidx = nondet_uint8_t();
    __CPROVER_assume(sidx < 4U);
    int esp_speed = esp_choices[sidx];
    safety_a.state.vehicle_speed.values[0] = esp_speed;

    CANPacket_t msg = nondet_can_packet_for(0x150U, 0U, 7U);
    rivian_set_valid_qf(&msg);
    rivian_set_counter_on_msg(&msg, 1U);
    rivian_set_valid_checksum(&msg);

    bool expected_gas = (msg.data[3] | (msg.data[4] & 0xC0U)) != 0U;
    int raw_vdm = (int)GET_BYTES_BE(&msg, 5, 2);

    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x150 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas &&
                     safety_a.state.gas_pressed_prev == expected_gas,
                     "0x150 sets gas_pressed exact");
    // Exact integer check against ESP tier: |vdm - esp| > 2.005 m/s => must disengage
    if ((raw_vdm * 25 > (esp_speed + 2005) * 9) || (raw_vdm * 25 < (esp_speed - 2005) * 9)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "VDM/ESP speed mismatch > 2 m/s exits controls");
    }
    if (raw_vdm == 7200 && esp_speed == 20000) {
      __CPROVER_assert(safety_a.state.controls_allowed, "matching VDM/ESP speeds preserve controls");
    }
  }
}

void proof_rivian_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");

  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

#ifdef ALLOW_DEBUG
  bool is_long = (param & 1U) == 1U;
#else
  bool is_long = false;
#endif

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    bool blocked = (addr == 0x321) || (!is_long && (addr == 0x162));
    __CPROVER_assert(dst == (blocked ? -1 : 2), "bus 0 blocks 0x321 (and 0x162 in stock)");
  } else {
    bool blocked = (addr == 0x120) || (is_long && (addr == 0x160));
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 blocks 0x120 (and 0x160 in long)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // 1s stale RX timeout
  cbmc_timer_val = 2000000U;
  rivian_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 5U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX sets rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_rivian_end_to_end_rx_then_tx(void) {
  uint16_t param = 1U;  // exercises longitudinal under ALLOW_DEBUG
  __CPROVER_assert(set_safety_hooks(SAFETY_RIVIAN, param) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  rivian_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.gas_pressed_prev = false;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 20000;
  }
  safety_a.state.vehicle_speed.min = 20000;
  safety_a.state.vehicle_speed.max = 20000;
  sync_safety_copies();

  // Active steering TX: torque = +1 (raw = 1025 -> shifted left 5 = 0x8020), steer_req bit 28 = 0x10 in byte 3
  CANPacket_t tx_steer = nondet_can_packet_for(0x120U, 0U, 8U);
  tx_steer.data[2] = 0x80U;
  tx_steer.data[3] = 0x30U;

  // Active longitudinal TX: accel = +1 (raw = 1025 -> shifted left 5 = 0x8020)
  CANPacket_t tx_accel = nondet_can_packet_for(0x160U, 0U, 5U);
  tx_accel.data[2] = 0x80U;
  tx_accel.data[3] = 0x20U;

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 6U);

  if (event == 0U) {
    // 1. Brake press on 0x38F -> steering and accel blocked
    CANPacket_t rx = nondet_can_packet_for(0x38FU, 0U, 6U);
    rx.data[2] |= 0x80U;  // bit 23 = 1
    rivian_set_valid_qf(&rx);
    rivian_set_counter_on_msg(&rx, 1U);
    rivian_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "brake disengage blocks 0x120 steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_accel), "brake disengage blocks 0x160 accel TX");
  } else if (event == 1U) {
    // 2. Gas press on 0x150 (with matching 72 kph = 20 m/s speed) -> accel blocked
    CANPacket_t rx = nondet_can_packet_for(0x150U, 0U, 7U);
    rx.data[3] = 0x05U;  // non-zero gas
    rx.data[5] = 0x1CU;  // 7200 = 0x1C20 -> 72.00 kph = 20.0 m/s
    rx.data[6] = 0x20U;
    rivian_set_valid_qf(&rx);
    rivian_set_counter_on_msg(&rx, 1U);
    rivian_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");
    __CPROVER_assert(safety_a.state.controls_allowed, "gas keeps controls_allowed");
    __CPROVER_assert(!safety_tx_hook(&tx_accel), "gas press blocks 0x160 accel TX");
  } else if (event == 2U) {
    // 3. Speed mismatch on 0x150 (100 kph vs 20 m/s) -> steering and accel blocked
    CANPacket_t rx = nondet_can_packet_for(0x150U, 0U, 7U);
    rx.data[3] = 0x00U;
    rx.data[4] &= 0x3FU;
    rx.data[5] = 0x27U;  // 10000 = 0x2710 -> 100 kph = 27.78 m/s
    rx.data[6] = 0x10U;
    rivian_set_valid_qf(&rx);
    rivian_set_counter_on_msg(&rx, 1U);
    rivian_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "speed mismatch rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "speed mismatch blocks 0x120 steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_accel), "speed mismatch blocks 0x160 accel TX");
  } else if (event == 3U) {
    // 4. ACC off on bus-2 0x100 -> steering and accel blocked
    CANPacket_t rx = nondet_can_packet_for(0x100U, 2U, 8U);
    rx.data[2] &= 0x1FU;  // feature_status = 0
    rivian_set_counter_on_msg(&rx, 1U);
    rivian_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "ACC off rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "ACC off blocks 0x120 steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_accel), "ACC off blocks 0x160 accel TX");
  } else if (event == 4U) {
    // 5. Bad CRC-8 checksum on 0x208 -> steering blocked
    CANPacket_t rx = nondet_can_packet_for(0x208U, 0U, 8U);
    rivian_set_valid_qf(&rx);
    rivian_set_counter_on_msg(&rx, 1U);
    rx.data[0] = (uint8_t)(rivian_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "bad checksum blocks 0x120 steering TX");
  } else {
    // 6. Stale RX (> 1s) caught by safety_tick -> steering blocked
    cbmc_timer_val = 2000000U;
    safety_tick();
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "stale RX tick blocks 0x120 steering TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}

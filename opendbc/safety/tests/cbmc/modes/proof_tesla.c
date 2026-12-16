#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid Tesla checksum on any of Tesla's 8 monitored RX messages.
static void tesla_set_valid_checksum(CANPacket_t *msg) {
  uint32_t cs_byte = tesla_get_checksum_byte(msg->addr);
  msg->data[cs_byte] = (uint8_t)tesla_compute_checksum(msg);
}

// Helper: set all 8 Tesla RX checks to valid and fresh at cbmc_timer_val.
static void tesla_set_all_rx_valid(void) {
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

// Helper: set expected counter on a Tesla RX message so update_counter decrements/stays 0.
static void tesla_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == 0x2b9U) {
    msg->data[6] = (uint8_t)((msg->data[6] & 0x1FU) | ((cnt & 0x07U) << 5));
  } else if (msg->addr == 0x488U) {
    msg->data[2] = (uint8_t)((msg->data[2] & 0xF0U) | (cnt & 0x0FU));
  } else if (msg->addr == 0x155U) {
    msg->data[6] = (uint8_t)((msg->data[6] & 0x0FU) | ((cnt & 0x0FU) << 4));
  } else if (msg->addr == 0x370U) {
    msg->data[6] = (uint8_t)((msg->data[6] & 0xF0U) | (cnt & 0x0FU));
  } else {
    msg->data[1] = (uint8_t)((msg->data[1] & 0xF0U) | (cnt & 0x0FU));
  }
}

void proof_tesla_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_TESLA, param);

  __CPROVER_assert(status == 0, "SAFETY_TESLA init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.state.tesla_autopark, "tesla_autopark starts true on startup");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 8, "8 Tesla RX checks (Asius fork: gas moved to 0x257)");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "3 Tesla TX messages");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
#ifdef ALLOW_DEBUG
  __CPROVER_assert(safety_a.setup.tesla_longitudinal == ((param & 1U) == 1U),
                   "ALLOW_DEBUG longitudinal flag exact");
#else
  __CPROVER_assert(!safety_a.setup.tesla_longitudinal,
                   "release build never enables tesla_longitudinal");
#endif
}

void proof_tesla_tx_whitelist_relay_autopark(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.tesla_autopark = nondet_bool();
  safety_a.state.tesla_stock_lkas = nondet_bool();
  safety_a.state.tesla_stock_aeb = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  safety_a.state.vehicle_speed = nondet_valid_sample(-12000, 80000);
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3600 && safety_a.state.desired_angle_last <= 3600);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool relay_before = safety_a.state.relay_malfunction;
  bool autopark_before = safety_a.state.tesla_autopark;
  bool is_whitelisted = msg_matches(&msg, 0x488U, 0U, 4U) ||
                        msg_matches(&msg, 0x2b9U, 0U, 8U) ||
                        msg_matches(&msg, 0x27DU, 0U, 3U);

  // Verify tx_hook_copy across ALL arbitrary packets and symbolic speeds (avoids duplicate float-VM SAT blowup;
  // dual-copy safety_tx_hook wrapper is verified separately in proof_tesla_tx_dual_copy).
  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Relay malfunction ALWAYS blocks TX
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Tesla TX");
  }
  // Rule 2: Autopark active ALWAYS blocks TX
  if (autopark_before) {
    __CPROVER_assert(!allowed, "tesla_autopark blocks all Tesla TX");
  }
  // Rule 3: Non-whitelisted (addr, bus, len) ALWAYS blocks TX
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Tesla TX");
  }
}

void proof_tesla_tx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.tesla_autopark = nondet_bool();
  safety_a.state.tesla_stock_lkas = nondet_bool();
  safety_a.state.tesla_stock_aeb = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  // Pick any representative speed tier so dual-copy float comparison stays tractable in SAT
  int speed_choices[4] = {0, 10000, 25000, 40000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 4U);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_choices[sidx];
  }
  safety_a.state.vehicle_speed.min = speed_choices[sidx];
  safety_a.state.vehicle_speed.max = speed_choices[sidx];
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3600 && safety_a.state.desired_angle_last <= 3600);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool is_whitelisted = msg_matches(&msg, 0x488U, 0U, 4U) ||
                        msg_matches(&msg, 0x2b9U, 0U, 8U) ||
                        msg_matches(&msg, 0x27DU, 0U, 3U);

  bool allowed = safety_tx_hook(&msg);
  if (!is_whitelisted || safety_a.state.relay_malfunction || safety_a.state.tesla_autopark) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted, relay fault, and autopark");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality with zero redundancy faults");
}

void proof_tesla_tx_steering_0x488(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.tesla_autopark = nondet_bool();
  safety_a.state.tesla_stock_lkas = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  safety_a.state.vehicle_speed = nondet_valid_sample(-12000, 80000);
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3600 && safety_a.state.desired_angle_last <= 3600);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x488U, 0U, 4U);
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  int desired_angle = from_offset(GET_BYTES_BE(&msg, 0, 2) & 0x7FFFU, 16384);
  uint8_t steer_control_type = msg.data[2] >> 5;
  bool steer_enabled = (steer_control_type == 1U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool autopark_before = safety_a.state.tesla_autopark;
  bool stock_lkas_before = safety_a.state.tesla_stock_lkas;
  uint32_t rt_msgs_before = safety_a.state.rt_angle_msgs;
  int angle_last_before = safety_a.state.desired_angle_last;
  int speed_min_before = safety_a.state.vehicle_speed.min;
  int max_inact = safety_clamp_int(safety_a.state.angle_meas.max, -3600, 3600) + 1;
  int min_inact = safety_clamp_int(safety_a.state.angle_meas.min, -3600, 3600) - 1;
  int expected_reset = safety_clamp_int(safety_a.state.angle_meas.values[0], -3600, 3600);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Disallowed states block steering
  if (relay_before || autopark_before || stock_lkas_before) {
    __CPROVER_assert(!allowed, "relay/autopark/stock_lkas blocks 0x488 TX");
  }
  // Rule 2: Only steer_control_type 0 (NONE) and 1 (ANGLE_CONTROL) may ever pass
  if (steer_control_type != 0U && steer_control_type != 1U) {
    __CPROVER_assert(!allowed, "invalid steer_control_type (LKAS/ELK/FSD) blocked");
  }
  // Rule 3: No active steering when controls are disallowed
  if (!controls_before && steer_enabled) {
    __CPROVER_assert(!allowed, "ANGLE_CONTROL blocked when controls disallowed");
  }
  // Rule 4: Inactive steering must track measured angle within +/-1
  if (steer_control_type == 0U && (desired_angle > max_inact || desired_angle < min_inact)) {
    __CPROVER_assert(!allowed, "inactive angle far from measured angle blocked");
  }
  // Rule 5: RT flood (> 16 msgs / 250ms) blocked when active
  if (controls_before && steer_enabled && rt_msgs_before > 16U) {
    __CPROVER_assert(!allowed, "RT steering message flood blocked");
  }
  // Rule 6: Highway speed ISO lateral accel & jerk bounds on allowed active steering
  if (allowed && steer_enabled && speed_min_before >= 31000) {
    __CPROVER_assert(desired_angle >= -1500 && desired_angle <= 1500,
                     "Tesla highway steer angle bounded by ISO lateral accel");
    int delta = desired_angle - angle_last_before;
    __CPROVER_assert(delta >= -50 && delta <= 50,
                     "Tesla highway steer rate bounded by ISO lateral jerk");
  }
  // Rule 7: Non-vacuity — a clean 0-deg active command while engaged MUST be allowed
  if (controls_before && !relay_before && !autopark_before && !stock_lkas_before &&
      steer_control_type == 1U && desired_angle == 0 && angle_last_before == 0 && rt_msgs_before == 0U) {
    __CPROVER_assert(allowed, "valid active 0-deg command is allowed (non-vacuous)");
  }
  // Rule 8: Reset desired_angle_last when controls disallowed
  if (!controls_before) {
    __CPROVER_assert(safety_a.state.desired_angle_last == expected_reset,
                     "desired_angle_last resets to clamped current angle when disengaged");
  }
}

void proof_tesla_tx_longitudinal_0x2b9(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.tesla_autopark = nondet_bool();
  safety_a.state.tesla_stock_aeb = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x2b9U, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  uint8_t aeb_event = msg.data[2] & 0x03U;
  uint32_t raw_accel_max = (GET_BYTES_LE(&msg, 5, 2) >> 4) & 0x1FFU;
  uint32_t raw_accel_min = (GET_BYTES_LE(&msg, 4, 2) >> 3) & 0x1FFU;
  uint8_t acc_state = msg.data[1] >> 4;
  bool is_long = safety_a.setup.tesla_longitudinal;
  // Asius fork (tesla_accel_checks): accel commands remain allowed while gas_pressed,
  // but STILL require controls_allowed and must stay inside [288, 425] (no reverse).
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool autopark_before = safety_a.state.tesla_autopark;
  bool stock_aeb_before = safety_a.state.tesla_stock_aeb;

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction, Autopark, stock AEB, or openpilot AEB event ALWAYS block 0x2b9
  if (relay_before || autopark_before || stock_aeb_before || aeb_event != 0U) {
    __CPROVER_assert(!allowed, "relay/autopark/stock_aeb/aeb_event blocks 0x2b9 TX");
  }

  if (!is_long) {
    // Rule 2: Stock longitudinal ONLY allows silent cancel with inactive accel (375)
    bool expected = !relay_before && !autopark_before && !stock_aeb_before &&
                    (aeb_event == 0U) && (acc_state == 13U) &&
                    (raw_accel_max == 375U) && (raw_accel_min == 375U);
    __CPROVER_assert(allowed == expected, "stock long 0x2b9 exact allow/block spec");
  } else {
    // Rule 3: Openpilot longitudinal — prevent reverse (both negative)
    if (raw_accel_max < 375U && raw_accel_min < 375U) {
      __CPROVER_assert(!allowed, "both negative accel limits blocked (prevent reverse)");
    }
    // Rule 4: Disallowed controls blocks any non-inactive accel (Asius fork allows accel while gas pressed)
    if (!controls_before && (raw_accel_max != 375U || raw_accel_min != 375U)) {
      __CPROVER_assert(!allowed, "non-inactive accel blocked when !controls_allowed");
    }
    // Rule 5: Allowed accel commands MUST lie in [288, 425]
    if (allowed) {
      __CPROVER_assert(raw_accel_max >= 288U && raw_accel_max <= 425U, "raw_accel_max within [288, 425]");
      __CPROVER_assert(raw_accel_min >= 288U && raw_accel_min <= 425U, "raw_accel_min within [288, 425]");
      __CPROVER_assert(!(raw_accel_max < 375U && raw_accel_min < 375U), "never both negative");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x2b9 TX");
}

void proof_tesla_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");

  // Arbitrary valid pre-state
  cbmc_timer_val = nondet_uint32_t();
  tesla_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.vehicle_speed = nondet_valid_sample(-12000, 80000);
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  bool is_long = safety_a.setup.tesla_longitudinal;
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  // Rule 1: Any invalid monitored RX message MUST exit controls
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid RX message always exits controls");
  }

  // Rule 2: Relay malfunction detection after transition timeout (> 1s)
  bool relay_tx_seen = (msg.bus == 0U) &&
                       ((msg.addr == 0x488U) || (msg.addr == 0x27DU) || (is_long && msg.addr == 0x2b9U));
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "TX addr seen on bus 0 sets relay_malfunction");
  }

  // Rule 3: Dual-copy redundancy preserved for every arbitrary RX packet
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_tesla_rx_bad_checksum_counter_qf_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  tesla_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  // Pick any of the 8 monitored Tesla RX messages symbolically
  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 8U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  // Inject one of 3 fault classes:
  // 0: bad checksum
  // 1: wrong counter when already at MAX_WRONG_COUNTERS - 1 (4 -> 5)
  // 2: bad quality flag (on 0x155 or 0x145)
  uint8_t fault = nondet_uint8_t();
  __CPROVER_assume(fault < 3U);

  if (fault == 0U) {
    uint32_t cs_byte = tesla_get_checksum_byte(msg.addr);
    uint32_t comp = tesla_compute_checksum(&msg);
    __CPROVER_assume(msg.data[cs_byte] != (uint8_t)comp);
  } else if (fault == 1U) {
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();
    tesla_set_valid_checksum(&msg);
    // Expected next counter is 1; force actual counter != 1
    uint8_t actual_cnt = tesla_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
  } else {
    __CPROVER_assume(msg.addr == 0x155U || msg.addr == 0x145U);
    if (msg.addr == 0x155U) {
      msg.data[5] &= (uint8_t)~0x01U;  // bit 40 (ESP_wheelSpeedsQF) = 0
    } else {
      // ESP_driverBrakeApply = 0 (NotInit) or 3 (Faulty)
      uint8_t bad_status = nondet_bool() ? 0U : 3U;
      msg.data[3] = (uint8_t)((msg.data[3] & ~(0x03U << 5)) | (bad_status << 5));
    }
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad checksum, counter, or quality flag rejects RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected RX always exits controls");
}

void proof_tesla_rx_disengage_and_latches(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  tesla_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 7U);

  if (scenario == 0U) {
    // Brake pressed (0x145) rising edge or while moving exits controls
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x145U, 0U, 8U);
    // Valid brake status = 2 (pressed)
    msg.data[3] = (uint8_t)((msg.data[3] & ~(0x03U << 5)) | (2U << 5));
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);

    __CPROVER_assert(safety_rx_hook(&msg), "valid brake msg accepted");
    if (!prev_brake || moving) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake rising edge or moving exits controls");
    }
  } else if (scenario == 1U) {
    // Steering wheel override (0x370) exits controls
    safety_a.state.controls_allowed = true;
    safety_a.state.steering_disengage_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x370U, 0U, 8U);
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);

    uint8_t hands_on = msg.data[4] >> 6;
    uint8_t eac_status = msg.data[6] >> 5;
    uint8_t eac_err = msg.data[2] >> 4;
    // Asius fork: also disengage on instant torsion bar torque > +/-5.00 Nm (+/-500)
    int torsion_bar_torque = from_offset(GET_BYTES_BE(&msg, 2, 2) & 0x0FFFU, 2050);
    bool override = (hands_on >= 3U) ||
                    (torsion_bar_torque > TESLA_STEERING_DISENGAGE_TORQUE) ||
                    (torsion_bar_torque < -TESLA_STEERING_DISENGAGE_TORQUE) ||
                    ((eac_status == 0U) && (eac_err == 9U));

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x370 accepted");
    __CPROVER_assert(safety_a.state.controls_allowed == !override,
                     "0x370 steering override (hands_on, 5 Nm torque, or eac fault) disengages exact");
  } else if (scenario == 2U) {
    // Speed mismatch > 2 m/s between DI_speed and ESP_B (0x155) exits controls
    safety_a.state.controls_allowed = true;
    int speed1 = nondet_int();
    __CPROVER_assume(speed1 >= -12000 && speed1 <= 80000);
    safety_a.state.vehicle_speed.values[0] = speed1;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x155U, 0U, 8U);
    msg.data[5] |= 0x01U;  // ESP_wheelSpeedsQF = 1
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);

    uint32_t raw_esp = (GET_BYTES_LE(&msg, 5, 2) >> 2) & 0x3FFU;
    int esp_mm = ROUND((float)raw_esp * 0.5f * KPH_TO_MS * VEHICLE_SPEED_FACTOR);
    int delta = esp_mm - speed1;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x155 accepted");
    if (delta > 2000 || delta < -2000) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "DI/ESP speed mismatch > 2 m/s exits controls");
    }
  } else if (scenario == 3U) {
    // Cruise & Autopark (0x286): Autopark rising edge while disengaged latches and blocks cruise engage
    safety_a.state.controls_allowed = false;
    safety_a.state.cruise_engaged_prev = false;
    safety_a.state.tesla_autopark = false;
    safety_a.state.tesla_autopark_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x286U, 0U, 8U);
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);

    uint8_t ap_state = (msg.data[3] >> 1) & 0x0FU;
    bool ap_active = (ap_state == 3U) || (ap_state == 4U) || (ap_state == 9U);
    uint8_t cr_state = (msg.data[1] >> 4) & 0x07U;
    bool cr_active = (cr_state == 2U) || (cr_state == 3U) || (cr_state == 4U) || (cr_state == 6U) || (cr_state == 7U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x286 accepted");
    __CPROVER_assert(safety_a.state.tesla_autopark == ap_active, "autopark latches when not engaged");
    if (ap_active) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "autopark blocks cruise engagement");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == cr_active, "cruise state controls engagement");
    }
  } else if (scenario == 4U) {
    // Stock AEB on bus 2 (0x2b9) sets tesla_stock_aeb
    safety_a.state.tesla_stock_aeb = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x2b9U, 2U, 8U);
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);
    bool aeb_active = (msg.data[2] & 0x03U) == 1U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid bus-2 0x2b9 accepted");
    __CPROVER_assert(safety_a.state.tesla_stock_aeb == aeb_active, "stock AEB flag exact");
  } else if (scenario == 5U) {
    // Stock car steering passthrough on bus 2 (0x488): Asius fork latches on ANY non-zero
    // DAS_steeringControlType (lane keep, ELDA, Autopark) rising edge while disengaged
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.tesla_stock_lkas = false;
    safety_a.state.tesla_stock_lkas_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x488U, 2U, 4U);
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);
    bool lkas_now = (msg.data[2] >> 5) != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid bus-2 0x488 accepted");
    __CPROVER_assert(safety_a.state.tesla_stock_lkas == (lkas_now && !controls_before),
                     "stock car steering latches if and only if non-zero rising edge while disengaged");
  } else {
    // Asius fork: gas pressed comes from DI_speed (0x257) bit 34 (DI_accelPedalPressed)
    safety_a.state.gas_pressed = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x257U, 0U, 8U);
    tesla_set_counter_on_msg(&msg, 1U);
    tesla_set_valid_checksum(&msg);
    bool expected_gas = GET_BIT(&msg, 34U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x257 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas,
                     "0x257 bit 34 sets gas_pressed exact");
  }
}

void proof_tesla_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");

  // Part 1: Forwarding hook exact specification for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.tesla_autopark = nondet_bool();
  safety_a.state.tesla_stock_lkas = nondet_bool();
  safety_a.state.tesla_stock_aeb = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool ap = safety_a.state.tesla_autopark;
  bool lkas = safety_a.state.tesla_stock_lkas;
  bool aeb = safety_a.state.tesla_stock_aeb;
  bool is_long = safety_a.setup.tesla_longitudinal;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay malfunction or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool should_block = false;
    if (!ap) {
      if (addr == 0x27d) {
        should_block = true;
      }
      if (addr == 0x488 && !lkas) {
        should_block = true;
      }
      if (is_long && addr == 0x2b9 && !aeb) {
        should_block = true;
      }
    }
    __CPROVER_assert(dst == (should_block ? -1 : 0), "bus 2 selective blocking exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: safety_tick() 1s stale timeout invalidates controls
  cbmc_timer_val = 2000000U;
  tesla_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 8U);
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

void proof_tesla_end_to_end_rx_then_tx(void) {
  // End-to-end multi-step chains using the public safety_*_hook API:
  // RX/tick fault or driver override -> subsequent TX actuation MUST be blocked.
  uint16_t param = 1U;  // exercises longitudinal too under ALLOW_DEBUG
  __CPROVER_assert(set_safety_hooks(SAFETY_TESLA, param) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  tesla_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.tesla_autopark = false;
  safety_a.state.tesla_stock_aeb = false;
  safety_a.state.tesla_stock_lkas = false;
  safety_a.state.tesla_stock_lkas_prev = false;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.gas_pressed_prev = false;
  safety_a.state.angle_meas = nondet_valid_sample(-8192, 8191);
  // Representative speed tiers (all speeds already proved in proof_tesla_tx_steering_0x488)
  int speed_choices[3] = {0, 15000, 35000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 3U);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_choices[sidx];
  }
  safety_a.state.vehicle_speed.min = speed_choices[sidx];
  safety_a.state.vehicle_speed.max = speed_choices[sidx];
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);

  if (event == 0U) {
    // 1. Brake press on 0x145 -> active steering on 0x488 MUST be blocked
    CANPacket_t rx = nondet_can_packet_for(0x145U, 0U, 8U);
    rx.data[3] = (uint8_t)((rx.data[3] & ~(0x03U << 5)) | (2U << 5));
    tesla_set_counter_on_msg(&rx, 1U);
    tesla_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");

    CANPacket_t tx = nondet_can_packet_for(0x488U, 0U, 4U);
    tx.data[2] = (uint8_t)((tx.data[2] & 0x1FU) | (1U << 5));  // ANGLE_CONTROL
    __CPROVER_assert(!safety_tx_hook(&tx), "brake disengage blocks subsequent steering TX");
  } else if (event == 1U) {
    // 2. Stock AEB on bus 2 0x2b9 -> any 0x2b9 TX (even cancel) MUST be blocked
    CANPacket_t rx = nondet_can_packet_for(0x2b9U, 2U, 8U);
    rx.data[2] = (uint8_t)((rx.data[2] & 0xFCU) | 1U);  // AEB_ACTIVE
    tesla_set_counter_on_msg(&rx, 1U);
    tesla_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "stock AEB rx valid");

    CANPacket_t tx = nondet_can_packet_for(0x2b9U, 0U, 8U);
    __CPROVER_assert(!safety_tx_hook(&tx), "stock AEB blocks all subsequent 0x2b9 TX");
  } else if (event == 2U) {
    // 3. Stock LKAS on bus 2 0x488 while disengaged -> any 0x488 TX MUST be blocked
    safety_a.state.controls_allowed = false;
    sync_safety_copies();
    CANPacket_t rx = nondet_can_packet_for(0x488U, 2U, 4U);
    rx.data[2] = (uint8_t)((rx.data[2] & 0x1FU) | (2U << 5));  // LANE_KEEP_ASSIST
    tesla_set_counter_on_msg(&rx, 1U);
    tesla_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "stock LKAS rx valid");

    CANPacket_t tx = nondet_can_packet_for(0x488U, 0U, 4U);
    __CPROVER_assert(!safety_tx_hook(&tx), "stock LKAS blocks all subsequent 0x488 TX");
  } else if (event == 3U) {
    // 4. Bad checksum on monitored RX -> active steering 0x488 MUST be blocked
    CANPacket_t rx = nondet_can_packet_for(0x257U, 0U, 8U);
    rx.data[0] = (uint8_t)(tesla_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");

    CANPacket_t tx_steer = nondet_can_packet_for(0x488U, 0U, 4U);
    tx_steer.data[2] = (uint8_t)((tx_steer.data[2] & 0x1FU) | (1U << 5));
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "bad checksum blocks subsequent steering TX");
  } else {
    // 5. Stale RX (> 1s) caught by safety_tick -> active steering 0x488 MUST be blocked
    cbmc_timer_val = 2000000U;  // > 1s after 500000U
    safety_tick();

    CANPacket_t tx_steer = nondet_can_packet_for(0x488U, 0U, 4U);
    tx_steer.data[2] = (uint8_t)((tx_steer.data[2] & 0x1FU) | (1U << 5));
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "stale RX tick blocks subsequent steering TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}

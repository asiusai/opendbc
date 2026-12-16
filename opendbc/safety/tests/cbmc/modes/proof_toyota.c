#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid Toyota checksum on monitored RX messages (0x260, 0x1D2, 0x176).
static void toyota_set_valid_checksum(CANPacket_t *msg) {
  uint32_t len = GET_LEN(msg);
  msg->data[len - 1U] = (uint8_t)toyota_compute_checksum(msg);
}

// Helper: clear all 4 wheel-speed fault bits on 0xaa.
static void toyota_clear_wheel_faults(CANPacket_t *msg) {
  msg->data[0] &= (uint8_t)~0x80U;
  msg->data[2] &= (uint8_t)~0x80U;
  msg->data[4] &= (uint8_t)~0x80U;
  msg->data[6] &= (uint8_t)~0x80U;
}

// Helper: set all RX slots to valid and fresh at cbmc_timer_val (constant bound for fast symex).
static void toyota_set_all_rx_valid(void) {
  for (int i = 0; i < (int)MAX_RX_CHECKS; i++) {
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

// Exact TX whitelist predicate matching toyota_init() across all 4 flag combinations.
static bool toyota_is_whitelisted(const CANPacket_t *msg, bool secoc, bool stock_long) {
  bool base = msg_matches(msg, 0x191U, 0U, 8U) ||
              msg_matches(msg, 0x412U, 0U, 8U) ||
              msg_matches(msg, 0x1D2U, 0U, 8U) ||
              msg_matches(msg, 0x343U, 0U, 8U);
  if (secoc) {
    bool secoc_base = base ||
                      msg_matches(msg, 0x2E4U, 0U, 8U) ||
                      msg_matches(msg, 0x131U, 0U, 8U);
    if (stock_long) {
      return secoc_base;
    }
    return secoc_base || msg_matches(msg, 0x183U, 0U, 8U);
  }
  bool std_base = base || msg_matches(msg, 0x2E4U, 0U, 5U);
  if (stock_long) {
    return std_base;
  }
  bool dsu_bus0 = msg_matches(msg, 0x283U, 0U, 7U) ||
                  msg_matches(msg, 0x2E6U, 0U, 8U) ||
                  msg_matches(msg, 0x2E7U, 0U, 8U) ||
                  msg_matches(msg, 0x33EU, 0U, 7U) ||
                  msg_matches(msg, 0x344U, 0U, 8U) ||
                  msg_matches(msg, 0x365U, 0U, 7U) ||
                  msg_matches(msg, 0x366U, 0U, 7U) ||
                  msg_matches(msg, 0x4CBU, 0U, 8U) ||
                  msg_matches(msg, 0x411U, 0U, 8U) ||
                  msg_matches(msg, 0x750U, 0U, 8U);
  bool dsu_bus1 = msg_matches(msg, 0x128U, 1U, 6U) ||
                  msg_matches(msg, 0x141U, 1U, 4U) ||
                  msg_matches(msg, 0x160U, 1U, 8U) ||
                  msg_matches(msg, 0x161U, 1U, 7U) ||
                  msg_matches(msg, 0x470U, 1U, 4U);
  return std_base || dsu_bus0 || dsu_bus1;
}

void proof_toyota_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_TOYOTA, param);

  __CPROVER_assert(status == 0, "SAFETY_TOYOTA init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.toyota_dbc_eps_torque_factor == (int)(param & 0xFFU),
                   "eps torque factor parsed from low byte");
  __CPROVER_assert(safety_a.setup.toyota_alt_brake == ((param & (1U << 8)) != 0U),
                   "toyota_alt_brake flag exact");
  __CPROVER_assert(safety_a.setup.toyota_stock_longitudinal == ((param & (2U << 8)) != 0U),
                   "toyota_stock_longitudinal flag exact");
  __CPROVER_assert(safety_a.setup.toyota_lta == ((param & (4U << 8)) != 0U),
                   "toyota_lta flag exact");
#ifdef ALLOW_DEBUG
  __CPROVER_assert(safety_a.setup.toyota_secoc == ((param & (8U << 8)) != 0U),
                   "ALLOW_DEBUG toyota_secoc flag exact");
#else
  __CPROVER_assert(!safety_a.setup.toyota_secoc,
                   "release build never enables toyota_secoc");
#endif

  bool secoc = safety_a.setup.toyota_secoc;
  bool stock_long = safety_a.setup.toyota_stock_longitudinal;
  bool lta = safety_a.setup.toyota_lta;
  bool alt_brake = safety_a.setup.toyota_alt_brake;

  int expected_tx_len = secoc ? (stock_long ? 6 : 8) : (stock_long ? 5 : 21);
  int expected_rx_len = secoc ? 5 : 4;
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == expected_tx_len,
                   "TX list length exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == expected_rx_len,
                   "RX check count exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");

  if (secoc) {
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[4].msg[0].addr == 0x101U,
                     "SecOC installs 0x101 brake RX check");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[1].msg[0].ignore_quality_flag,
                     "SecOC ignores 0x260 quality flag");
  } else {
    unsigned int expected_brake = alt_brake ? 0x224U : 0x226U;
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[3].msg[0].addr == expected_brake,
                     "non-SecOC installs 0x224 when alt_brake (even with LTA) else 0x226");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[1].msg[0].ignore_quality_flag == !lta,
                     "0x260 quality flag checked if and only if LTA (non-SecOC)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_toyota_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.torque_driver = nondet_valid_sample(-5000, 5000);
  safety_a.state.angle_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.vehicle_speed = nondet_valid_sample(-10000, 80000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -1500 && safety_a.state.desired_torque_last <= 1500);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -1500 && safety_a.state.rt_torque_last <= 1500);
  __CPROVER_assume(safety_a.state.desired_angle_last >= -1657 && safety_a.state.desired_angle_last <= 1657);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 20);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 2);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = toyota_is_whitelisted(&msg, safety_a.setup.toyota_secoc,
                                           safety_a.setup.toyota_stock_longitudinal);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Toyota TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted packet blocked in Toyota TX");
  }
}

void proof_toyota_tx_dual_copy(void) {
  uint16_t param = (uint16_t)(((nondet_uint8_t() & 0x0EU) << 8) | 73U);
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.torque_driver = nondet_valid_sample(-5000, 5000);
  safety_a.state.angle_meas = nondet_valid_sample(-5000, 5000);
  int speed_choices[3] = {0, 15000, 35000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 3U);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_choices[sidx];
  }
  safety_a.state.vehicle_speed.min = speed_choices[sidx];
  safety_a.state.vehicle_speed.max = speed_choices[sidx];
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -1500 && safety_a.state.desired_torque_last <= 1500);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -1500 && safety_a.state.rt_torque_last <= 1500);
  __CPROVER_assume(safety_a.state.desired_angle_last >= -1657 && safety_a.state.desired_angle_last <= 1657);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 20);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 2);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool whitelisted = toyota_is_whitelisted(&msg, safety_a.setup.toyota_secoc,
                                           safety_a.setup.toyota_stock_longitudinal);

  bool allowed = safety_tx_hook(&msg);
  if (!whitelisted || safety_a.state.relay_malfunction) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted or relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_toyota_tx_lka_torque_0x2e4(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -1500 && safety_a.state.desired_torque_last <= 1500);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -1500 && safety_a.state.rt_torque_last <= 1500);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 20);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 2);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();
  sync_safety_copies();

  uint8_t dlc = safety_a.setup.toyota_secoc ? 8U : 5U;
  CANPacket_t msg = nondet_can_packet_for(0x2E4U, 0U, dlc);
  cbmc_timer_val = nondet_uint32_t();

  int torque = to_signed(GET_BYTES_BE(&msg, 1, 2), 16);
  bool steer_req = GET_BIT(&msg, 0U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_lta = safety_a.setup.toyota_lta;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int meas_max = safety_a.state.torque_meas.max;
  int meas_min = safety_a.state.torque_meas.min;
  int valid_cnt_before = safety_a.state.valid_steer_req_count;
  int invalid_cnt_before = safety_a.state.invalid_steer_req_count;
  uint32_t mismatch_elapsed = cbmc_timer_val - safety_a.state.ts_steer_req_mismatch_last;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay malfunction blocks 0x2E4");
  } else if (is_lta) {
    __CPROVER_assert(allowed == ((torque == 0) && !steer_req),
                     "LTA mode blocks any non-zero torque or steer_req on 0x2E4");
  } else {
    if (!controls_before && torque != 0) {
      __CPROVER_assert(!allowed, "non-zero 0x2E4 torque blocked when disengaged");
    }
    if (allowed) {
      __CPROVER_assert(torque >= -1500 && torque <= 1500, "0x2E4 torque bounded by +/-1500");
      if (controls_before) {
        int hi_rl = safety_max_int(last_before, 0) + 15;
        int lo_rl = safety_min_int(last_before, 0) - 15;
        __CPROVER_assert(torque <= hi_rl && torque >= lo_rl, "0x2E4 obeys rate_up = 15");
        int hi_rt = safety_max_int(rt_before, 0) + 450;
        int lo_rt = safety_min_int(rt_before, 0) - 450;
        __CPROVER_assert(torque <= hi_rt && torque >= lo_rt, "0x2E4 obeys max_rt_delta = 450");
        int hi_meas = safety_max_int(last_before - 25, safety_max_int(meas_max, 0) + 350);
        int lo_meas = safety_min_int(last_before + 25, safety_min_int(meas_min, 0) - 350);
        __CPROVER_assert(torque <= hi_meas && torque >= lo_meas, "0x2E4 obeys motor error 350 and rate_down 25");
      }
      if (!steer_req && torque != 0) {
        if (invalid_cnt_before == 0) {
          __CPROVER_assert(valid_cnt_before >= 17 && mismatch_elapsed >= 162000U,
                           "0x2E4 steer_req cut requires 17 valid frames and 162ms interval");
        } else {
          __CPROVER_assert(invalid_cnt_before < 1, "0x2E4 allows at most 1 consecutive steer_req cut");
        }
      }
    }
    if (controls_before && steer_req && torque == 10 && last_before == 0 && rt_before == 0 &&
        meas_max >= 0 && meas_min <= 0) {
      __CPROVER_assert(allowed, "valid small torque while engaged is allowed");
    }
    if (!controls_before) {
      __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                       "torque limiter resets when disengaged");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "0x2E4 preserves dual-copy equality");
}

void proof_toyota_tx_lta_angle_0x191_and_0x131(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-5000, 5000);
  safety_a.state.torque_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.angle_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -1657 && safety_a.state.desired_angle_last <= 1657);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x191U, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool req1 = GET_BIT(&msg, 0U);
  bool req2 = GET_BIT(&msg, 25U);
  bool enabled = req1 || req2;
  uint8_t wd = msg.data[5];
  int angle = to_signed(GET_BYTES_BE(&msg, 1, 2), 16);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_lta = safety_a.setup.toyota_lta;
  int last_before = safety_a.state.desired_angle_last;
  int speed_min = safety_a.state.vehicle_speed.min;
  int max_inact = safety_clamp_int(safety_a.state.angle_meas.max, -1657, 1657) + 1;
  int min_inact = safety_clamp_int(safety_a.state.angle_meas.min, -1657, 1657) - 1;
  bool driver_over = toyota_torque_over_limit(&safety_a.state.torque_driver, 150);
  bool meas_over = toyota_torque_over_limit(&safety_a.state.torque_meas, 1500);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay malfunction blocks 0x191");
  } else if (!is_lta) {
    __CPROVER_assert(allowed == (!enabled && (angle == 0) && (wd == 0U)),
                     "non-LTA mode blocks any 0x191 actuation");
  } else {
    if (req1 != req2) {
      __CPROVER_assert(!allowed, "LTA blocks mismatched STEER_REQUEST and STEER_REQUEST_2");
    }
    if ((wd != 0U) && (wd != 100U)) {
      __CPROVER_assert(!allowed, "LTA blocks TORQUE_WIND_DOWN outside {0, 100}");
    }
    if (!enabled && (wd != 0U)) {
      __CPROVER_assert(!allowed, "LTA blocks non-zero TORQUE_WIND_DOWN when inactive");
    }
    if (!controls_before && (enabled || (wd != 0U))) {
      __CPROVER_assert(!allowed, "LTA blocks active request or wind-down when disengaged");
    }
    if ((driver_over || meas_over) && (wd != 0U)) {
      __CPROVER_assert(!allowed, "LTA requires torque wind-down to 0 when driver or EPS torque exceeds limit");
    }
    if (!enabled && (angle > max_inact || angle < min_inact)) {
      __CPROVER_assert(!allowed, "LTA inactive angle must track measured angle within +/-1");
    }
    if (allowed && enabled && speed_min >= 26000) {
      int hi = last_before + ((last_before > 0) ? 3 : 5);
      int lo = last_before - ((last_before >= 0) ? 5 : 3);
      __CPROVER_assert(angle <= hi && angle >= lo, "LTA highway angle rate bounded by 3 up / 5 down");
    }
    if (controls_before && req1 && req2 && (wd == 100U) && !driver_over && !meas_over &&
        angle == 0 && last_before == 0) {
      __CPROVER_assert(allowed, "clean active 0-deg LTA command while engaged is allowed");
    }
  }

  if (safety_a.setup.toyota_secoc) {
    sync_safety_copies();
    CANPacket_t msg131 = nondet_can_packet_for(0x131U, 0U, 8U);
    bool act131 = GET_BIT(&msg131, 3U) || GET_BIT(&msg131, 0U) ||
                  (msg131.data[2] != 0U) || (msg131.data[3] != 0U);
    bool allowed131 = safety_tx_hook(&msg131);
    __CPROVER_assert(allowed131 == (!relay_before && !act131),
                     "SecOC 0x131 blocks all LTA_2 actuation");
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "0x131 preserves dual-copy equality");
  }
}

// Multi-step safety check: a rejected 0x191 LTA frame while engaged must not advance
// desired_angle_last so that a subsequent accepted frame exceeds the single-frame rate limit.
void proof_toyota_tx_lta_0x191_rejected_rate_bypass(void) {
  uint16_t param = (4U << 8) | 73U;  // LTA
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.angle_meas.values[i] = 100;
    safety_a.state.vehicle_speed.values[i] = 26000;  // 26 m/s -> delta_up = 3, delta_down = 5
    safety_a.state.torque_driver.values[i] = 0;
    safety_a.state.torque_meas.values[i] = 0;
  }
  safety_a.state.angle_meas.min = 100;
  safety_a.state.angle_meas.max = 100;
  safety_a.state.vehicle_speed.min = 26000;
  safety_a.state.vehicle_speed.max = 26000;
  safety_a.state.torque_driver.min = 0;
  safety_a.state.torque_driver.max = 0;
  safety_a.state.torque_meas.min = 0;
  safety_a.state.torque_meas.max = 0;
  safety_a.state.desired_angle_last = 100;
  sync_safety_copies();

  CANPacket_t f1 = nondet_can_packet_for(0x191U, 0U, 8U);
  CANPacket_t f2 = nondet_can_packet_for(0x191U, 0U, 8U);
  cbmc_timer_val = 0U;

  bool allowed1 = safety_tx_hook(&f1);
  bool allowed2 = safety_tx_hook(&f2);

  if (!allowed1 && allowed2) {
    bool req1_2 = GET_BIT(&f2, 0U);
    bool req2_2 = GET_BIT(&f2, 25U);
    int angle2 = to_signed(GET_BYTES_BE(&f2, 1, 2), 16);
    if (req1_2 && req2_2) {
      __CPROVER_assert(angle2 <= 103 && angle2 >= 95,
                       "rejected 0x191 frame must not let next accepted frame exceed single-frame rate limit");
    }
  }
}

void proof_toyota_tx_longitudinal_aeb_uds(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool relay_before = safety_a.state.relay_malfunction;
  bool secoc = safety_a.setup.toyota_secoc;
  bool stock_long = safety_a.setup.toyota_stock_longitudinal;

  uint8_t sel = nondet_uint8_t();
  __CPROVER_assume(sel < 4U);
  CANPacket_t msg;
  bool expected = false;

  if (sel == 0U) {
    msg = nondet_can_packet_for(0x343U, 0U, 8U);
    int accel = to_signed(GET_BYTES_BE(&msg, 0, 2), 16);
    bool cancel_req = GET_BIT(&msg, 24U);
    if (stock_long) {
      expected = !relay_before && cancel_req && (accel == 0);
    } else if (secoc) {
      expected = !relay_before && (accel == 0);
    } else {
      expected = !relay_before && ((accel == 0) || (long_allowed && (accel >= -3500) && (accel <= 2000)));
    }
  } else if (sel == 1U) {
    msg = nondet_can_packet_for(0x183U, 0U, 8U);
    int accel = to_signed(GET_BYTES_BE(&msg, 0, 2), 16);
    expected = secoc && !stock_long && !relay_before &&
               ((accel == 0) || (long_allowed && (accel >= -3500) && (accel <= 2000)));
  } else if (sel == 2U) {
    msg = nondet_can_packet_for(0x283U, 0U, 7U);
    expected = !secoc && !stock_long && !relay_before && (GET_BYTES_64_LE(&msg, 0, 6) == 0ULL);
  } else {
    msg = nondet_can_packet_for(0x750U, 0U, 8U);
    expected = !secoc && !stock_long && !relay_before &&
               (GET_BYTES_64_LE(&msg, 0, 8) == 0x00000000003E020FULL);
  }

  cbmc_timer_val = nondet_uint32_t();
  bool allowed = safety_tx_hook(&msg);
  __CPROVER_assert(allowed == expected, "0x343 / 0x183 / 0x283 / 0x750 TX matches exact specification");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "longitudinal/AEB/UDS preserves dual-copy");
}

// Helper: verify RX UB-freedom, validation, and relay detection with constant-folded table lengths.
static void toyota_check_rx_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");
  cbmc_timer_val = nondet_uint32_t();
  toyota_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_meas = nondet_valid_sample(-10000, 10000);
  safety_a.state.torque_driver = nondet_valid_sample(-10000, 10000);
  safety_a.state.angle_meas = nondet_valid_sample(-10000, 10000);
  safety_a.state.vehicle_speed = nondet_valid_sample(-10000, 80000);
  // Also allow arbitrary eps_factor in [0, 255] without making table pointers symbolic
  safety_a.setup.toyota_dbc_eps_torque_factor = (int)nondet_uint8_t();
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  bool secoc = safety_a.setup.toyota_secoc;
  bool stock_long = safety_a.setup.toyota_stock_longitudinal;
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Toyota RX always exits controls");
  }
  bool relay_addr = (msg.bus == 0U) &&
                    ((msg.addr == 0x191U) || (msg.addr == 0x412U) || (msg.addr == 0x2E4U) ||
                     (!stock_long && (msg.addr == 0x343U)) ||
                     (secoc && (msg.addr == 0x131U)) ||
                     (secoc && !stock_long && (msg.addr == 0x183U)));
  if (cnt_before > 1U && relay_addr) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr on bus 0 sets relay_malfunction");
  }
}

void proof_toyota_rx_no_ub_and_validation(void) {
  // Cover all 6 distinct (RX table, TX table) configurations
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    toyota_check_rx_cfg(73U);                              // LKA + std brake + long
  } else if (cfg == 1U) {
    toyota_check_rx_cfg((1U << 8) | (2U << 8) | 73U);      // LKA + alt brake + stock long
  } else if (cfg == 2U) {
    toyota_check_rx_cfg((4U << 8) | 73U);                  // LTA + std brake + long
  } else if (cfg == 3U) {
    toyota_check_rx_cfg((4U << 8) | (1U << 8) | 73U);      // LTA + alt brake + long
  } else if (cfg == 4U) {
    toyota_check_rx_cfg((8U << 8) | 73U);                  // SecOC + long
  } else {
    toyota_check_rx_cfg((8U << 8) | (2U << 8) | 73U);      // SecOC + stock long
  }
}

static void toyota_check_bad_cs_qf(uint16_t param, uint8_t kind) {
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init");
  toyota_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  CANPacket_t msg;
  bool expect_valid = false;
  if (kind == 0U) {
    uint32_t addr = nondet_bool() ? 0x260U : 0x1D2U;
    msg = nondet_can_packet_for(addr, 0U, 8U);
    __CPROVER_assume(msg.data[7] != (uint8_t)toyota_compute_checksum(&msg));
  } else if (kind == 1U) {
    msg = nondet_can_packet_for(0x176U, 0U, 8U);
    __CPROVER_assume(msg.data[7] != (uint8_t)toyota_compute_checksum(&msg));
  } else if (kind == 2U) {
    msg = nondet_can_packet_for(0xaaU, 0U, 8U);
    uint8_t w = nondet_uint8_t();
    __CPROVER_assume(w < 4U);
    msg.data[w * 2U] |= 0x80U;
  } else {
    msg = nondet_can_packet_for(0x260U, 0U, 8U);
    msg.data[0] |= (1U << 3);  // STEER_ANGLE_INITIALIZING = 1
    toyota_set_valid_checksum(&msg);
    expect_valid = (kind == 4U);
  }

  current_copy = &safety_a;
  safety_ts = cbmc_timer_val;
  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(valid == expect_valid, "bad checksum or quality flag validation exact");
  if (!expect_valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "rejected RX exits controls");
  } else {
    __CPROVER_assert(safety_a.state.angle_meas.values[0] == 0, "initializing angle not written");
  }
}

void proof_toyota_rx_bad_checksum_and_qf(void) {
  uint8_t fault = nondet_uint8_t();
  __CPROVER_assume(fault < 5U);
  cbmc_timer_val = 100000U;

  if (fault == 0U) {
    toyota_check_bad_cs_qf(73U, 0U);
  } else if (fault == 1U) {
#ifdef ALLOW_DEBUG
    toyota_check_bad_cs_qf((8U << 8) | 73U, 1U);
#endif
  } else if (fault == 2U) {
    toyota_check_bad_cs_qf(73U, 2U);
  } else if (fault == 3U) {
    toyota_check_bad_cs_qf((4U << 8) | 73U, 3U);
  } else {
    toyota_check_bad_cs_qf(73U, 4U);
  }
}

void proof_toyota_rx_disengage_and_lta_alt_brake(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 7U);
  cbmc_timer_val = 200000U;
  safety_ts = cbmc_timer_val;

  if (scenario == 0U || scenario == 1U) {
    // Regression folded from proof_fixed_bugs.c: LTA | ALT_BRAKE (0) and LKA | ALT_BRAKE (1)
    // accept 0x224 and disengage on brake rising edge or while moving.
    if (scenario == 0U) {
      __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, (4U << 8) | (1U << 8) | 73U) == 0, "lta+alt_brake init");
    } else {
      __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, (1U << 8) | 73U) == 0, "lka+alt_brake init");
    }
    toyota_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x224U, 0U, 8U);
    msg.data[0] |= (1U << 5);
    __CPROVER_assert(safety_rx_hook(&msg), "Toyota ALT_BRAKE (with or without LTA) accepts 0x224");
    if (!prev_brake || moving) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "0x224 brake rising edge or moving exits controls");
    }
    __CPROVER_assert(!safety_redundancy_fault, "no redundancy fault");
  } else if (scenario == 2U) {
    // Standard brake 0x226 bit 37 exits controls on rising edge or while moving
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, 73U) == 0, "std init");
    toyota_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x226U, 0U, 8U);
    msg.data[4] |= (1U << 5);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0x226 brake accepted");
    if (!prev_brake || moving) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "0x226 brake rising edge or moving exits controls");
    }
  } else if (scenario == 3U) {
    // Standard PCM_CRUISE (0x1D2): cruise rising edge engages, off exits, gas = !bit 4
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, 73U) == 0, "std init");
    toyota_set_all_rx_valid();
    bool prev_cruise = nondet_bool();
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;

    CANPacket_t msg = nondet_can_packet_for(0x1D2U, 0U, 8U);
    toyota_set_valid_checksum(&msg);
    bool cruise = GET_BIT(&msg, 5U);
    bool expected_gas = !GET_BIT(&msg, 4U);

    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x1D2 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "0x1D2 gas_pressed exact");
    if (!cruise) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise off exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before, "cruise held preserves controls");
    }
  } else if (scenario == 4U) {
    // Wheel speeds (0xaa): any single wheel turning sets vehicle_moving even if sum == 0
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, 73U) == 0, "std init");
    toyota_set_all_rx_valid();
    CANPacket_t msg = nondet_can_packet_for(0xaaU, 0U, 8U);
    toyota_clear_wheel_faults(&msg);
    bool any_nonzero = false;
    for (int i = 0; i < 8; i += 2) {
      uint32_t raw = GET_BYTES_BE(&msg, i, 2) & 0x7FFFU;
      if ((int)raw != 6767) {
        any_nonzero = true;
      }
    }
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "valid 0xaa accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == any_nonzero,
                     "vehicle_moving exact: true if any wheel speed != 0");
  } else if (scenario == 5U) {
    // SecOC RX: 0x176 cruise, 0x116 gas, 0x101 brake
#ifdef ALLOW_DEBUG
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, (8U << 8) | 73U) == 0, "secoc init");
    toyota_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    uint8_t sub = nondet_uint8_t();
    __CPROVER_assume(sub < 3U);
    CANPacket_t msg;
    if (sub == 0U) {
      msg = nondet_can_packet_for(0x116U, 0U, 8U);
    } else if (sub == 1U) {
      msg = nondet_can_packet_for(0x101U, 0U, 8U);
      msg.data[0] |= (1U << 3);
    } else {
      msg = nondet_can_packet_for(0x176U, 0U, 8U);
      msg.data[0] &= (uint8_t)~(1U << 5);
      toyota_set_valid_checksum(&msg);
    }
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "SecOC RX accepted");
    if (sub == 0U) {
      __CPROVER_assert(safety_a.state.gas_pressed == (msg.data[1] != 0U), "SecOC gas exact");
    } else {
      __CPROVER_assert(!safety_a.state.controls_allowed, "SecOC brake or cruise off exits controls");
    }
#endif
  } else {
    // 0x260 torque_meas scaling + conservative rounding
    // (all 0..255 eps_factor values are proved UB/overflow-free in proof_toyota_rx_no_ub_and_validation)
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, 73U) == 0, "std init");
    toyota_set_all_rx_valid();

    CANPacket_t msg = nondet_can_packet_for(0x260U, 0U, 8U);
    msg.data[0] &= (uint8_t)~(1U << 3);
    // Test exact scaling on representative EPS torques (0, +/-100, +/-1000, +/-2000) and arbitrary angle
    int raw_choices[7] = {0, 100, -100, 1000, -1000, 2000, -2000};
    uint8_t ridx = nondet_uint8_t();
    __CPROVER_assume(ridx < 7U);
    int raw_eps = raw_choices[ridx];
    uint16_t raw_u16 = (uint16_t)raw_eps;
    msg.data[5] = (uint8_t)(raw_u16 >> 8);
    msg.data[6] = (uint8_t)(raw_u16 & 0xFFU);
    toyota_set_valid_checksum(&msg);

    int expected_meas = (raw_eps * 73) / 100;
    int expected_angle = to_signed(GET_BYTES_BE(&msg, 3, 2), 16);

    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "valid 0x260 accepted");
    __CPROVER_assert(safety_a.state.torque_meas.values[0] == expected_meas, "torque_meas scaled by 73/100 exact");
    __CPROVER_assert(safety_a.state.torque_meas.min <= expected_meas - 1, "torque_meas.min conservative");
    __CPROVER_assert(safety_a.state.torque_meas.max >= expected_meas + 1, "torque_meas.max conservative");
    __CPROVER_assert(safety_a.state.angle_meas.values[0] == expected_angle, "angle_meas updated");
  }
}

static void toyota_check_fwd_and_tick_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "init succeeds");
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool secoc = safety_a.setup.toyota_secoc;
  bool stock_long = safety_a.setup.toyota_stock_longitudinal;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool blocked = (addr == 0x191) || (addr == 0x412) || (addr == 0x2E4) ||
                   (!stock_long && (addr == 0x343)) ||
                   (secoc && (addr == 0x131)) ||
                   (secoc && !stock_long && (addr == 0x183));
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 static blocking exact");
  }

  cbmc_timer_val = 2000000U;
  toyota_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume((int)stale_idx < safety_a.setup.current_safety_config.rx_checks_len);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX sets rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
}

void proof_toyota_fwd_and_tick(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 4U);
  if (cfg == 0U) {
    toyota_check_fwd_and_tick_cfg(73U);                              // non-SecOC + long
  } else if (cfg == 1U) {
    toyota_check_fwd_and_tick_cfg((2U << 8) | 73U);                  // non-SecOC + stock long
  } else if (cfg == 2U) {
    toyota_check_fwd_and_tick_cfg((8U << 8) | 73U);                  // SecOC + long
  } else {
    toyota_check_fwd_and_tick_cfg((8U << 8) | (2U << 8) | 73U);      // SecOC + stock long
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd and tick preserve dual-copy");
}

void proof_toyota_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);
  cbmc_timer_val = 500000U;

  if (event == 0U) {
    // LTA | ALT_BRAKE: 0x224 brake press -> active LTA 0x191 blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, (4U << 8) | (1U << 8) | 73U) == 0, "init");
    toyota_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x224U, 0U, 8U);
    rx.data[0] |= (1U << 5);
    __CPROVER_assert(safety_rx_hook(&rx), "0x224 brake accepted");

    CANPacket_t tx = nondet_can_packet_for(0x191U, 0U, 8U);
    tx.data[0] |= 1U;
    tx.data[3] |= (1U << 1);
    __CPROVER_assert(!safety_tx_hook(&tx), "0x224 brake blocks subsequent active LTA TX");
  } else {
    __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, 73U) == 0, "init");
    toyota_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.cruise_engaged_prev = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    if (event == 1U) {
      CANPacket_t rx = nondet_can_packet_for(0x1D2U, 0U, 8U);
      rx.data[0] |= (1U << 5);
      rx.data[0] &= (uint8_t)~(1U << 4);
      toyota_set_valid_checksum(&rx);
      __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");
      CANPacket_t tx = nondet_can_packet_for(0x343U, 0U, 8U);
      int accel = to_signed(GET_BYTES_BE(&tx, 0, 2), 16);
      __CPROVER_assume(accel != 0);
      __CPROVER_assert(!safety_tx_hook(&tx), "gas press blocks subsequent non-zero accel TX");
    } else if (event == 2U) {
      CANPacket_t rx = nondet_can_packet_for(0x1D2U, 0U, 8U);
      rx.data[0] &= (uint8_t)~(1U << 5);
      toyota_set_valid_checksum(&rx);
      __CPROVER_assert(safety_rx_hook(&rx), "cruise off rx valid");
      CANPacket_t tx = nondet_can_packet_for(0x2E4U, 0U, 5U);
      int torque = to_signed(GET_BYTES_BE(&tx, 1, 2), 16);
      __CPROVER_assume(torque != 0);
      __CPROVER_assert(!safety_tx_hook(&tx), "cruise off blocks subsequent torque TX");
    } else if (event == 3U) {
      CANPacket_t rx = nondet_can_packet_for(0x260U, 0U, 8U);
      rx.data[7] = (uint8_t)(toyota_compute_checksum(&rx) ^ 0xFFU);
      __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");
      CANPacket_t tx = nondet_can_packet_for(0x2E4U, 0U, 5U);
      int torque = to_signed(GET_BYTES_BE(&tx, 1, 2), 16);
      __CPROVER_assume(torque != 0);
      __CPROVER_assert(!safety_tx_hook(&tx), "bad checksum blocks subsequent torque TX");
    } else {
      cbmc_timer_val = 2000000U;
      safety_tick();
      CANPacket_t tx = nondet_can_packet_for(0x2E4U, 0U, 5U);
      int torque = to_signed(GET_BYTES_BE(&tx, 1, 2), 16);
      __CPROVER_assume(torque != 0);
      __CPROVER_assert(!safety_tx_hook(&tx), "stale RX tick blocks subsequent torque TX");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy equality");
}

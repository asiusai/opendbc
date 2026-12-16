#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate valid counter and checksum on any monitored Hyundai RX message.
static void hyundai_set_counter_and_checksum(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == 0x260U) {
    msg->data[7] = (uint8_t)((msg->data[7] & 0xC0U) | ((cnt & 0x3U) << 4));
    uint32_t cs = hyundai_compute_checksum(msg);
    msg->data[7] = (uint8_t)((msg->data[7] & 0xF0U) | (cs & 0xFU));
  } else if (msg->addr == 0x386U) {
    msg->data[1] = (uint8_t)((msg->data[1] & 0x3FU) | ((cnt & 0x3U) << 6));
    msg->data[3] = (uint8_t)((msg->data[3] & 0x3FU) | (((cnt >> 2) & 0x3U) << 6));
    uint32_t cs = hyundai_compute_checksum(msg);
    msg->data[5] = (uint8_t)((msg->data[5] & 0x3FU) | ((cs & 0x3U) << 6));
    msg->data[7] = (uint8_t)((msg->data[7] & 0x3FU) | (((cs >> 2) & 0x3U) << 6));
  } else if (msg->addr == 0x394U) {
    msg->data[1] = (uint8_t)((msg->data[1] & 0x1FU) | ((cnt & 0x7U) << 5));
    uint32_t cs = hyundai_compute_checksum(msg);
    msg->data[6] = (uint8_t)((msg->data[6] & 0xF0U) | (cs & 0xFU));
  } else if (msg->addr == 0x421U) {
    msg->data[7] = (uint8_t)(cnt & 0xFU);
    uint32_t cs = hyundai_compute_checksum(msg);
    msg->data[7] = (uint8_t)((msg->data[7] & 0x0FU) | ((cs & 0xFU) << 4));
  } else if (msg->addr == 0x4F1U) {
    msg->data[3] = (uint8_t)((msg->data[3] & 0x0FU) | ((cnt & 0xFU) << 4));
  } else {
    // 0x371, 0x251, 0x91 have no counter or checksum
  }
}

// Helper: set all RX slots to valid and fresh at cbmc_timer_val (constant bound for fast symex).
// slot0_idx selects 0x260 (0) or 0x371 (1) for the first RX check slot.
static void hyundai_set_all_rx_valid(uint8_t slot0_idx) {
  for (int i = 0; i < (int)MAX_RX_CHECKS; i++) {
    safety_a.state.rx_status[i].msg_seen = true;
    safety_a.state.rx_status[i].index = (i == 0) ? slot0_idx : 0U;
    safety_a.state.rx_status[i].valid_checksum = true;
    safety_a.state.rx_status[i].valid_quality_flag = true;
    safety_a.state.rx_status[i].wrong_counters = 0;
    safety_a.state.rx_status[i].lagging = false;
    safety_a.state.rx_status[i].last_timestamp = cbmc_timer_val;
    safety_a.state.rx_status[i].last_counter = 0U;
  }
  sync_safety_copies();
}

// Exact TX whitelist predicate matching hyundai_init() and hyundai_legacy_init().
static bool hyundai_is_whitelisted(const CANPacket_t *msg) {
  unsigned int scc_bus = safety_a.setup.hyundai_camera_scc ? 2U : 0U;
  bool common = msg_matches(msg, 0x340U, 0U, 8U) ||
                msg_matches(msg, 0x4F1U, scc_bus, 4U) ||
                msg_matches(msg, 0x485U, 0U, 4U);
  if (!safety_a.setup.hyundai_longitudinal) {
    return common;
  }
  bool long_common = common ||
                     msg_matches(msg, 0x420U, 0U, 8U) ||
                     msg_matches(msg, 0x421U, 0U, 8U) ||
                     msg_matches(msg, 0x50AU, 0U, 8U) ||
                     msg_matches(msg, 0x389U, 0U, 8U) ||
                     msg_matches(msg, 0x4A2U, 0U, 2U);
  if (safety_a.setup.hyundai_camera_scc) {
    return long_common;
  }
  return long_common ||
         msg_matches(msg, 0x38DU, 0U, 8U) ||
         msg_matches(msg, 0x483U, 0U, 8U) ||
         msg_matches(msg, 0x7D0U, 0U, 8U);
}

void proof_hyundai_init_and_config(void) {
  uint16_t mode = nondet_bool() ? SAFETY_HYUNDAI : SAFETY_HYUNDAI_LEGACY;
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(mode, param);

  __CPROVER_assert(status == 0, "Hyundai init succeeds for all modes and params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.state.hyundai_last_button_interaction == HYUNDAI_PREV_BUTTON_SAMPLES,
                   "button interaction starts expired (8)");
  __CPROVER_assert(safety_a.setup.hyundai_ev_gas_signal == ((param & 1U) == 1U), "ev_gas flag exact");
  __CPROVER_assert(safety_a.setup.hyundai_hybrid_gas_signal == (((param & 1U) == 0U) && ((param & 2U) == 2U)),
                   "hybrid_gas mutually exclusive with ev_gas");
  __CPROVER_assert(safety_a.setup.hyundai_alt_limits == ((param & 64U) == 64U), "alt_limits flag exact");
  __CPROVER_assert(safety_a.setup.hyundai_fcev_gas_signal == ((param & 256U) == 256U), "fcev_gas flag exact");
  __CPROVER_assert(safety_a.setup.hyundai_alt_limits_2 == ((param & 512U) == 512U), "alt_limits_2 flag exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");

  if (mode == SAFETY_HYUNDAI_LEGACY) {
    __CPROVER_assert(safety_a.setup.hyundai_legacy, "legacy flag set");
    __CPROVER_assert(!safety_a.setup.hyundai_longitudinal, "legacy never enables longitudinal");
    __CPROVER_assert(!safety_a.setup.hyundai_camera_scc, "legacy never enables camera_scc");
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "legacy has 3 TX msgs");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 6, "legacy has 6 RX checks");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[3].msg[0].ignore_checksum &&
                     safety_a.setup.current_safety_config.rx_checks[3].msg[0].ignore_counter,
                     "legacy ignores 0x386 checksum and counter");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[4].msg[0].ignore_checksum &&
                     safety_a.setup.current_safety_config.rx_checks[4].msg[0].ignore_counter,
                     "legacy ignores 0x394 checksum and counter");
  } else {
    __CPROVER_assert(!safety_a.setup.hyundai_legacy, "non-legacy clears legacy flag");
    __CPROVER_assert(safety_a.setup.hyundai_camera_scc == ((param & 8U) == 8U), "camera_scc flag exact");
#ifdef ALLOW_DEBUG
    __CPROVER_assert(safety_a.setup.hyundai_longitudinal == ((param & 4U) == 4U),
                     "ALLOW_DEBUG hyundai_longitudinal exact");
#else
    __CPROVER_assert(!safety_a.setup.hyundai_longitudinal,
                     "release build never enables hyundai_longitudinal");
#endif
    bool hlong = safety_a.setup.hyundai_longitudinal;
    bool camscc = safety_a.setup.hyundai_camera_scc;
    bool fcev = safety_a.setup.hyundai_fcev_gas_signal;
    int expected_tx = hlong ? (camscc ? 8 : 11) : 3;
    int expected_rx = hlong ? (fcev ? 6 : 5) : (camscc ? 6 : (fcev ? 7 : 6));
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == expected_tx, "TX count exact");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == expected_rx, "RX count exact");
    __CPROVER_assert(!safety_a.setup.current_safety_config.rx_checks[3].msg[0].ignore_checksum &&
                     !safety_a.setup.current_safety_config.rx_checks[3].msg[0].ignore_counter,
                     "non-legacy checks 0x386 checksum and counter");
    __CPROVER_assert(!safety_a.setup.current_safety_config.rx_checks[4].msg[0].ignore_checksum &&
                     !safety_a.setup.current_safety_config.rx_checks[4].msg[0].ignore_counter,
                     "non-legacy checks 0x394 checksum and counter");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

static void hyundai_check_tx_whitelist_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -384 && safety_a.state.desired_torque_last <= 384);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -384 && safety_a.state.rt_torque_last <= 384);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 95);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 3);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = hyundai_is_whitelisted(&msg);

  bool allowed = safety_tx_hook(&msg);
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Hyundai TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted packet blocked in Hyundai TX");
  }
}

void proof_hyundai_tx_whitelist_and_relay(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 5U);
  if (cfg == 0U) {
    hyundai_check_tx_whitelist_cfg(SAFETY_HYUNDAI, 0U);
  } else if (cfg == 1U) {
    hyundai_check_tx_whitelist_cfg(SAFETY_HYUNDAI, 8U);       // camera_scc
  } else if (cfg == 2U) {
    hyundai_check_tx_whitelist_cfg(SAFETY_HYUNDAI, 4U);       // long
  } else if (cfg == 3U) {
    hyundai_check_tx_whitelist_cfg(SAFETY_HYUNDAI, 4U | 8U);  // long + camera_scc
  } else {
    hyundai_check_tx_whitelist_cfg(SAFETY_HYUNDAI_LEGACY, 0U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy");
}

static void hyundai_check_steering_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -384 && safety_a.state.desired_torque_last <= 384);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -384 && safety_a.state.rt_torque_last <= 384);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 95);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 3);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x340U, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  int torque = from_offset((GET_BYTES_LE(&msg, 0, 4) >> 16) & 0x7ffU, 1024);
  bool steer_req = GET_BIT(&msg, 27U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int max_tq = safety_a.setup.hyundai_alt_limits_2 ? 170 : (safety_a.setup.hyundai_alt_limits ? 270 : 384);
  int rate_up = (safety_a.setup.hyundai_alt_limits_2 || safety_a.setup.hyundai_alt_limits) ? 2 : 3;
  int rate_dn = (safety_a.setup.hyundai_alt_limits_2 || safety_a.setup.hyundai_alt_limits) ? 3 : 7;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_max = safety_a.state.torque_driver.max;
  int drv_min = safety_a.state.torque_driver.min;
  int valid_cnt_before = safety_a.state.valid_steer_req_count;
  int invalid_cnt_before = safety_a.state.invalid_steer_req_count;
  uint32_t mismatch_elapsed = cbmc_timer_val - safety_a.state.ts_steer_req_mismatch_last;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay malfunction blocks 0x340");
  }
  if (!controls_before && torque != 0) {
    __CPROVER_assert(!allowed, "non-zero 0x340 torque blocked when disengaged");
  }
  if (allowed) {
    __CPROVER_assert(torque >= -max_tq && torque <= max_tq, "0x340 torque within tier max_torque");
    if (controls_before) {
      int hi_rl = safety_max_int(last_before, 0) + rate_up;
      int lo_rl = safety_min_int(last_before, 0) - rate_up;
      __CPROVER_assert(torque <= hi_rl && torque >= lo_rl, "0x340 obeys tier max_rate_up");
      int hi_rt = safety_max_int(rt_before, 0) + 112;
      int lo_rt = safety_min_int(rt_before, 0) - 112;
      __CPROVER_assert(torque <= hi_rt && torque >= lo_rt, "0x340 obeys max_rt_delta = 112");
      int drv_hi = safety_max_int(max_tq + ((50 + drv_max) * 2), 0);
      int drv_lo = safety_min_int(-max_tq + ((-50 + drv_min) * 2), 0);
      int hi_all = safety_max_int(last_before - rate_dn, drv_hi);
      int lo_all = safety_min_int(last_before + rate_dn, drv_lo);
      __CPROVER_assert(torque <= hi_all && torque >= lo_all, "0x340 obeys driver torque limit and rate_down");
    }
    if (!steer_req && torque != 0) {
      if (invalid_cnt_before == 0) {
        __CPROVER_assert(valid_cnt_before >= 89 && mismatch_elapsed >= 810000U,
                         "0x340 steer_req cut requires 89 valid frames and 810ms interval");
      } else {
        __CPROVER_assert(invalid_cnt_before < 2, "0x340 allows at most 2 consecutive cut frames");
      }
    }
  }
  if (!relay_before && controls_before && steer_req && torque == 2 && last_before == 0 && rt_before == 0 &&
      drv_max >= 0 && drv_min <= 0) {
    __CPROVER_assert(allowed, "clean small torque command while engaged is allowed");
  }
  if (!controls_before) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque limiter resets when disengaged");
  }
}

void proof_hyundai_tx_steering_0x340(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 5U);
  if (cfg == 0U) {
    hyundai_check_steering_cfg(SAFETY_HYUNDAI, 0U);            // default: 384 / 3 / 7
  } else if (cfg == 1U) {
    hyundai_check_steering_cfg(SAFETY_HYUNDAI, 64U);           // ALT_LIMITS: 270 / 2 / 3
  } else if (cfg == 2U) {
    hyundai_check_steering_cfg(SAFETY_HYUNDAI, 512U);          // ALT_LIMITS_2: 170 / 2 / 3
  } else if (cfg == 3U) {
    hyundai_check_steering_cfg(SAFETY_HYUNDAI, 64U | 512U);    // ALT_LIMITS_2 precedence
  } else {
    hyundai_check_steering_cfg(SAFETY_HYUNDAI_LEGACY, 0U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "0x340 preserves dual-copy");
}

static void hyundai_check_long_aeb_uds_btn_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool cruise_prev = safety_a.state.cruise_engaged_prev;
  bool relay_before = safety_a.state.relay_malfunction;
  bool hlong = safety_a.setup.hyundai_longitudinal;
  bool camscc = safety_a.setup.hyundai_camera_scc;

  uint8_t sel = nondet_uint8_t();
  __CPROVER_assume(sel < 4U);
  CANPacket_t msg;
  bool expected = false;

  if (sel == 0U) {
    msg = nondet_can_packet_for(0x421U, 0U, 8U);
    int raw = from_offset(GET_BYTES_LE(&msg, 3, 2) & 0x7FFU, 1023);
    int val = from_offset(GET_BYTES_LE(&msg, 4, 2) >> 5, 1023);
    bool aeb = (msg.data[2] != 0U) || GET_BIT(&msg, 54U) || GET_BIT(&msg, 55U);
    bool raw_ok = (raw == 0) || (long_allowed && (raw >= -350) && (raw <= 200));
    bool val_ok = (val == 0) || (long_allowed && (val >= -350) && (val <= 200));
    expected = hlong && !relay_before && !aeb && raw_ok && val_ok;
  } else if (sel == 1U) {
    msg = nondet_can_packet_for(0x38DU, 0U, 8U);
    bool aeb = (msg.data[1] != 0U) || GET_BIT(&msg, 20U) || GET_BIT(&msg, 31U);
    expected = hlong && !camscc && !relay_before && !aeb;
  } else if (sel == 2U) {
    msg = nondet_can_packet_for(0x7D0U, 0U, 8U);
    bool tester_present = GET_BYTES_64_LE(&msg, 0, 8) == 0x0000000000803E02ULL;
    expected = hlong && !camscc && !relay_before && tester_present;
  } else {
    uint8_t scc_bus = camscc ? 2U : 0U;
    msg = nondet_can_packet_for(0x4F1U, scc_bus, 4U);
    uint8_t btn = msg.data[0] & 0x7U;
    if (hlong) {
      expected = !relay_before;
    } else {
      bool ok_res = (btn == HYUNDAI_BTN_RESUME) && controls_before;
      bool ok_can = (btn == HYUNDAI_BTN_CANCEL) && cruise_prev;
      expected = !relay_before && (ok_res || ok_can);
    }
  }

  cbmc_timer_val = nondet_uint32_t();
  bool allowed = safety_tx_hook(&msg);
  __CPROVER_assert(allowed == expected, "0x421 / 0x38D / 0x7D0 / 0x4F1 TX specification exact");
}

void proof_hyundai_tx_longitudinal_aeb_uds_buttons(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 5U);
  if (cfg == 0U) {
    hyundai_check_long_aeb_uds_btn_cfg(SAFETY_HYUNDAI, 0U);
  } else if (cfg == 1U) {
    hyundai_check_long_aeb_uds_btn_cfg(SAFETY_HYUNDAI, 8U);
  } else if (cfg == 2U) {
    hyundai_check_long_aeb_uds_btn_cfg(SAFETY_HYUNDAI, 4U);
  } else if (cfg == 3U) {
    hyundai_check_long_aeb_uds_btn_cfg(SAFETY_HYUNDAI, 4U | 8U);
  } else {
    hyundai_check_long_aeb_uds_btn_cfg(SAFETY_HYUNDAI_LEGACY, 4U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy");
}

static void hyundai_check_rx_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  cbmc_timer_val = nondet_uint32_t();
  hyundai_set_all_rx_valid(nondet_bool() ? 1U : 0U);
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.hyundai_last_button_interaction = nondet_uint8_t();
  __CPROVER_assume(safety_a.state.hyundai_last_button_interaction <= HYUNDAI_PREV_BUTTON_SAMPLES);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Hyundai RX always exits controls");
  }
  if (cnt_before > 1U) {
    for (int i = 0; i < safety_a.setup.current_safety_config.tx_msgs_len; i++) {
      const CanMsg *m = &safety_a.setup.current_safety_config.tx_msgs[i];
      if (m->check_relay && (m->addr == msg.addr) && (m->bus == msg.bus)) {
        __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr seen sets relay_malfunction");
      }
    }
  }
}

void proof_hyundai_rx_no_ub_and_validation(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    hyundai_check_rx_cfg(SAFETY_HYUNDAI, 0U);
  } else if (cfg == 1U) {
    hyundai_check_rx_cfg(SAFETY_HYUNDAI, 8U);         // camera_scc
  } else if (cfg == 2U) {
    hyundai_check_rx_cfg(SAFETY_HYUNDAI, 256U);       // FCEV
  } else if (cfg == 3U) {
    hyundai_check_rx_cfg(SAFETY_HYUNDAI, 4U);         // long
  } else if (cfg == 4U) {
    hyundai_check_rx_cfg(SAFETY_HYUNDAI, 4U | 8U);    // long + camera_scc
  } else {
    hyundai_check_rx_cfg(SAFETY_HYUNDAI_LEGACY, 0U);
  }
}

static void hyundai_check_bad_cs_cnt_mode(uint16_t mode) {
  __CPROVER_assert(set_safety_hooks(mode, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  hyundai_set_all_rx_valid(0U);
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx == 0U || idx == 2U || idx == 3U || idx == 4U || idx == 5U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  bool test_counter = nondet_bool();
  if (!test_counter) {
    __CPROVER_assume(idx != 2U);
    uint32_t cs = hyundai_compute_checksum(&msg);
    __CPROVER_assume(hyundai_get_checksum(&msg) != cs);
  } else {
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();
    uint8_t bad_cnt = nondet_uint8_t();
    __CPROVER_assume(bad_cnt <= m->max_counter && bad_cnt != 1U);
    hyundai_set_counter_and_checksum(&msg, bad_cnt);
  }

  bool valid = safety_rx_hook(&msg);
  if ((mode == SAFETY_HYUNDAI_LEGACY) && ((idx == 3U) || (idx == 4U))) {
    __CPROVER_assert(valid, "legacy ignores checksum and counter on 0x386 and 0x394");
  } else {
    __CPROVER_assert(!valid && !safety_a.state.controls_allowed,
                     "bad checksum or wrong counter rejects RX and exits controls");
  }
}

void proof_hyundai_rx_bad_checksum_and_counter(void) {
  if (nondet_bool()) {
    hyundai_check_bad_cs_cnt_mode(SAFETY_HYUNDAI);
  } else {
    hyundai_check_bad_cs_cnt_mode(SAFETY_HYUNDAI_LEGACY);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX validation preserves dual-copy");
}

void proof_hyundai_rx_disengage_and_buttons(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 8U);
  cbmc_timer_val = 200000U;
  safety_ts = cbmc_timer_val;

  if (scenario == 0U) {
    // SCC12 cruise check: rising edge only engages if button interaction < 8; off ALWAYS exits
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 0U) == 0, "init");
    hyundai_set_all_rx_valid(0U);
    bool prev_cruise = nondet_bool();
    bool controls_before = nondet_bool();
    uint8_t btn_age = nondet_uint8_t();
    __CPROVER_assume(btn_age <= HYUNDAI_PREV_BUTTON_SAMPLES);
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    safety_a.state.hyundai_last_button_interaction = btn_age;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x421U, 0U, 8U);
    hyundai_set_counter_and_checksum(&msg, 1U);
    bool engaged = ((GET_BYTES_LE(&msg, 0, 4) >> 13) & 0x3U) != 0U;
    __CPROVER_assert(safety_rx_hook(&msg), "0x421 accepted");
    if (!engaged) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "SCC12 off exits controls");
    } else if (!prev_cruise && (btn_age < HYUNDAI_PREV_BUTTON_SAMPLES)) {
      __CPROVER_assert(safety_a.state.controls_allowed, "SCC12 rising edge with recent button engages");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "SCC12 rising edge without recent button press denied");
    }
  } else if (scenario == 1U) {
    // Longitudinal CLU11 button enable/cancel under ALLOW_DEBUG
#ifdef ALLOW_DEBUG
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 4U) == 0, "long init");
    hyundai_set_all_rx_valid(0U);
    uint8_t prev_btn = nondet_uint8_t();
    __CPROVER_assume(prev_btn < 8U);
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_button_prev = prev_btn;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x4F1U, 0U, 4U);
    hyundai_set_counter_and_checksum(&msg, 1U);
    uint8_t btn = msg.data[0] & 0x7U;
    bool set_fall = (btn != HYUNDAI_BTN_SET) && (prev_btn == HYUNDAI_BTN_SET);
    bool res_fall = (btn != HYUNDAI_BTN_RESUME) && (prev_btn == HYUNDAI_BTN_RESUME);
    bool cancel = (btn == HYUNDAI_BTN_CANCEL);
    __CPROVER_assert(safety_rx_hook(&msg), "0x4F1 accepted");
    if (cancel) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "CANCEL press exits controls");
    } else if (set_fall || res_fall) {
      __CPROVER_assert(safety_a.state.controls_allowed, "SET/RESUME falling edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before, "other button preserves controls");
    }
#endif
  } else if (scenario == 2U) {
    // Brake press on TCS13 (0x394)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 0U) == 0, "init");
    hyundai_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brk = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x394U, 0U, 8U);
    hyundai_set_counter_and_checksum(&msg, 1U);
    bool brk = ((msg.data[5] >> 5) & 0x3U) == 0x2U;
    __CPROVER_assert(safety_rx_hook(&msg), "0x394 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "0x394 brake_pressed exact");
    if (brk && (!prev_brk || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "0x394 brake exits controls");
    }
  } else if (scenario == 3U) {
    // ICE gas (0x260) and ignored 0x371
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 0U) == 0, "ICE init");
    bool use_371 = nondet_bool();
    hyundai_set_all_rx_valid(use_371 ? 1U : 0U);
    safety_a.state.gas_pressed = false;
    sync_safety_copies();
    if (!use_371) {
      CANPacket_t msg = nondet_can_packet_for(0x260U, 0U, 8U);
      hyundai_set_counter_and_checksum(&msg, 1U);
      __CPROVER_assert(safety_rx_hook(&msg), "0x260 accepted");
      __CPROVER_assert(safety_a.state.gas_pressed == ((msg.data[7] >> 6) != 0U), "ICE gas exact");
    } else {
      CANPacket_t msg = nondet_can_packet_for(0x371U, 0U, 8U);
      __CPROVER_assert(safety_rx_hook(&msg), "0x371 accepted");
      __CPROVER_assert(!safety_a.state.gas_pressed, "ICE ignores 0x371 gas");
    }
  } else if (scenario == 4U) {
    // EV gas (0x371)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 1U) == 0, "EV init");
    hyundai_set_all_rx_valid(1U);
    CANPacket_t msg = nondet_can_packet_for(0x371U, 0U, 8U);
    bool expected = ((msg.data[3] >> 7) | (msg.data[4] & 0x7FU)) != 0U;
    __CPROVER_assert(safety_rx_hook(&msg), "EV 0x371 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected, "EV gas exact");
  } else if (scenario == 5U) {
    // Hybrid gas (0x371)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 2U) == 0, "HEV init");
    hyundai_set_all_rx_valid(1U);
    CANPacket_t msg = nondet_can_packet_for(0x371U, 0U, 8U);
    __CPROVER_assert(safety_rx_hook(&msg), "HEV 0x371 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == (msg.data[7] != 0U), "Hybrid gas exact");
  } else if (scenario == 6U) {
    // FCEV gas (0x91)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 256U) == 0, "FCEV init");
    hyundai_set_all_rx_valid(0U);
    CANPacket_t msg = nondet_can_packet_for(0x91U, 0U, 8U);
    __CPROVER_assert(safety_rx_hook(&msg), "FCEV 0x91 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == (msg.data[6] != 0U), "FCEV gas exact");
  } else {
    // WHL_SPD11 (0x386) moving threshold and MDPS12 (0x251) driver torque
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 0U) == 0, "init");
    hyundai_set_all_rx_valid(0U);
    if (nondet_bool()) {
      CANPacket_t msg = nondet_can_packet_for(0x386U, 0U, 8U);
      hyundai_set_counter_and_checksum(&msg, 1U);
      uint32_t fl = GET_BYTES_LE(&msg, 0, 2) & 0x3FFFU;
      uint32_t rr = GET_BYTES_LE(&msg, 6, 2) & 0x3FFFU;
      __CPROVER_assert(safety_rx_hook(&msg), "0x386 accepted");
      __CPROVER_assert(safety_a.state.vehicle_moving == ((fl > 12U) || (rr > 12U)),
                       "0x386 standstill threshold exact");
    } else {
      CANPacket_t msg = nondet_can_packet_for(0x251U, 0U, 8U);
      int expected_drv = from_offset(GET_BYTES_LE(&msg, 0, 2) & 0x7ffU, 1024);
      __CPROVER_assert(safety_rx_hook(&msg), "0x251 accepted");
      __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_drv, "0x251 driver torque exact");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy");
}

static void hyundai_check_fwd_and_tick_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool hlong = safety_a.setup.hyundai_longitudinal;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool blocked = (addr == 0x340) || (addr == 0x485) ||
                   (hlong && ((addr == 0x420) || (addr == 0x421) || (addr == 0x50A) || (addr == 0x389)));
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 static blocking exact");
  }

  cbmc_timer_val = 2000000U;
  hyundai_set_all_rx_valid(0U);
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

void proof_hyundai_fwd_and_tick(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 5U);
  if (cfg == 0U) {
    hyundai_check_fwd_and_tick_cfg(SAFETY_HYUNDAI, 0U);
  } else if (cfg == 1U) {
    hyundai_check_fwd_and_tick_cfg(SAFETY_HYUNDAI, 8U);
  } else if (cfg == 2U) {
    hyundai_check_fwd_and_tick_cfg(SAFETY_HYUNDAI, 4U);
  } else if (cfg == 3U) {
    hyundai_check_fwd_and_tick_cfg(SAFETY_HYUNDAI, 4U | 8U);
  } else {
    hyundai_check_fwd_and_tick_cfg(SAFETY_HYUNDAI_LEGACY, 0U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd and tick preserve dual-copy");
}

void proof_hyundai_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);
  cbmc_timer_val = 500000U;

  if (event == 2U) {
    // Gas press on 0x260 (under ALLOW_DEBUG long) -> non-zero 0x421 accel blocked
#ifdef ALLOW_DEBUG
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 4U) == 0, "long init");
    hyundai_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x260U, 0U, 8U);
    rx.data[7] |= 0x40U;
    hyundai_set_counter_and_checksum(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");

    CANPacket_t tx = nondet_can_packet_for(0x421U, 0U, 8U);
    int raw = from_offset(GET_BYTES_LE(&tx, 3, 2) & 0x7FFU, 1023);
    __CPROVER_assume(raw != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "gas press blocks non-zero 0x421 accel TX");
#endif
  } else {
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI, 0U) == 0, "init");
    hyundai_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.cruise_engaged_prev = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    if (event == 0U) {
      CANPacket_t rx = nondet_can_packet_for(0x394U, 0U, 8U);
      rx.data[5] = (uint8_t)((rx.data[5] & ~(0x3U << 5)) | (0x2U << 5));
      hyundai_set_counter_and_checksum(&rx, 1U);
      __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");
    } else if (event == 1U) {
      CANPacket_t rx = nondet_can_packet_for(0x421U, 0U, 8U);
      rx.data[1] &= (uint8_t)~(0x3U << 5);
      hyundai_set_counter_and_checksum(&rx, 1U);
      __CPROVER_assert(safety_rx_hook(&rx), "cruise off rx valid");
    } else if (event == 3U) {
      CANPacket_t rx = nondet_can_packet_for(0x386U, 0U, 8U);
      uint32_t cs = hyundai_compute_checksum(&rx);
      __CPROVER_assume(hyundai_get_checksum(&rx) != cs);
      __CPROVER_assert(!safety_rx_hook(&rx), "bad 0x386 checksum rejected");
    } else {
      cbmc_timer_val = 2000000U;
      safety_tick();
    }

    CANPacket_t tx = nondet_can_packet_for(0x340U, 0U, 8U);
    int torque = from_offset((GET_BYTES_LE(&tx, 0, 4) >> 16) & 0x7ffU, 1024);
    __CPROVER_assume(torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "disengage/fault blocks subsequent 0x340 steering");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy equality");
}

#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate valid 2-bit counter and 4-bit Honda checksum in the final byte.
static void honda_set_counter_and_checksum(CANPacket_t *msg, uint8_t cnt) {
  uint32_t last = GET_LEN(msg) - 1U;
  msg->data[last] = (uint8_t)((msg->data[last] & 0xC0U) | ((cnt & 0x3U) << 4));
  uint32_t cs = honda_compute_checksum(msg);
  msg->data[last] = (uint8_t)((msg->data[last] & 0xF0U) | (cs & 0xFU));
}

// Helper: set all RX slots to valid and fresh at cbmc_timer_val (constant bound for fast symex).
// slot0_idx selects 0x1A6 (0) or 0x296 (1) for the first RX check slot.
static void honda_set_all_rx_valid(uint8_t slot0_idx) {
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

// Exact TX whitelist predicate matching honda_nidec_init() and honda_bosch_init().
static bool honda_is_whitelisted(const CANPacket_t *msg, uint16_t mode) {
  if (mode == SAFETY_HONDA_NIDEC) {
    return msg_matches(msg, 0xE4U, 0U, 5U) ||
           msg_matches(msg, 0x194U, 0U, 4U) ||
           msg_matches(msg, 0x1FAU, 0U, 8U) ||
           msg_matches(msg, 0x30CU, 0U, 8U) ||
           msg_matches(msg, 0x33DU, 0U, 5U);
  }
  if (safety_a.setup.honda_bosch_radarless) {
    if (safety_a.setup.honda_bosch_long) {
      return msg_matches(msg, 0xE4U, 0U, 5U) ||
             msg_matches(msg, 0x33DU, 0U, 8U) ||
             msg_matches(msg, 0x1C8U, 0U, 8U) ||
             msg_matches(msg, 0x30CU, 0U, 8U);
    }
    return msg_matches(msg, 0xE4U, 0U, 5U) ||
           msg_matches(msg, 0x296U, 2U, 4U) ||
           msg_matches(msg, 0x33DU, 0U, 8U);
  }
  if (safety_a.setup.honda_bosch_canfd) {
    return msg_matches(msg, 0xE4U, 0U, 5U) ||
           msg_matches(msg, 0x296U, 0U, 4U) ||
           msg_matches(msg, 0x33DU, 0U, 8U);
  }
  if (safety_a.setup.honda_bosch_long) {
    return msg_matches(msg, 0xE4U, 1U, 5U) ||
           msg_matches(msg, 0x1DFU, 1U, 8U) ||
           msg_matches(msg, 0x1EFU, 1U, 8U) ||
           msg_matches(msg, 0x1FAU, 1U, 8U) ||
           msg_matches(msg, 0x30CU, 1U, 8U) ||
           msg_matches(msg, 0x33DU, 1U, 5U) ||
           msg_matches(msg, 0x33DU, 1U, 8U) ||
           msg_matches(msg, 0x33DAU, 1U, 5U) ||
           msg_matches(msg, 0x33DBU, 1U, 8U) ||
           msg_matches(msg, 0x39FU, 1U, 8U) ||
           msg_matches(msg, 0x18DAB0F1U, 1U, 8U);
  }
  return msg_matches(msg, 0xE4U, 0U, 5U) ||
         msg_matches(msg, 0xE5U, 0U, 8U) ||
         msg_matches(msg, 0x296U, 1U, 4U) ||
         msg_matches(msg, 0x33DU, 0U, 5U) ||
         msg_matches(msg, 0x33DU, 0U, 8U) ||
         msg_matches(msg, 0x33DAU, 0U, 5U) ||
         msg_matches(msg, 0x33DBU, 0U, 8U);
}

void proof_honda_init_and_config(void) {
  uint16_t mode = nondet_bool() ? SAFETY_HONDA_NIDEC : SAFETY_HONDA_BOSCH;
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(mode, param);

  __CPROVER_assert(status == 0, "Honda init succeeds for all modes and params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.state.honda_fwd_brake, "honda_fwd_brake starts false");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");

  if (mode == SAFETY_HONDA_NIDEC) {
    __CPROVER_assert(safety_a.setup.honda_hw == HONDA_NIDEC, "Nidec sets HONDA_NIDEC");
    __CPROVER_assert(!safety_a.setup.honda_alt_brake_msg && !safety_a.setup.honda_bosch_long &&
                     !safety_a.setup.honda_bosch_radarless && !safety_a.setup.honda_bosch_canfd,
                     "Nidec clears all Bosch flags");
    __CPROVER_assert(honda_get_pt_bus() == 0U, "Nidec PT bus is 0");
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 5, "Nidec has 5 TX msgs");
    bool nidec_alt = (param & 4U) == 4U;
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == (nidec_alt ? 4 : 5),
                     "Nidec RX check count exact");
  } else {
    __CPROVER_assert(safety_a.setup.honda_hw == HONDA_BOSCH, "Bosch sets HONDA_BOSCH");
    __CPROVER_assert(safety_a.setup.honda_alt_brake_msg == ((param & 1U) == 1U), "alt_brake flag exact");
    __CPROVER_assert(safety_a.setup.honda_bosch_radarless == ((param & 8U) == 8U), "radarless flag exact");
    __CPROVER_assert(safety_a.setup.honda_bosch_canfd == ((param & 16U) == 16U), "canfd flag exact");
#ifdef ALLOW_DEBUG
    __CPROVER_assert(safety_a.setup.honda_bosch_long == ((param & 2U) == 2U),
                     "ALLOW_DEBUG honda_bosch_long flag exact");
#else
    __CPROVER_assert(!safety_a.setup.honda_bosch_long,
                     "release build never enables honda_bosch_long");
#endif
    bool radarless = safety_a.setup.honda_bosch_radarless;
    bool canfd = safety_a.setup.honda_bosch_canfd;
    bool bosch_long = safety_a.setup.honda_bosch_long;
    bool alt_brk = safety_a.setup.honda_alt_brake_msg;

    unsigned int expected_pt = (radarless || canfd) ? 0U : 1U;
    __CPROVER_assert(honda_get_pt_bus() == expected_pt, "Bosch PT bus exact");
    __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == (alt_brk ? 5 : 4),
                     "Bosch RX check count exact");
    int expected_tx = radarless ? (bosch_long ? 4 : 3) : (canfd ? 3 : (bosch_long ? 11 : 7));
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == expected_tx,
                     "Bosch TX count exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

static void honda_check_tx_whitelist_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.honda_fwd_brake = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool fwd_brake_before = safety_a.state.honda_fwd_brake;
  bool whitelisted = honda_is_whitelisted(&msg, mode);
  unsigned int bus_pt = honda_get_pt_bus();

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Honda TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted packet blocked in Honda TX");
  }
  if (fwd_brake_before && msg_matches(&msg, 0x1FAU, bus_pt)) {
    __CPROVER_assert(!allowed, "stock AEB forwarding blocks openpilot 0x1FA brake TX");
  }
}

void proof_honda_tx_whitelist_and_relay(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    honda_check_tx_whitelist_cfg(SAFETY_HONDA_NIDEC, 0U);
  } else if (cfg == 1U) {
    honda_check_tx_whitelist_cfg(SAFETY_HONDA_BOSCH, 0U);
  } else if (cfg == 2U) {
    honda_check_tx_whitelist_cfg(SAFETY_HONDA_BOSCH, 2U);      // Bosch long
  } else if (cfg == 3U) {
    honda_check_tx_whitelist_cfg(SAFETY_HONDA_BOSCH, 8U);      // Radarless
  } else if (cfg == 4U) {
    honda_check_tx_whitelist_cfg(SAFETY_HONDA_BOSCH, 8U | 2U); // Radarless long
  } else {
    honda_check_tx_whitelist_cfg(SAFETY_HONDA_BOSCH, 16U);     // CANFD
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy");
}

static void honda_check_steering_buttons_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool radarless = safety_a.setup.honda_bosch_radarless;
  bool canfd = safety_a.setup.honda_bosch_canfd;
  bool bosch_long = safety_a.setup.honda_bosch_long;

  uint8_t sel = nondet_uint8_t();
  __CPROVER_assume(sel < 5U);
  CANPacket_t msg;
  bool expected = false;

  if (sel == 0U) {
    uint8_t steer_bus = ((mode == SAFETY_HONDA_BOSCH) && !radarless && !canfd && bosch_long) ? 1U : 0U;
    msg = nondet_can_packet_for(0xE4U, steer_bus, 5U);
    bool steer_applied = (msg.data[0] | msg.data[1]) != 0U;
    expected = !relay_before && (controls_before || !steer_applied);
  } else if (sel == 1U) {
    msg = nondet_can_packet_for(0x194U, 0U, 4U);
    bool steer_applied = (msg.data[0] | msg.data[1]) != 0U;
    expected = (mode == SAFETY_HONDA_NIDEC) && !relay_before && (controls_before || !steer_applied);
  } else if (sel == 2U) {
    msg = nondet_can_packet_for(0xE5U, 0U, 8U);
    bool valid_payload = (GET_BYTES_64_LE(&msg, 0, 8) & 0x00FFFFFFFFFFFFFFULL) == 0x0000000010800004ULL;
    expected = (mode == SAFETY_HONDA_BOSCH) && !radarless && !canfd && !bosch_long &&
               !relay_before && valid_payload;
  } else if (sel == 3U) {
    uint8_t btn_bus = radarless ? 2U : (canfd ? 0U : 1U);
    msg = nondet_can_packet_for(0x296U, btn_bus, 4U);
    uint8_t btn = (msg.data[0] >> 5) & 0x7U;
    bool has_296 = (mode == SAFETY_HONDA_BOSCH) && (canfd ? !radarless : !bosch_long);
    expected = has_296 && !relay_before && (controls_before || (btn == HONDA_BTN_CANCEL));
  } else {
    msg = nondet_can_packet_for(0x18DAB0F1U, 1U, 8U);
    bool tester_present = GET_BYTES_64_LE(&msg, 0, 8) == 0x0000000000803E02ULL;
    expected = (mode == SAFETY_HONDA_BOSCH) && !radarless && !canfd && bosch_long &&
               !relay_before && tester_present;
  }

  cbmc_timer_val = nondet_uint32_t();
  bool allowed = safety_tx_hook(&msg);
  __CPROVER_assert(allowed == expected, "steering, supplemental, buttons, and UDS TX exact");
}

void proof_honda_tx_steering_buttons_supplemental_uds(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    honda_check_steering_buttons_cfg(SAFETY_HONDA_NIDEC, 0U);
  } else if (cfg == 1U) {
    honda_check_steering_buttons_cfg(SAFETY_HONDA_BOSCH, 0U);
  } else if (cfg == 2U) {
    honda_check_steering_buttons_cfg(SAFETY_HONDA_BOSCH, 2U);
  } else if (cfg == 3U) {
    honda_check_steering_buttons_cfg(SAFETY_HONDA_BOSCH, 8U);
  } else if (cfg == 4U) {
    honda_check_steering_buttons_cfg(SAFETY_HONDA_BOSCH, 8U | 2U);
  } else {
    honda_check_steering_buttons_cfg(SAFETY_HONDA_BOSCH, 16U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy");
}

static void honda_check_long_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.honda_fwd_brake = nondet_bool();
  sync_safety_copies();

  bool long_allowed = safety_a.state.controls_allowed && !safety_a.state.gas_pressed_prev;
  bool relay_before = safety_a.state.relay_malfunction;
  bool fwd_brake_before = safety_a.state.honda_fwd_brake;
  bool radarless = safety_a.setup.honda_bosch_radarless;
  bool canfd = safety_a.setup.honda_bosch_canfd;
  bool bosch_long = safety_a.setup.honda_bosch_long;
  unsigned int bus_pt = honda_get_pt_bus();

  uint8_t sel = nondet_uint8_t();
  __CPROVER_assume(sel < 4U);
  CANPacket_t msg;
  bool expected = false;

  if (sel == 0U) {
    msg = nondet_can_packet_for(0x30CU, (uint8_t)bus_pt, 8U);
    uint32_t pcm_speed = GET_BYTES_BE(&msg, 0, 2);
    int pcm_gas = (int)msg.data[2];
    bool has_30c = (mode == SAFETY_HONDA_NIDEC) || (bosch_long && (radarless || !canfd));
    bool valid_cmd = (long_allowed && (pcm_gas <= 198)) || ((pcm_speed == 0U) && (pcm_gas == 0));
    expected = has_30c && !relay_before && valid_cmd;
  } else if (sel == 1U) {
    msg = nondet_can_packet_for(0x1FAU, (uint8_t)bus_pt, 8U);
    uint32_t brk = GET_BYTES_BE(&msg, 0, 2) >> 6;
    bool aeb = GET_BIT(&msg, 29U) || ((msg.data[3] & 0x7U) != 0U) || ((msg.data[5] & 0x3U) != 0U);
    bool has_1fa = (mode == SAFETY_HONDA_NIDEC) || (!radarless && !canfd && bosch_long);
    bool valid_cmd = !fwd_brake_before && !aeb && (brk <= 255U) && (long_allowed || (brk == 0U));
    expected = has_1fa && !relay_before && valid_cmd;
  } else if (sel == 2U) {
    msg = nondet_can_packet_for(0x1DFU, 1U, 8U);
    int accel = to_signed(GET_BYTES_BE(&msg, 3, 2) >> 5, 11);
    int gas = to_signed(GET_BYTES_BE(&msg, 0, 2), 16);
    bool aeb = GET_BIT(&msg, 33U) || GET_BIT(&msg, 43U) || GET_BIT(&msg, 47U);
    bool has_1df = (mode == SAFETY_HONDA_BOSCH) && !radarless && !canfd && bosch_long;
    bool accel_ok = (accel == 0) || (long_allowed && (accel >= -350) && (accel <= 200));
    bool gas_ok = (gas == -30000) || (long_allowed && (gas >= 0) && (gas <= 2000));
    expected = has_1df && !relay_before && !aeb && accel_ok && gas_ok;
  } else {
    msg = nondet_can_packet_for(0x1C8U, 0U, 8U);
    int accel = to_signed(GET_BYTES_BE(&msg, 0, 2) >> 4, 12);
    bool aeb = GET_BIT(&msg, 33U) || GET_BIT(&msg, 43U) || GET_BIT(&msg, 47U);
    bool has_1c8 = (mode == SAFETY_HONDA_BOSCH) && radarless && bosch_long;
    bool accel_ok = (accel == 0) || (long_allowed && (accel >= -350) && (accel <= 200));
    expected = has_1c8 && !relay_before && !aeb && accel_ok;
  }

  cbmc_timer_val = nondet_uint32_t();
  bool allowed = safety_tx_hook(&msg);
  __CPROVER_assert(allowed == expected, "0x30C / 0x1FA / 0x1DF / 0x1C8 longitudinal and AEB exact");
}

void proof_honda_tx_longitudinal_and_aeb(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 5U);
  if (cfg == 0U) {
    honda_check_long_cfg(SAFETY_HONDA_NIDEC, 0U);
  } else if (cfg == 1U) {
    honda_check_long_cfg(SAFETY_HONDA_BOSCH, 0U);
  } else if (cfg == 2U) {
    honda_check_long_cfg(SAFETY_HONDA_BOSCH, 2U);      // Bosch long
  } else if (cfg == 3U) {
    honda_check_long_cfg(SAFETY_HONDA_BOSCH, 8U | 2U); // Radarless long
  } else {
    honda_check_long_cfg(SAFETY_HONDA_BOSCH, 16U);     // CANFD
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "longitudinal TX preserves dual-copy");
}

static void honda_check_rx_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  cbmc_timer_val = nondet_uint32_t();
  honda_set_all_rx_valid(nondet_bool() ? 1U : 0U);
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.honda_brake = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.honda_brake <= 1023U);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Honda RX always exits controls");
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

void proof_honda_rx_no_ub_and_validation(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    honda_check_rx_cfg(SAFETY_HONDA_NIDEC, 0U);
  } else if (cfg == 1U) {
    honda_check_rx_cfg(SAFETY_HONDA_NIDEC, 4U);       // Nidec alt
  } else if (cfg == 2U) {
    honda_check_rx_cfg(SAFETY_HONDA_BOSCH, 0U);
  } else if (cfg == 3U) {
    honda_check_rx_cfg(SAFETY_HONDA_BOSCH, 1U | 2U);  // Bosch alt brake + long
  } else if (cfg == 4U) {
    honda_check_rx_cfg(SAFETY_HONDA_BOSCH, 8U | 1U);  // Radarless + alt brake
  } else {
    honda_check_rx_cfg(SAFETY_HONDA_BOSCH, 16U);      // CANFD
  }
}

static void honda_check_bad_cs_cnt_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  uint8_t slot0_idx = nondet_bool() ? 1U : 0U;
  honda_set_all_rx_valid(slot0_idx);
  safety_a.state.controls_allowed = true;

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume((int)idx < safety_a.setup.current_safety_config.rx_checks_len);
  uint8_t sub = (idx == 0U) ? slot0_idx : 0U;
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[sub];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  bool bad_counter = nondet_bool();
  if (!bad_counter) {
    uint32_t last = GET_LEN(&msg) - 1U;
    uint32_t comp = honda_compute_checksum(&msg);
    __CPROVER_assume((msg.data[last] & 0xFU) != comp);
  } else {
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    uint8_t bad_cnt = nondet_uint8_t();
    __CPROVER_assume(bad_cnt < 4U && bad_cnt != 1U);
    honda_set_counter_and_checksum(&msg, bad_cnt);
  }

  current_copy = &safety_a;
  safety_ts = cbmc_timer_val;
  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(!valid && !safety_a.state.controls_allowed,
                   "bad Honda checksum or wrong counter rejects RX and exits controls");
}

void proof_honda_rx_bad_checksum_and_counter(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 3U);
  if (cfg == 0U) {
    honda_check_bad_cs_cnt_cfg(SAFETY_HONDA_NIDEC, 0U);
  } else if (cfg == 1U) {
    honda_check_bad_cs_cnt_cfg(SAFETY_HONDA_BOSCH, 1U);       // Bosch + alt brake (0x1BE)
  } else {
    honda_check_bad_cs_cnt_cfg(SAFETY_HONDA_BOSCH, 8U);       // Radarless (PT bus 0)
  }
}

void proof_honda_rx_disengage_and_latches(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 8U);
  cbmc_timer_val = 200000U;

  if (scenario == 0U) {
    // ACC main off on 0x1A6 (Nidec alt) immediately exits controls
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 4U) == 0, "nidec alt init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.acc_main_on = true;
    sync_safety_copies();
    CANPacket_t msg = nondet_can_packet_for(0x1A6U, 0U, 8U);
    msg.data[5] &= (uint8_t)~0x80U;
    honda_set_counter_and_checksum(&msg, 1U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x1A6 main-off accepted");
    __CPROVER_assert(!safety_a.state.acc_main_on && !safety_a.state.controls_allowed,
                     "0x1A6 main off exits controls");
  } else if (scenario == 1U) {
    // ACC main off on 0x326 (Bosch) immediately exits controls
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_BOSCH, 0U) == 0, "bosch init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.acc_main_on = true;
    sync_safety_copies();
    CANPacket_t msg = nondet_can_packet_for(0x326U, 1U, 8U);
    msg.data[3] &= (uint8_t)~0x10U;
    honda_set_counter_and_checksum(&msg, 1U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x326 main-off accepted");
    __CPROVER_assert(!safety_a.state.acc_main_on && !safety_a.state.controls_allowed,
                     "0x326 main off exits controls");
  } else if (scenario == 2U) {
    // PCM cruise on 0x17C (Bosch stock-long): rising edge engages, falling edge exits
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_BOSCH, 0U) == 0, "bosch init");
    honda_set_all_rx_valid(0U);
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    safety_a.state.brake_pressed_prev = false;
    safety_a.state.honda_brake_switch_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x17CU, 1U, 8U);
    msg.data[6] &= (uint8_t)~(1U << 5);
    msg.data[4] &= (uint8_t)~1U;
    honda_set_counter_and_checksum(&msg, 1U);
    bool cruise = GET_BIT(&msg, 38U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x17C accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == (msg.data[0] != 0U), "0x17C gas exact");
    if (cruise && !prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "Bosch PCM cruise rising edge enters controls");
    } else if (!cruise) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "Bosch PCM cruise off exits controls");
    }
  } else if (scenario == 3U) {
    // PCM cruise on 0x17C (Nidec): rising edge engages, falling edge preserves controls
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "nidec init");
    honda_set_all_rx_valid(0U);
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    safety_a.state.brake_pressed_prev = false;
    safety_a.state.honda_brake_switch_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x17CU, 0U, 8U);
    msg.data[6] &= (uint8_t)~(1U << 5);
    msg.data[4] &= (uint8_t)~1U;
    honda_set_counter_and_checksum(&msg, 1U);
    bool cruise = GET_BIT(&msg, 38U);
    __CPROVER_assert(safety_rx_hook(&msg), "Nidec 0x17C accepted");
    if (cruise && !prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "Nidec PCM cruise rising edge enters controls");
    } else if (!cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "Nidec PCM cruise off does not exit controls");
    }
  } else if (scenario == 4U) {
    // Button enable (Bosch long under ALLOW_DEBUG) & MAIN/CANCEL disengage
#ifdef ALLOW_DEBUG
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_BOSCH, 2U) == 0, "bosch long init");
    honda_set_all_rx_valid(1U);
    bool main_on = nondet_bool();
    uint8_t prev_btn = nondet_uint8_t();
    __CPROVER_assume(prev_btn < 8U);
    safety_a.state.acc_main_on = main_on;
    safety_a.state.controls_allowed = false;
    safety_a.state.cruise_button_prev = prev_btn;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x296U, 1U, 4U);
    honda_set_counter_and_checksum(&msg, 1U);
    uint8_t btn = (msg.data[0] >> 5) & 0x7U;
    bool set_fall = (btn != HONDA_BTN_SET) && (prev_btn == HONDA_BTN_SET);
    bool res_fall = (btn != HONDA_BTN_RESUME) && (prev_btn == HONDA_BTN_RESUME);
    bool cancel_or_main = (btn == HONDA_BTN_MAIN) || (btn == HONDA_BTN_CANCEL);
    bool expected = main_on && (set_fall || res_fall) && !cancel_or_main;
    __CPROVER_assert(safety_rx_hook(&msg), "0x296 accepted");
    __CPROVER_assert(safety_a.state.controls_allowed == expected, "Bosch long button enable exact");
#endif
  } else if (scenario == 5U) {
    // Standard 0x17C brake: BRAKE_SWITCH (bit 32) 2-frame debounce
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "nidec init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    safety_a.state.honda_brake_switch_prev = false;
    sync_safety_copies();

    CANPacket_t f1 = nondet_can_packet_for(0x17CU, 0U, 8U);
    f1.data[6] &= (uint8_t)~(1U << 5);
    f1.data[4] |= 1U;
    honda_set_counter_and_checksum(&f1, 1U);
    __CPROVER_assert(safety_rx_hook(&f1), "f1 valid");
    __CPROVER_assert(!safety_a.state.brake_pressed && safety_a.state.controls_allowed,
                     "single brake_switch frame does not disengage");

    CANPacket_t f2 = nondet_can_packet_for(0x17CU, 0U, 8U);
    f2.data[6] &= (uint8_t)~(1U << 5);
    f2.data[4] |= 1U;
    honda_set_counter_and_checksum(&f2, 2U);
    __CPROVER_assert(safety_rx_hook(&f2), "f2 valid");
    __CPROVER_assert(safety_a.state.brake_pressed && !safety_a.state.controls_allowed,
                     "two consecutive brake_switch frames disengage controls");
  } else if (scenario == 6U) {
    // Bosch ALT_BRAKE (0x1BE bit 4) disengages on rising edge or while moving
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_BOSCH, 1U) == 0, "bosch alt brake init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brk = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x1BEU, 1U, 3U);
    msg.data[0] |= (1U << 4);
    honda_set_counter_and_checksum(&msg, 1U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x1BE accepted");
    if (!prev_brk || moving) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "0x1BE alt brake disengages controls");
    }
  } else {
    // Stock AEB forwarding latch on Nidec bus-2 0x1FA
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "nidec init");
    honda_set_all_rx_valid(0U);
    bool prev_fwd = nondet_bool();
    uint32_t op_brake = nondet_uint32_t();
    __CPROVER_assume(op_brake <= 255U);
    safety_a.state.honda_fwd_brake = prev_fwd;
    safety_a.state.honda_brake = op_brake;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x1FAU, 2U, 8U);
    honda_set_counter_and_checksum(&msg, 1U);
    bool stock_aeb = GET_BIT(&msg, 29U);
    uint32_t stock_brk = GET_BYTES_BE(&msg, 0, 2) >> 6;
    bool expected_fwd = stock_aeb && (prev_fwd || (stock_brk >= op_brake));
    __CPROVER_assert(safety_rx_hook(&msg), "bus-2 0x1FA accepted");
    __CPROVER_assert(safety_a.state.honda_fwd_brake == expected_fwd, "honda_fwd_brake latch exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy");
}

static void honda_check_fwd_and_tick_cfg(uint16_t mode, uint16_t param) {
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "init succeeds");
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.honda_fwd_brake = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool fwd_brk = safety_a.state.honda_fwd_brake;
  bool radarless = safety_a.setup.honda_bosch_radarless;
  bool canfd = safety_a.setup.honda_bosch_canfd;
  bool bosch_long = safety_a.setup.honda_bosch_long;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool blocked = false;
    if (mode == SAFETY_HONDA_NIDEC) {
      blocked = (addr == 0xE4) || (addr == 0x194) || (addr == 0x30C) || (addr == 0x33D) ||
                ((addr == 0x1FA) && !fwd_brk);
    } else if (radarless) {
      blocked = (addr == 0xE4) || (addr == 0x33D) || (bosch_long && ((addr == 0x1C8) || (addr == 0x30C)));
    } else if (canfd) {
      blocked = (addr == 0xE4) || (addr == 0x33D);
    } else if (bosch_long) {
      blocked = false;
    } else {
      blocked = (addr == 0xE4) || (addr == 0xE5) || (addr == 0x33D) || (addr == 0x33DA) || (addr == 0x33DB);
    }
    __CPROVER_assert(dst == (blocked ? -1 : 0), "Honda bus 2 forwarding exact");
  }

  cbmc_timer_val = 2000000U;
  honda_set_all_rx_valid(0U);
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

void proof_honda_fwd_and_tick(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    honda_check_fwd_and_tick_cfg(SAFETY_HONDA_NIDEC, 0U);
  } else if (cfg == 1U) {
    honda_check_fwd_and_tick_cfg(SAFETY_HONDA_BOSCH, 0U);
  } else if (cfg == 2U) {
    honda_check_fwd_and_tick_cfg(SAFETY_HONDA_BOSCH, 2U);
  } else if (cfg == 3U) {
    honda_check_fwd_and_tick_cfg(SAFETY_HONDA_BOSCH, 8U);
  } else if (cfg == 4U) {
    honda_check_fwd_and_tick_cfg(SAFETY_HONDA_BOSCH, 8U | 2U);
  } else {
    honda_check_fwd_and_tick_cfg(SAFETY_HONDA_BOSCH, 16U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd and tick preserve dual-copy");
}

void proof_honda_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);
  cbmc_timer_val = 500000U;

  if (event == 0U) {
    // Nidec brake press on 0x17C -> active 0xE4 steering and 0x1FA braking blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x17CU, 0U, 8U);
    rx.data[6] |= (1U << 5);
    honda_set_counter_and_checksum(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");

    CANPacket_t tx_str = nondet_can_packet_for(0xE4U, 0U, 5U);
    __CPROVER_assume((tx_str.data[0] | tx_str.data[1]) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx_str), "brake disengage blocks 0xE4 steering");

    CANPacket_t tx_brk = nondet_can_packet_for(0x1FAU, 0U, 8U);
    __CPROVER_assume((GET_BYTES_BE(&tx_brk, 0, 2) >> 6) > 0U);
    __CPROVER_assert(!safety_tx_hook(&tx_brk), "brake disengage blocks 0x1FA braking");
  } else if (event == 1U) {
    // Nidec stock AEB on bus-2 0x1FA -> openpilot 0x1FA blocked & bus-2 0x1FA forwarded
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.honda_brake = 50U;
    safety_a.state.honda_fwd_brake = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x1FAU, 2U, 8U);
    rx.data[3] |= (1U << 5);
    uint32_t stock_brk = GET_BYTES_BE(&rx, 0, 2) >> 6;
    __CPROVER_assume(stock_brk >= 50U);
    honda_set_counter_and_checksum(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "stock AEB rx valid");

    CANPacket_t tx_brk = nondet_can_packet_for(0x1FAU, 0U, 8U);
    __CPROVER_assert(!safety_tx_hook(&tx_brk), "stock AEB blocks all openpilot 0x1FA TX");
    __CPROVER_assert(safety_fwd_hook(2, 0x1FA) == 0, "stock AEB forwards camera 0x1FA to bus 0");
  } else if (event == 2U) {
    // Bosch MAIN off on 0x326 -> resume spam on 0x296 blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_BOSCH, 0U) == 0, "init");
    honda_set_all_rx_valid(1U);
    safety_a.state.controls_allowed = true;
    safety_a.state.acc_main_on = true;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x326U, 1U, 8U);
    rx.data[3] &= (uint8_t)~0x10U;
    honda_set_counter_and_checksum(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "main off rx valid");

    CANPacket_t tx_btn = nondet_can_packet_for(0x296U, 1U, 4U);
    tx_btn.data[0] = (uint8_t)((tx_btn.data[0] & 0x1FU) | (HONDA_BTN_RESUME << 5));
    __CPROVER_assert(!safety_tx_hook(&tx_btn), "MAIN off blocks resume spam on 0x296");
  } else if (event == 3U) {
    // Bosch long gas press on 0x17C -> non-zero 0x1DF accel blocked
#ifdef ALLOW_DEBUG
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_BOSCH, 2U) == 0, "bosch long init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x17CU, 1U, 8U);
    rx.data[0] = 50U;
    rx.data[6] &= (uint8_t)~(1U << 5);
    rx.data[4] &= (uint8_t)~1U;
    honda_set_counter_and_checksum(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");

    CANPacket_t tx_acc = nondet_can_packet_for(0x1DFU, 1U, 8U);
    int accel = to_signed(GET_BYTES_BE(&tx_acc, 3, 2) >> 5, 11);
    __CPROVER_assume(accel != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "gas press blocks 0x1DF accel TX");
#endif
  } else {
    // Stale RX (>1s) caught by safety_tick -> active 0xE4 steering blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "init");
    honda_set_all_rx_valid(0U);
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx_str = nondet_can_packet_for(0xE4U, 0U, 5U);
    __CPROVER_assume((tx_str.data[0] | tx_str.data[1]) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx_str), "stale RX tick blocks 0xE4 steering");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy equality");
}

// Multi-step safety check: a rejected openpilot 0x1FA brake frame while disengaged must NOT
// poison safety.honda_brake and suppress stock camera AEB forwarding on bus 2.
void proof_honda_nidec_rejected_brake_preserves_aeb_fwd(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HONDA_NIDEC, 0U) == 0, "nidec init");
  cbmc_timer_val = 500000U;
  honda_set_all_rx_valid(0U);
  safety_a.state.controls_allowed = false;
  safety_a.state.honda_brake = 0U;
  safety_a.state.honda_fwd_brake = false;
  sync_safety_copies();

  CANPacket_t bad_tx = nondet_can_packet_for(0x1FAU, 0U, 8U);
  bool tx_allowed = safety_tx_hook(&bad_tx);
  __CPROVER_assume(!tx_allowed);

  CANPacket_t aeb_rx = nondet_can_packet_for(0x1FAU, 2U, 8U);
  aeb_rx.data[3] |= (1U << 5);  // AEB_REQ_1 (bit 29) = 1
  uint32_t stock_brk = GET_BYTES_BE(&aeb_rx, 0, 2) >> 6;
  __CPROVER_assume(stock_brk >= 1U && stock_brk <= 255U);
  honda_set_counter_and_checksum(&aeb_rx, 1U);

  __CPROVER_assert(safety_rx_hook(&aeb_rx), "stock AEB rx valid");
  __CPROVER_assert(safety_a.state.honda_fwd_brake,
                   "rejected openpilot brake TX must not suppress stock AEB forwarding");
  __CPROVER_assert(safety_fwd_hook(2, 0x1FA) == 0,
                   "stock AEB 0x1FA must be forwarded to bus 0");
}

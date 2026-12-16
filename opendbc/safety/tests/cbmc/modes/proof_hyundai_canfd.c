#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: zero-initialized CAN-FD packet (allows keeping signal bytes fully symbolic
// while letting CBMC constant-fold unused padding bytes in the 32-byte CRC-16 LUT).
static CANPacket_t canfd_zero_packet_for(uint32_t addr, uint8_t bus, uint8_t dlc) {
  CANPacket_t msg = {0};
  msg.fd = 1U;
  msg.addr = addr & 0x1FFFFFFFU;
  msg.bus = bus & 7U;
  msg.data_len_code = dlc & 0xFU;
  return msg;
}

// Helper: populate valid counter and CRC-16 checksum on any monitored Hyundai CAN-FD RX message.
static void canfd_set_counter_and_crc(CANPacket_t *msg, uint8_t cnt) {
  if (GET_LEN(msg) == 8U) {
    msg->data[1] = (uint8_t)((msg->data[1] & 0x0FU) | ((cnt & 0xFU) << 4));
  } else {
    msg->data[2] = cnt;
    uint32_t crc = hyundai_common_canfd_compute_checksum(msg);
    msg->data[0] = (uint8_t)(crc & 0xFFU);
    msg->data[1] = (uint8_t)((crc >> 8U) & 0xFFU);
  }
}

// Helper: set all RX slots to valid and fresh at cbmc_timer_val (constant bound for fast symex).
// slot0_idx selects 0x35 (0), 0x100 (1), or 0x105 (2) for the accelerator slot.
static void canfd_set_all_rx_valid(uint8_t slot0_idx) {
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

// Exact TX whitelist predicate matching hyundai_canfd_init().
static bool canfd_is_whitelisted(const CANPacket_t *msg) {
  bool hlong = safety_a.setup.hyundai_longitudinal;
  bool lka = safety_a.setup.hyundai_canfd_lka_steer_msg;
  bool lka_alt = safety_a.setup.hyundai_canfd_lka_steer_msg_alt;
  bool camscc = safety_a.setup.hyundai_camera_scc;

  if (hlong) {
    if (lka) {
      return msg_matches(msg, 0x1CFU, 1U, 8U) ||
             msg_matches(msg, 0x50U, 0U, 16U) ||
             msg_matches(msg, 0x2A4U, 0U, 24U) ||
             msg_matches(msg, 0x12AU, 1U, 16U) ||
             msg_matches(msg, 0x1E0U, 1U, 16U) ||
             msg_matches(msg, 0x1A0U, 1U, 32U) ||
             msg_matches(msg, 0x51U, 0U, 32U) ||
             msg_matches(msg, 0x730U, 1U, 8U) ||
             msg_matches(msg, 0x160U, 1U, 16U) ||
             msg_matches(msg, 0x1EAU, 1U, 32U) ||
             msg_matches(msg, 0x200U, 1U, 8U) ||
             msg_matches(msg, 0x345U, 1U, 8U) ||
             msg_matches(msg, 0x1DAU, 1U, 32U);
    }
    bool lfa_long = msg_matches(msg, 0x1CFU, 2U, 8U) ||
                    msg_matches(msg, 0x12AU, 0U, 16U) ||
                    msg_matches(msg, 0x1E0U, 0U, 16U) ||
                    msg_matches(msg, 0x1A0U, 0U, 32U) ||
                    msg_matches(msg, 0x160U, 0U, 16U);
    return camscc ? lfa_long : (lfa_long || msg_matches(msg, 0x7D0U, 0U, 8U));
  }
  if (lka) {
    if (lka_alt) {
      return msg_matches(msg, 0x1CFU, 1U, 8U) ||
             msg_matches(msg, 0x110U, 0U, 32U) ||
             msg_matches(msg, 0x362U, 0U, 32U);
    }
    return msg_matches(msg, 0x1CFU, 1U, 8U) ||
           msg_matches(msg, 0x50U, 0U, 16U) ||
           msg_matches(msg, 0x2A4U, 0U, 24U);
  }
  bool lfa_stock = msg_matches(msg, 0x1CFU, 2U, 8U) ||
                   msg_matches(msg, 0x12AU, 0U, 16U) ||
                   msg_matches(msg, 0x1E0U, 0U, 16U) ||
                   msg_matches(msg, 0x1A0U, 0U, 32U);
  return camscc ? (lfa_stock || msg_matches(msg, 0x160U, 0U, 16U)) : lfa_stock;
}

void proof_hyundai_canfd_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_HYUNDAI_CANFD, param);

  __CPROVER_assert(status == 0, "SAFETY_HYUNDAI_CANFD init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.state.hyundai_last_button_interaction == HYUNDAI_PREV_BUTTON_SAMPLES,
                   "button interaction starts expired (8)");
  __CPROVER_assert(safety_a.setup.hyundai_ev_gas_signal == ((param & 1U) == 1U), "ev_gas flag exact");
  __CPROVER_assert(safety_a.setup.hyundai_hybrid_gas_signal == (((param & 1U) == 0U) && ((param & 2U) == 2U)),
                   "hybrid_gas mutually exclusive with ev_gas");
  __CPROVER_assert(safety_a.setup.hyundai_camera_scc == ((param & 8U) == 8U), "camera_scc flag exact");
  __CPROVER_assert(safety_a.setup.hyundai_canfd_lka_steer_msg == ((param & 16U) == 16U), "lka_steer_msg exact");
  __CPROVER_assert(safety_a.setup.hyundai_canfd_alt_buttons == ((param & 32U) == 32U), "alt_buttons exact");
  __CPROVER_assert(safety_a.setup.hyundai_canfd_lka_steer_msg_alt == ((param & 128U) == 128U), "lka_alt exact");
#ifdef ALLOW_DEBUG
  __CPROVER_assert(safety_a.setup.hyundai_longitudinal == ((param & 4U) == 4U),
                   "ALLOW_DEBUG hyundai_longitudinal exact");
#else
  __CPROVER_assert(!safety_a.setup.hyundai_longitudinal,
                   "release build never enables hyundai_longitudinal");
#endif

  bool hlong = safety_a.setup.hyundai_longitudinal;
  bool lka = safety_a.setup.hyundai_canfd_lka_steer_msg;
  bool camscc = safety_a.setup.hyundai_camera_scc;

  int expected_tx = hlong ? (lka ? 13 : (camscc ? 5 : 6)) : (lka ? 3 : (camscc ? 5 : 4));
  int expected_rx = hlong ? 5 : 6;
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == expected_tx, "TX count exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == expected_rx, "RX count exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

static void canfd_check_tx_whitelist_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-4095, 4096);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -270 && safety_a.state.desired_torque_last <= 270);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -270 && safety_a.state.rt_torque_last <= 270);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 95);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 3);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = canfd_is_whitelisted(&msg);

  bool allowed = safety_tx_hook(&msg);
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Hyundai CAN-FD TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted packet blocked in Hyundai CAN-FD TX");
  }
}

void proof_hyundai_canfd_tx_whitelist_and_relay(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 7U);
  if (cfg == 0U) {
    canfd_check_tx_whitelist_cfg(0U);           // LFA + radar SCC
  } else if (cfg == 1U) {
    canfd_check_tx_whitelist_cfg(8U);           // LFA + camera SCC
  } else if (cfg == 2U) {
    canfd_check_tx_whitelist_cfg(16U);          // LKA
  } else if (cfg == 3U) {
    canfd_check_tx_whitelist_cfg(16U | 128U);   // LKA alt
  } else if (cfg == 4U) {
    canfd_check_tx_whitelist_cfg(4U);           // LFA + radar SCC + long
  } else if (cfg == 5U) {
    canfd_check_tx_whitelist_cfg(4U | 8U);      // LFA + camera SCC + long
  } else {
    canfd_check_tx_whitelist_cfg(4U | 16U);     // LKA + long
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy");
}

static void canfd_check_steering_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-4095, 4096);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -270 && safety_a.state.desired_torque_last <= 270);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -270 && safety_a.state.rt_torque_last <= 270);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 95);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 3);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();
  sync_safety_copies();

  uint8_t sel = nondet_uint8_t();
  __CPROVER_assume(sel < 3U);
  CANPacket_t msg;
  if (sel == 0U) {
    msg = nondet_can_packet_for(0x50U, 0U, 10U);
  } else if (sel == 1U) {
    msg = nondet_can_packet_for(0x110U, 0U, 13U);
  } else {
    uint8_t bus = (safety_a.setup.hyundai_canfd_lka_steer_msg && safety_a.setup.hyundai_longitudinal) ? 1U : 0U;
    msg = nondet_can_packet_for(0x12AU, bus, 10U);
  }

  cbmc_timer_val = nondet_uint32_t();
  int torque = from_offset((GET_BYTES_LE(&msg, 5, 2) >> 1U) & 0x7FFU, 1024);
  bool steer_req = GET_BIT(&msg, 52U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_max = safety_a.state.torque_driver.max;
  int drv_min = safety_a.state.torque_driver.min;
  int valid_cnt_before = safety_a.state.valid_steer_req_count;
  int invalid_cnt_before = safety_a.state.invalid_steer_req_count;
  uint32_t mismatch_elapsed = cbmc_timer_val - safety_a.state.ts_steer_req_mismatch_last;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay malfunction blocks all CAN-FD steering");
  }
  if (allowed) {
    __CPROVER_assert(torque >= -270 && torque <= 270, "every allowed CAN-FD steering torque within +/-270");
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no non-zero CAN-FD steering torque when disengaged");
    }
    const unsigned int lka_addr = hyundai_canfd_get_lka_addr();
    const unsigned int steer_addr = (safety_a.setup.hyundai_canfd_lka_steer_msg && !safety_a.setup.hyundai_longitudinal)
                                    ? lka_addr : 0x12AU;
    if (msg.addr == steer_addr && controls_before) {
      int hi_rl = safety_max_int(last_before, 0) + 2;
      int lo_rl = safety_min_int(last_before, 0) - 2;
      __CPROVER_assert(torque <= hi_rl && torque >= lo_rl, "active steer_addr obeys max_rate_up = 2");
      int hi_rt = safety_max_int(rt_before, 0) + 112;
      int lo_rt = safety_min_int(rt_before, 0) - 112;
      __CPROVER_assert(torque <= hi_rt && torque >= lo_rt, "active steer_addr obeys max_rt_delta = 112");
      int drv_hi = safety_max_int(270 + ((250 + drv_max) * 2), 0);
      int drv_lo = safety_min_int(-270 + ((-250 + drv_min) * 2), 0);
      int hi_all = safety_max_int(last_before - 3, drv_hi);
      int lo_all = safety_min_int(last_before + 3, drv_lo);
      __CPROVER_assert(torque <= hi_all && torque >= lo_all, "active steer_addr obeys driver limit and rate_down = 3");
      if (!steer_req && torque != 0) {
        if (invalid_cnt_before == 0) {
          __CPROVER_assert(valid_cnt_before >= 89 && mismatch_elapsed >= 810000U,
                           "steer_req cut requires 89 valid frames and 810ms interval");
        } else {
          __CPROVER_assert(invalid_cnt_before < 2, "at most 2 consecutive cut frames");
        }
      }
    }
  }
}

// Universal steering TX safety across ALL steering flag combinations (0x50, 0x110, 0x12A).
void proof_hyundai_canfd_tx_steering_all_params(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    canfd_check_steering_cfg(0U);                // LFA stock
  } else if (cfg == 1U) {
    canfd_check_steering_cfg(16U);               // LKA stock
  } else if (cfg == 2U) {
    canfd_check_steering_cfg(16U | 128U);        // LKA alt stock
  } else if (cfg == 3U) {
    canfd_check_steering_cfg(4U);                // LFA long
  } else if (cfg == 4U) {
    canfd_check_steering_cfg(4U | 16U);          // LKA long
  } else {
    canfd_check_steering_cfg(4U | 16U | 128U);   // LKA + alt + long
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "steering TX preserves dual-copy");
}

// Regression folded from proof_fixed_bugs.c: LKA_STEER_MSG | LONG (16 | 4)
// gates LKAS (0x50) on controls_allowed and +/-270 torque cap.
void proof_hyundai_canfd_tx_lka_long_0x50_regression(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 16U | 4U) == 0, "canfd lka+long init");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = false;
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  CANPacket_t msg = nondet_can_packet_for(0x50U, 0U, 10U);
  int torque = from_offset((GET_BYTES_LE(&msg, 5, 2) >> 1U) & 0x7FFU, 1024);
  bool steer_req = GET_BIT(&msg, 52U);

  bool allowed = safety_tx_hook(&msg);
  if (allowed) {
    if (!controls_before) {
      __CPROVER_assert(torque == 0 && !steer_req, "0x50 blocks torque and steer_req when disengaged");
    }
    __CPROVER_assert(torque >= -270 && torque <= 270, "0x50 torque bounded by +/-270");
  }
  if (!controls_before && torque == 0 && !steer_req) {
    __CPROVER_assert(allowed, "disengaged 0x50 idle frame allowed");
  }
  if (controls_before && torque == 270 && steer_req) {
    __CPROVER_assert(allowed, "engaged 0x50 max torque frame allowed");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "0x50 preserves dual-copy");
}

static void canfd_check_long_btn_uds_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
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
  bool lka = safety_a.setup.hyundai_canfd_lka_steer_msg;
  bool camscc = safety_a.setup.hyundai_camera_scc;

  uint8_t sel = nondet_uint8_t();
  __CPROVER_assume(sel < 4U);
  CANPacket_t msg;
  bool expected = false;

  if (sel == 0U) {
    uint8_t bus = (hlong && lka) ? 1U : 0U;
    msg = nondet_can_packet_for(0x1A0U, bus, 13U);
    int raw = from_offset(GET_BYTES_LE(&msg, 16, 2) & 0x7FFU, 1023);
    int val = from_offset(GET_BYTES_LE(&msg, 17, 2) >> 4, 1023);
    uint8_t acc_mode = (msg.data[8] >> 4) & 0x7U;
    if (hlong) {
      bool raw_ok = (raw == 0) || (long_allowed && (raw >= -350) && (raw <= 200));
      bool val_ok = (val == 0) || (long_allowed && (val >= -350) && (val <= 200));
      expected = !relay_before && raw_ok && val_ok;
    } else {
      expected = !lka && !relay_before && (acc_mode == 4U) && (raw == 0) && (val == 0);
    }
  } else if (sel == 1U) {
    uint8_t bus = lka ? 1U : 2U;
    msg = nondet_can_packet_for(0x1CFU, bus, 8U);
    uint8_t btn = msg.data[2] & 0x7U;
    bool ok_can = (btn == HYUNDAI_BTN_CANCEL) && cruise_prev;
    bool ok_res = (btn == HYUNDAI_BTN_RESUME) && controls_before;
    expected = !relay_before && (ok_can || ok_res);
  } else if (sel == 2U) {
    msg = nondet_can_packet_for(0x730U, 1U, 8U);
    expected = hlong && lka && !relay_before &&
               (GET_BYTES_64_LE(&msg, 0, 8) == 0x0000000000803E02ULL);
  } else {
    msg = nondet_can_packet_for(0x7D0U, 0U, 8U);
    expected = hlong && !lka && !camscc && !relay_before &&
               (GET_BYTES_64_LE(&msg, 0, 8) == 0x0000000000803E02ULL);
  }

  cbmc_timer_val = nondet_uint32_t();
  bool allowed = safety_tx_hook(&msg);
  __CPROVER_assert(allowed == expected, "0x1A0 / 0x1CF / UDS TX matches exact specification");
}

void proof_hyundai_canfd_tx_longitudinal_buttons_uds(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    canfd_check_long_btn_uds_cfg(0U);
  } else if (cfg == 1U) {
    canfd_check_long_btn_uds_cfg(8U);
  } else if (cfg == 2U) {
    canfd_check_long_btn_uds_cfg(16U);
  } else if (cfg == 3U) {
    canfd_check_long_btn_uds_cfg(4U);
  } else if (cfg == 4U) {
    canfd_check_long_btn_uds_cfg(4U | 8U);
  } else {
    canfd_check_long_btn_uds_cfg(4U | 16U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy");
}

static void canfd_check_rx_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
  cbmc_timer_val = nondet_uint32_t();
  uint8_t slot0 = nondet_uint8_t();
  __CPROVER_assume(slot0 < 3U);
  canfd_set_all_rx_valid(slot0);
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.hyundai_last_button_interaction = nondet_uint8_t();
  __CPROVER_assume(safety_a.state.hyundai_last_button_interaction <= HYUNDAI_PREV_BUTTON_SAMPLES);
  safety_ts = cbmc_timer_val;

  CANPacket_t rx = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&rx);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid CAN-FD RX always exits controls");
  }
  if (cnt_before > 1U) {
    for (int i = 0; i < safety_a.setup.current_safety_config.tx_msgs_len; i++) {
      const CanMsg *m = &safety_a.setup.current_safety_config.tx_msgs[i];
      if (m->check_relay && (m->addr == rx.addr) && (m->bus == rx.bus)) {
        __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr seen sets relay_malfunction");
      }
    }
  }
}

// Verify CRC-16, counter extraction, and rx_hook UB safety across CAN-FD lengths 8, 16, 24, 32.
void proof_hyundai_canfd_crc16_counter_and_rx_lengths(void) {
  // Part 1: Direct CRC-16 / counter / checksum UB freedom across lengths 8, 16, 24, 32
  uint8_t dlcs[4] = {8U, 10U, 12U, 13U};  // lengths 8, 16, 24, 32
  uint8_t lidx = nondet_uint8_t();
  __CPROVER_assume(lidx < 4U);
  CANPacket_t pkt = nondet_can_packet();
  pkt.data_len_code = dlcs[lidx];

  uint32_t crc1 = hyundai_common_canfd_compute_checksum(&pkt);
  uint32_t got_cs = hyundai_canfd_get_checksum(&pkt);
  uint8_t got_cnt = hyundai_canfd_get_counter(&pkt);
  __CPROVER_assert(crc1 <= 0xFFFFU, "CRC-16 fits in 16 bits");
  __CPROVER_assert(got_cs == ((uint32_t)pkt.data[0] | ((uint32_t)pkt.data[1] << 8U)),
                   "checksum extracted as 16-bit LE bytes 0..1");
  if (GET_LEN(&pkt) == 8U) {
    __CPROVER_assert(got_cnt == (pkt.data[1] >> 4), "len 8 counter in high nibble of byte 1");
  } else {
    __CPROVER_assert(got_cnt == pkt.data[2], "len 16/24/32 counter in byte 2");
  }

  // Part 2: Arbitrary packet into rx_hook_copy across all RX config variants
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 4U);
  if (cfg == 0U) {
    canfd_check_rx_cfg(0U);             // LFA + std buttons (len 8) + radar SCC (len 32)
  } else if (cfg == 1U) {
    canfd_check_rx_cfg(8U | 32U);       // LFA + alt buttons (len 16) + camera SCC
  } else if (cfg == 2U) {
    canfd_check_rx_cfg(16U);            // LKA (bus 1)
  } else {
    canfd_check_rx_cfg(4U | 16U);       // LKA + long
  }
}

static void canfd_check_bad_crc_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  uint8_t slot0 = nondet_uint8_t();
  __CPROVER_assume(slot0 < 3U);
  canfd_set_all_rx_valid(slot0);
  safety_a.state.controls_allowed = true;

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume((int)idx < safety_a.setup.current_safety_config.rx_checks_len);
  uint8_t sub = (idx == 0U) ? slot0 : 0U;
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[sub];
  __CPROVER_assume(!m->ignore_checksum);

  uint8_t dlc = (m->len == 24U) ? 12U : 13U;
  CANPacket_t msg = canfd_zero_packet_for(m->addr, (uint8_t)m->bus, dlc);
  msg.data[m->len - 1U] = nondet_uint8_t();
  canfd_set_counter_and_crc(&msg, 1U);
  uint16_t diff = nondet_uint16_t();
  __CPROVER_assume(diff != 0U);
  msg.data[0] ^= (uint8_t)(diff & 0xFFU);
  msg.data[1] ^= (uint8_t)(diff >> 8U);

  current_copy = &safety_a;
  safety_ts = cbmc_timer_val;
  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(!valid && !safety_a.state.controls_allowed,
                   "bad CAN-FD CRC-16 rejects RX and exits controls");
}

void proof_hyundai_canfd_rx_bad_crc(void) {
  if (nondet_bool()) {
    canfd_check_bad_crc_cfg(0U);   // PT bus 0 (len 24 and 32 CRC-16 messages)
  } else {
    canfd_check_bad_crc_cfg(16U);  // LKA PT bus 1
  }
}

static void canfd_check_wrong_counter_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  uint8_t slot0 = nondet_uint8_t();
  __CPROVER_assume(slot0 < 3U);
  canfd_set_all_rx_valid(slot0);
  safety_a.state.controls_allowed = true;

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume((int)idx < safety_a.setup.current_safety_config.rx_checks_len);
  uint8_t sub = (idx == 0U) ? slot0 : 0U;
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[sub];

  uint8_t dlc = (m->len == 8U) ? 8U : ((m->len == 16U) ? 10U : ((m->len == 24U) ? 12U : 13U));
  CANPacket_t msg = canfd_zero_packet_for(m->addr, (uint8_t)m->bus, dlc);
  safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
  safety_a.state.rx_status[idx].last_counter = 0U;
  uint8_t bad_cnt = nondet_uint8_t();
  __CPROVER_assume(bad_cnt <= m->max_counter && bad_cnt != 1U);
  if (m->ignore_checksum) {
    if (m->len == 8U) {
      msg.data[1] = (uint8_t)((bad_cnt & 0xFU) << 4);
    } else {
      msg.data[2] = bad_cnt;
    }
  } else {
    canfd_set_counter_and_crc(&msg, bad_cnt);
  }

  current_copy = &safety_a;
  safety_ts = cbmc_timer_val;
  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(!valid && !safety_a.state.controls_allowed,
                   "wrong CAN-FD counter rejects RX and exits controls");
}

void proof_hyundai_canfd_rx_wrong_counter(void) {
  if (nondet_bool()) {
    canfd_check_wrong_counter_cfg(0U);   // std buttons (len 8, 4-bit counter) + len 24/32 (8-bit counter)
  } else {
    canfd_check_wrong_counter_cfg(32U);  // alt buttons (len 16, 8-bit counter) + len 24/32
  }
}

void proof_hyundai_canfd_rx_disengage_and_buttons(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 4U);
  cbmc_timer_val = 200000U;
  safety_ts = cbmc_timer_val;

  if (scenario == 0U) {
    // SCC_CONTROL (0x1a0, len 32): ACCMode 1 or 2 engaged; rising edge gated on button interaction < 8
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 0U) == 0, "init");
    canfd_set_all_rx_valid(1U);
    bool prev_cruise = nondet_bool();
    bool controls_before = nondet_bool();
    uint8_t btn_age = nondet_uint8_t();
    __CPROVER_assume(btn_age <= HYUNDAI_PREV_BUTTON_SAMPLES);
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    safety_a.state.hyundai_last_button_interaction = btn_age;
    CANPacket_t msg = canfd_zero_packet_for(0x1A0U, 0U, 13U);
    uint8_t st = nondet_uint8_t();
    __CPROVER_assume(st < 8U);
    msg.data[8] = (uint8_t)(st << 4);
    canfd_set_counter_and_crc(&msg, 1U);
    bool engaged = (st == 1U) || (st == 2U);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0x1a0 accepted");
    if (!engaged) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "SCC_CONTROL off exits controls");
    } else if (!prev_cruise && (btn_age < HYUNDAI_PREV_BUTTON_SAMPLES)) {
      __CPROVER_assert(safety_a.state.controls_allowed, "SCC_CONTROL rising edge with recent button engages");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "SCC_CONTROL without recent button does not engage");
    }
  } else if (scenario == 1U || scenario == 2U) {
    // Longitudinal button enable on std (0x1cf, len 8) and alt (0x1aa, len 16) buttons
#ifdef ALLOW_DEBUG
    bool alt_btn = (scenario == 2U);
    if (alt_btn) {
      __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 4U | 32U) == 0, "long alt btn init");
    } else {
      __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 4U) == 0, "long std btn init");
    }
    canfd_set_all_rx_valid(1U);
    uint8_t prev_btn = nondet_uint8_t();
    __CPROVER_assume(prev_btn < 8U);
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_button_prev = prev_btn;
    sync_safety_copies();

    CANPacket_t msg = alt_btn ? canfd_zero_packet_for(0x1AAU, 0U, 10U)
                              : canfd_zero_packet_for(0x1CFU, 0U, 8U);
    if (alt_btn) {
      msg.data[4] = nondet_uint8_t();
      msg.data[2] = 1U;
    } else {
      msg.data[2] = nondet_uint8_t();
      msg.data[1] = 1U << 4;
    }
    uint8_t btn = alt_btn ? ((msg.data[4] >> 4) & 0x7U) : (msg.data[2] & 0x7U);
    bool set_fall = (btn != HYUNDAI_BTN_SET) && (prev_btn == HYUNDAI_BTN_SET);
    bool res_fall = (btn != HYUNDAI_BTN_RESUME) && (prev_btn == HYUNDAI_BTN_RESUME);
    bool cancel = (btn == HYUNDAI_BTN_CANCEL);
    __CPROVER_assert(safety_rx_hook(&msg), "button msg accepted");
    if (cancel) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "CANCEL exits controls");
    } else if (set_fall || res_fall) {
      __CPROVER_assert(safety_a.state.controls_allowed, "SET/RESUME falling edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before, "other button preserves controls");
    }
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "button RX preserves dual-copy");
#endif
  } else {
    // Brake press on TCS (0x175, len 24, bit 81)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 0U) == 0, "init");
    canfd_set_all_rx_valid(1U);
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_brk = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;
    CANPacket_t msg = canfd_zero_packet_for(0x175U, 0U, 12U);
    bool brk = nondet_bool();
    if (brk) {
      msg.data[10] = (1U << 1);
    }
    canfd_set_counter_and_crc(&msg, 1U);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0x175 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "0x175 brake_pressed exact");
    if (brk && (!prev_brk || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "0x175 brake exits controls");
    }
  }
}

void proof_hyundai_canfd_rx_gas_speed_torque(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);
  cbmc_timer_val = 200000U;
  safety_ts = cbmc_timer_val;

  if (scenario == 0U) {
    // EV gas (0x35, len 32)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 1U) == 0, "EV init");
    canfd_set_all_rx_valid(0U);
    CANPacket_t msg = canfd_zero_packet_for(0x35U, 0U, 13U);
    msg.data[5] = nondet_uint8_t();
    canfd_set_counter_and_crc(&msg, 1U);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0x35 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == (msg.data[5] != 0U), "EV gas exact");
  } else if (scenario == 1U) {
    // Hybrid gas (0x105, len 32): test each of the 3 bitfields (byte 12 bit 7, byte 13, byte 14 bit 0)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 2U) == 0, "HEV init");
    canfd_set_all_rx_valid(2U);
    CANPacket_t msg = canfd_zero_packet_for(0x105U, 0U, 13U);
    uint8_t bsel = nondet_uint8_t();
    __CPROVER_assume(bsel < 3U);
    msg.data[12U + bsel] = nondet_uint8_t();
    canfd_set_counter_and_crc(&msg, 1U);
    bool expected = ((msg.data[12] >> 7) | msg.data[13] | (msg.data[14] & 1U)) != 0U;
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0x105 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected, "Hybrid gas exact");
  } else if (scenario == 2U) {
    // ICE gas (0x100, len 32) and ignored EV gas (0x35)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 0U) == 0, "ICE init");
    bool use_ev = nondet_bool();
    canfd_set_all_rx_valid(use_ev ? 0U : 1U);
    safety_a.state.gas_pressed = false;
    CANPacket_t msg = canfd_zero_packet_for(use_ev ? 0x35U : 0x100U, 0U, 13U);
    if (use_ev) {
      msg.data[5] = nondet_uint8_t();
    } else {
      msg.data[22] = nondet_uint8_t();
    }
    canfd_set_counter_and_crc(&msg, 1U);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "gas slot msg accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == (use_ev ? false : GET_BIT(&msg, 176U)),
                     "ICE parses 0x100 and ignores 0x35");
  } else if (scenario == 3U) {
    // WHEEL_SPEEDS (0xa0, len 24): standstill threshold > 12 across all 4 wheels
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 0U) == 0, "init");
    canfd_set_all_rx_valid(1U);
    CANPacket_t msg = canfd_zero_packet_for(0xA0U, 0U, 12U);
    uint8_t w = nondet_uint8_t();
    __CPROVER_assume(w < 4U);
    uint8_t spd_lo = nondet_uint8_t();
    msg.data[8U + (w * 2U)] = spd_lo;
    canfd_set_counter_and_crc(&msg, 1U);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0xa0 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == (spd_lo > 12U), "0xa0 standstill threshold exact");
  } else {
    // MDPS driver torque (0xea, len 24)
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 0U) == 0, "init");
    canfd_set_all_rx_valid(1U);
    CANPacket_t msg = canfd_zero_packet_for(0xEAU, 0U, 12U);
    uint8_t hi = nondet_uint8_t() & 0x1FU;
    msg.data[11] = hi;
    canfd_set_counter_and_crc(&msg, 1U);
    int expected_drv = from_offset(((uint32_t)hi << 8U), 4095);
    current_copy = &safety_a;
    __CPROVER_assert(rx_hook_copy(&msg), "0xea accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_drv, "0xea driver torque exact");
  }
}

static void canfd_check_fwd_and_tick_cfg(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "init succeeds");
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool hlong = safety_a.setup.hyundai_longitudinal;
  bool lka = safety_a.setup.hyundai_canfd_lka_steer_msg;
  bool lka_alt = safety_a.setup.hyundai_canfd_lka_steer_msg_alt;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool blocked;
    if (hlong) {
      if (lka) {
        blocked = (addr == 0x50) || (addr == 0x2A4);
      } else {
        blocked = (addr == 0x12A) || (addr == 0x1E0) || (addr == 0x1A0) || (addr == 0x160);
      }
    } else if (lka) {
      blocked = lka_alt ? ((addr == 0x110) || (addr == 0x362)) : ((addr == 0x50) || (addr == 0x2A4));
    } else {
      blocked = (addr == 0x12A) || (addr == 0x1E0);
    }
    __CPROVER_assert(dst == (blocked ? -1 : 0), "CAN-FD bus 2 static blocking exact");
  }

  cbmc_timer_val = 2000000U;
  canfd_set_all_rx_valid(1U);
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

void proof_hyundai_canfd_fwd_and_tick(void) {
  uint8_t cfg = nondet_uint8_t();
  __CPROVER_assume(cfg < 6U);
  if (cfg == 0U) {
    canfd_check_fwd_and_tick_cfg(0U);
  } else if (cfg == 1U) {
    canfd_check_fwd_and_tick_cfg(16U);
  } else if (cfg == 2U) {
    canfd_check_fwd_and_tick_cfg(16U | 128U);
  } else if (cfg == 3U) {
    canfd_check_fwd_and_tick_cfg(4U);
  } else if (cfg == 4U) {
    canfd_check_fwd_and_tick_cfg(4U | 8U);
  } else {
    canfd_check_fwd_and_tick_cfg(4U | 16U);
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd and tick preserve dual-copy");
}

void proof_hyundai_canfd_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);
  cbmc_timer_val = 500000U;

  if (event == 2U) {
    // Gas press on 0x100 (under ALLOW_DEBUG long) -> non-zero 0x1a0 accel blocked
#ifdef ALLOW_DEBUG
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 4U) == 0, "long init");
    canfd_set_all_rx_valid(1U);
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    CANPacket_t rx = canfd_zero_packet_for(0x100U, 0U, 13U);
    rx.data[22] = 1U;
    canfd_set_counter_and_crc(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");

    CANPacket_t tx = nondet_can_packet_for(0x1A0U, 0U, 13U);
    int raw = from_offset(GET_BYTES_LE(&tx, 16, 2) & 0x7FFU, 1023);
    __CPROVER_assume(raw != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "gas press blocks non-zero 0x1a0 accel TX");
#endif
  } else {
    __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 0U) == 0, "init");
    canfd_set_all_rx_valid(1U);
    safety_a.state.controls_allowed = true;
    safety_a.state.cruise_engaged_prev = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    if (event == 0U) {
      CANPacket_t rx = canfd_zero_packet_for(0x175U, 0U, 12U);
      rx.data[10] = (1U << 1);
      canfd_set_counter_and_crc(&rx, 1U);
      __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");
    } else if (event == 1U) {
      CANPacket_t rx = canfd_zero_packet_for(0x1A0U, 0U, 13U);
      canfd_set_counter_and_crc(&rx, 1U);
      __CPROVER_assert(safety_rx_hook(&rx), "cruise off rx valid");
    } else if (event == 3U) {
      CANPacket_t rx = canfd_zero_packet_for(0x175U, 0U, 12U);
      canfd_set_counter_and_crc(&rx, 1U);
      rx.data[0] ^= 0xFFU;
      __CPROVER_assert(!safety_rx_hook(&rx), "bad CRC-16 rejected");
    } else {
      cbmc_timer_val = 2000000U;
      safety_tick();
    }

    CANPacket_t tx = nondet_can_packet_for(0x12AU, 0U, 10U);
    int torque = from_offset((GET_BYTES_LE(&tx, 5, 2) >> 1U) & 0x7FFU, 1024);
    __CPROVER_assume(torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "disengage/fault blocks subsequent 0x12A steering");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy equality");
}

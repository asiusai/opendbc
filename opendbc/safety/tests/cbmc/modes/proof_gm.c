#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set all configured GM RX checks to valid and fresh at cbmc_timer_val.
static void gm_set_all_rx_valid(void) {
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

// Helper: check whether a packet is in GM's active TX whitelist for param.
static bool gm_is_tx_whitelisted(const CANPacket_t *msg, uint16_t param) {
  bool hw_cam = (param & 1U) == 1U;
  if (!hw_cam) {
    return msg_matches(msg, 0x180U, 0U, 4U) ||
           msg_matches(msg, 0x409U, 0U, 7U) ||
           msg_matches(msg, 0x40AU, 0U, 7U) ||
           msg_matches(msg, 0x2CBU, 0U, 8U) ||
           msg_matches(msg, 0x370U, 0U, 6U) ||
           msg_matches(msg, 0xA1U, 1U, 7U) ||
           msg_matches(msg, 0x306U, 1U, 8U) ||
           msg_matches(msg, 0x308U, 1U, 7U) ||
           msg_matches(msg, 0x310U, 1U, 2U) ||
           msg_matches(msg, 0x315U, 2U, 5U);
  }
#ifdef ALLOW_DEBUG
  if ((param & 2U) == 2U) {
    return msg_matches(msg, 0x180U, 0U, 4U) ||
           msg_matches(msg, 0x315U, 0U, 5U) ||
           msg_matches(msg, 0x2CBU, 0U, 8U) ||
           msg_matches(msg, 0x370U, 0U, 6U) ||
           msg_matches(msg, 0x184U, 2U, 8U);
  }
#endif
  return msg_matches(msg, 0x180U, 0U, 4U) ||
         msg_matches(msg, 0x1E1U, 2U, 7U) ||
         msg_matches(msg, 0x184U, 2U, 8U);
}

void proof_gm_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_GM, param);

  bool hw_cam = (param & 1U) == 1U;
  bool ev = (param & 4U) == 4U;

  __CPROVER_assert(status == 0, "SAFETY_GM init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.gm_hw == (hw_cam ? GM_CAM : GM_ASCM), "gm_hw matches param");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == (ev ? 7 : 6),
                   "GM RX checks length 7 for EV, 6 otherwise");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.disable_forwarding == !hw_cam,
                   "ASCM disables forwarding even with EV flag; CAM enables forwarding");

  if (!hw_cam) {
    __CPROVER_assert(!safety_a.setup.gm_pcm_cruise, "ASCM uses button cruise");
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 10, "10 ASCM TX msgs");
    __CPROVER_assert(safety_a.setup.gm_long_limits->max_gas == 8144 &&
                     safety_a.setup.gm_long_limits->min_gas == -5200 &&
                     safety_a.setup.gm_long_limits->inactive_gas == -5200 &&
                     safety_a.setup.gm_long_limits->max_brake == 400,
                     "ASCM longitudinal limits exact");
  } else {
    __CPROVER_assert(safety_a.setup.gm_long_limits->max_gas == 10768 &&
                     safety_a.setup.gm_long_limits->min_gas == -4320 &&
                     safety_a.setup.gm_long_limits->inactive_gas == -4000 &&
                     safety_a.setup.gm_long_limits->max_brake == 400,
                     "CAM longitudinal limits exact");
#ifdef ALLOW_DEBUG
    bool cam_long = (param & 2U) == 2U;
    __CPROVER_assert(safety_a.setup.gm_pcm_cruise == !cam_long, "CAM pcm_cruise exact under ALLOW_DEBUG");
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == (cam_long ? 5 : 3),
                     "CAM TX count exact under ALLOW_DEBUG");
#else
    __CPROVER_assert(safety_a.setup.gm_pcm_cruise, "release build CAM always uses PCM cruise");
    __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3,
                     "release build CAM never enables longitudinal TX msgs");
#endif
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_gm_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -300 && safety_a.state.desired_torque_last <= 300);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -300 && safety_a.state.rt_torque_last <= 300);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = gm_is_tx_whitelisted(&msg, param);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all GM TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in GM TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "GM TX preserves dual-copy equality");
}

void proof_gm_tx_steering_0x180(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -300 && safety_a.state.desired_torque_last <= 300);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -300 && safety_a.state.rt_torque_last <= 300);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x180U, 0U, 4U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = to_signed(GET_BYTES_BE(&msg, 0, 2) & 0x7FFU, 11);
  bool steer_req = GET_BIT(&msg, 3U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x180 TX");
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
    __CPROVER_assert(desired_torque >= -300 && desired_torque <= 300, "GM torque within +/-300");
    if (controls_before) {
      __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + 10 &&
                       desired_torque >= safety_min_int(last_before, 0) - 10,
                       "GM torque rate-up <= 10");
      __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + 128 &&
                       desired_torque >= safety_min_int(rt_before, 0) - 128,
                       "GM RT torque delta <= 128");
    }
  }
  // Non-vacuity: valid small torque while engaged is allowed
  if (controls_before && !relay_before && steer_req && desired_torque == 5 &&
      last_before == 0 && rt_before == 0 &&
      safety_a.state.torque_driver.min == 0 && safety_a.state.torque_driver.max == 0) {
    __CPROVER_assert(allowed, "clean active GM steering command is allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x180 TX");
}

void proof_gm_tx_longitudinal_0x315_0x2cb(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");

  bool hw_cam = (param & 1U) == 1U;
#ifdef ALLOW_DEBUG
  bool has_long = !hw_cam || ((param & 2U) == 2U);
#else
  bool has_long = !hw_cam;
#endif

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool relay_before = safety_a.state.relay_malfunction;

  // Part 1: Brake (0x315) on bus 2 (ASCM) or bus 0 (CAM_LONG)
  uint8_t brk_bus = hw_cam ? 0U : 2U;
  CANPacket_t brk_msg = nondet_can_packet_for(0x315U, brk_bus, 5U);
  uint32_t raw_brk = GET_BYTES_BE(&brk_msg, 0, 2) & 0xFFFU;
  uint32_t brake = (0x1000U - raw_brk) & 0xFFFU;

  bool brk_allowed = safety_tx_hook(&brk_msg);
  bool brk_expected = has_long && !relay_before && (brake <= 400U) && (long_allowed || brake == 0U);
  __CPROVER_assert(brk_allowed == brk_expected, "GM 0x315 brake exact allow/block specification");

  // Part 2: Gas/Regen (0x2CB) on bus 0
  CANPacket_t gas_msg = nondet_can_packet_for(0x2CBU, 0U, 8U);
  bool apply = GET_BIT(&gas_msg, 0U);
  int gas_regen = from_offset(GET_BYTES_BE(&gas_msg, 1, 3) & 0x7FFFFU, 180272);
  int min_gas = hw_cam ? -4320 : -5200;
  int max_gas = hw_cam ? 10768 : 8144;
  int inactive_gas = hw_cam ? -4000 : -5200;

  bool gas_allowed = safety_tx_hook(&gas_msg);
  bool gas_val_ok = (gas_regen == inactive_gas) || (long_allowed && gas_regen >= min_gas && gas_regen <= max_gas);
  bool gas_expected = has_long && !relay_before && (controls_before || !apply) && gas_val_ok;
  __CPROVER_assert(gas_allowed == gas_expected, "GM 0x2CB gas/regen exact allow/block specification");

  // Explicit check: during gas override (controls_allowed && gas_pressed_prev), apply=1 with inactive_gas is allowed,
  // while active gas != inactive_gas is blocked.
  if (has_long && !relay_before && controls_before && safety_a.state.gas_pressed_prev && apply) {
    __CPROVER_assert(gas_allowed == (gas_regen == inactive_gas),
                     "GM override allows apply=1 only with inactive_gas");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after long TX");
}

void proof_gm_tx_buttons_0x1e1(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x1E1U, 2U, 7U);
  uint8_t button = (msg.data[5] >> 4) & 0x7U;
  bool relay_before = safety_a.state.relay_malfunction;
  bool cruise_before = safety_a.state.cruise_engaged_prev;
  bool is_cam_stock = safety_a.setup.gm_pcm_cruise;

  bool allowed = safety_tx_hook(&msg);
  bool expected = is_cam_stock && !relay_before && (button == GM_BTN_CANCEL) && cruise_before;
  __CPROVER_assert(allowed == expected, "GM 0x1E1 TX allows only CANCEL while stock cruise engaged on CAM stock");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x1E1 TX");
}

// Helper: verify GM RX no-UB and relay malfunction for one concrete GM hardware/EV config
// (concrete param ensures gm_init produces constant rx_checks_len 6 or 7 so CBMC does not
// unwind get_addr_check_index to 65).
static void gm_verify_rx_config(uint16_t param, bool check_dual_copy) {
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  gm_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  bool hw_cam = (param & 1U) == 1U;
#ifdef ALLOW_DEBUG
  bool cam_long = hw_cam && ((param & 2U) == 2U);
#else
  bool cam_long = false;
#endif

  bool valid;
  if (check_dual_copy) {
    valid = safety_rx_hook(&msg);
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "GM RX preserves dual-copy equality");
  } else {
    safety_ts = cbmc_timer_val;
    current_copy = &safety_a;
    valid = rx_hook_copy(&msg);
  }
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid GM RX always exits controls");
  }

  bool relay_tx_seen;
  if (!hw_cam) {
    relay_tx_seen = (msg.bus == 0U) && ((msg.addr == 0x180U) || (msg.addr == 0x2CBU));
  } else if (cam_long) {
    relay_tx_seen = ((msg.bus == 0U) && ((msg.addr == 0x180U) || (msg.addr == 0x315U) ||
                                         (msg.addr == 0x2CBU) || (msg.addr == 0x370U))) ||
                    ((msg.bus == 2U) && (msg.addr == 0x184U));
  } else {
    relay_tx_seen = ((msg.bus == 0U) && (msg.addr == 0x180U)) ||
                    ((msg.bus == 2U) && (msg.addr == 0x184U));
  }

  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr triggers relay_malfunction");
  }
  // 0x184 on bus 0 (powertrain) must never trigger relay malfunction even on CAM
  if (msg.bus == 0U && msg.addr == 0x184U) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "0x184 on bus 0 never triggers relay_malfunction");
  }
}

void proof_gm_rx_ascm_and_cam_relay(void) {
  // Covers ASCM (0), CAM stock (1), and CAM long (3 under ALLOW_DEBUG) with dual-copy equality
  uint8_t pick = nondet_uint8_t();
#ifdef ALLOW_DEBUG
  __CPROVER_assume(pick < 3U);
  if (pick == 0U) {
    gm_verify_rx_config(0U, true);
  } else if (pick == 1U) {
    gm_verify_rx_config(1U, true);
  } else {
    gm_verify_rx_config(3U, true);
  }
#else
  __CPROVER_assume(pick < 2U);
  if (pick == 0U) {
    gm_verify_rx_config(0U, true);
  } else {
    gm_verify_rx_config(1U, true);
  }
#endif
}

void proof_gm_rx_ev_relay_and_dual_copy(void) {
  // Covers EV configs (4=ASCM+EV, 5=CAM+EV, 7=CAM_LONG+EV under ALLOW_DEBUG) with dual-copy equality
  uint8_t pick = nondet_uint8_t();
#ifdef ALLOW_DEBUG
  __CPROVER_assume(pick < 3U);
  if (pick == 0U) {
    gm_verify_rx_config(4U, true);
  } else if (pick == 1U) {
    gm_verify_rx_config(5U, true);
  } else {
    gm_verify_rx_config(7U, true);
  }
#else
  __CPROVER_assume(pick < 2U);
  if (pick == 0U) {
    gm_verify_rx_config(4U, true);
  } else {
    gm_verify_rx_config(5U, true);
  }
#endif
}

static void gm_verify_rx_behavior(uint16_t param) {
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");
  bool hw_cam = (param & 1U) == 1U;
  bool ev = (param & 4U) == 4U;
  bool is_pcm = safety_a.setup.gm_pcm_cruise;
  cbmc_timer_val = 200000U;
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 7U);

  if (scenario == 0U) {
    // ASCM brake (0xBE, len 6/7/8) disengages when data[1] >= 8; ignored on CAM
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    uint8_t len_choice = nondet_uint8_t();
    __CPROVER_assume(len_choice >= 6U && len_choice <= 8U);
    CANPacket_t msg = nondet_can_packet_for(0xBEU, 0U, len_choice);
    bool pressed = msg.data[1] >= 8U;

    __CPROVER_assert(rx_hook_copy(&msg), "0xBE len 6/7/8 accepted");
    if (!hw_cam) {
      __CPROVER_assert(safety_a.state.brake_pressed == pressed, "ASCM 0xBE sets brake_pressed");
      if (pressed && (!prev_brake || moving)) {
        __CPROVER_assert(!safety_a.state.controls_allowed, "ASCM brake exits controls");
      }
    } else {
      __CPROVER_assert(!safety_a.state.brake_pressed, "CAM ignores 0xBE brake signal");
    }
  } else if (scenario == 1U) {
    // CAM brake (0xC9, len 8) disengages when bit 40 set; ignored on ASCM
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0xC9U, 0U, 8U);
    bool pressed = GET_BIT(&msg, 40U);

    __CPROVER_assert(rx_hook_copy(&msg), "0xC9 accepted");
    if (hw_cam) {
      __CPROVER_assert(safety_a.state.brake_pressed == pressed, "CAM 0xC9 sets brake_pressed");
      if (pressed && (!prev_brake || moving)) {
        __CPROVER_assert(!safety_a.state.controls_allowed, "CAM brake exits controls");
      }
    } else {
      __CPROVER_assert(!safety_a.state.brake_pressed, "ASCM ignores 0xC9 brake signal");
    }
  } else if (scenario == 2U) {
    // Gas & PCM cruise (0x1C4)
    bool prev_engaged = nondet_bool();
    safety_a.state.controls_allowed = prev_engaged;
    safety_a.state.cruise_engaged_prev = prev_engaged;

    CANPacket_t msg = nondet_can_packet_for(0x1C4U, 0U, 8U);
    bool expected_gas = msg.data[5] != 0U;
    bool cruise_engaged = (msg.data[1] >> 5) != 0U;

    __CPROVER_assert(rx_hook_copy(&msg), "0x1C4 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas &&
                     safety_a.state.gas_pressed_prev == expected_gas,
                     "0x1C4 sets gas_pressed exact");
    if (is_pcm) {
      __CPROVER_assert(safety_a.state.controls_allowed == cruise_engaged, "CAM stock PCM cruise exact");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == prev_engaged, "non-PCM ignores 0x1C4 cruise");
    }
  } else if (scenario == 3U) {
    // Steering buttons (0x1E1): button enable/cancel on ASCM & CAM_LONG; ignored on CAM stock
    uint8_t prev_btn = nondet_uint8_t();
    __CPROVER_assume(prev_btn < 8U);
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_button_prev = prev_btn;

    CANPacket_t msg = nondet_can_packet_for(0x1E1U, 0U, 7U);
    uint8_t btn = (msg.data[5] & 0x70U) >> 4;

    __CPROVER_assert(rx_hook_copy(&msg), "0x1E1 accepted");
    if (is_pcm) {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "CAM stock ignores RX 0x1E1 buttons");
    } else {
      bool set_fall = (btn != GM_BTN_SET) && (prev_btn == GM_BTN_SET);
      bool res_rise = (btn == GM_BTN_RESUME) && (prev_btn != GM_BTN_RESUME);
      bool expected = (controls_before || set_fall || res_rise) && (btn != GM_BTN_CANCEL);
      __CPROVER_assert(safety_a.state.controls_allowed == expected,
                       "ASCM/CAM_LONG button engage/cancel exact (CANCEL beats SET falling edge)");
      __CPROVER_assert(safety_a.state.cruise_button_prev == btn, "cruise_button_prev updated");
    }
  } else if (scenario == 4U) {
    // EV regen paddle (0xBD): disengages with EV flag, ignored without EV flag
    safety_a.state.controls_allowed = true;
    safety_a.state.regen_braking_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_regen = safety_a.state.regen_braking_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0xBDU, 0U, 7U);
    bool regen = (msg.data[0] >> 4) != 0U;

    __CPROVER_assert(rx_hook_copy(&msg), "0xBD rx returns valid");
    if (ev) {
      __CPROVER_assert(safety_a.state.regen_braking == regen, "EV sets regen_braking exact");
      if (regen && (!prev_regen || moving)) {
        __CPROVER_assert(!safety_a.state.controls_allowed, "EV regen paddle exits controls");
      }
    } else {
      __CPROVER_assert(!safety_a.state.regen_braking && safety_a.state.controls_allowed,
                       "non-EV ignores 0xBD regen paddle");
    }
  } else if (scenario == 5U) {
    // Rear wheel speeds (0x34A)
    CANPacket_t msg = nondet_can_packet_for(0x34AU, 0U, 5U);
    bool expected_moving = (GET_BYTES_BE(&msg, 0, 2) > 10U) || (GET_BYTES_BE(&msg, 2, 2) > 10U);
    __CPROVER_assert(rx_hook_copy(&msg), "0x34A accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == expected_moving, "0x34A sets vehicle_moving exact");
  } else {
    // Driver torque (0x184)
    CANPacket_t msg = nondet_can_packet_for(0x184U, 0U, 8U);
    int expected = to_signed(GET_BYTES_BE(&msg, 6, 2) & 0x7FFU, 11);
    __CPROVER_assert(rx_hook_copy(&msg), "0x184 accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected, "0x184 updates torque_driver exact");
  }
}

void proof_gm_rx_disengage_and_engage(void) {
  uint8_t pick = nondet_uint8_t();
#ifdef ALLOW_DEBUG
  __CPROVER_assume(pick < 4U);
  if (pick == 0U) {
    gm_verify_rx_behavior(0U);  // ASCM non-EV
  } else if (pick == 1U) {
    gm_verify_rx_behavior(1U);  // CAM stock non-EV
  } else if (pick == 2U) {
    gm_verify_rx_behavior(3U);  // CAM long non-EV
  } else {
    gm_verify_rx_behavior(4U);  // ASCM EV
  }
#else
  __CPROVER_assume(pick < 3U);
  if (pick == 0U) {
    gm_verify_rx_behavior(0U);
  } else if (pick == 1U) {
    gm_verify_rx_behavior(1U);
  } else {
    gm_verify_rx_behavior(4U);
  }
#endif
}

void proof_gm_fwd(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");

  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool hw_cam = (param & 1U) == 1U;
#ifdef ALLOW_DEBUG
  bool cam_long = hw_cam && ((param & 2U) == 2U);
#else
  bool cam_long = false;
#endif

  if (relay || !hw_cam || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault, ASCM, or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    bool blocked = (addr == 0x184);
    __CPROVER_assert(dst == (blocked ? -1 : 2), "CAM bus 0 blocks only 0x184");
  } else {
    bool blocked = (addr == 0x180) ||
                   (cam_long && ((addr == 0x315) || (addr == 0x2CB) || (addr == 0x370)));
    __CPROVER_assert(dst == (blocked ? -1 : 0), "CAM bus 2 static blocking exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");
}

static void gm_verify_tick_for(uint16_t param, uint8_t expected_len) {
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "init succeeds");
  cbmc_timer_val = 2000000U;
  gm_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < expected_len);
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
  __CPROVER_assert(!safety_redundancy_fault, "tick preserves dual-copy equality");
}

void proof_gm_tick(void) {
  if (nondet_bool()) {
    gm_verify_tick_for(0U, 6U);  // non-EV (6 RX checks)
  } else {
    gm_verify_tick_for(5U, 7U);  // EV (7 RX checks including 0xBD)
  }
}

void proof_gm_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 7U);

  if (event == 0U) {
    // 1. ASCM brake press (0xBE) -> steering (0x180), brake (0x315), gas apply (0x2CB) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 0U) == 0, "init");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0xBEU, 0U, 6U);
    rx.data[1] = 8U;
    __CPROVER_assert(safety_rx_hook(&rx), "ASCM brake rx valid");

    CANPacket_t tx_steer = nondet_can_packet_for(0x180U, 0U, 4U);
    tx_steer.data[0] = 0x08U;  // steer_req = 1
    tx_steer.data[1] = 0x05U;  // torque = 5
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "ASCM brake blocks steering TX");

    CANPacket_t tx_brk = nondet_can_packet_for(0x315U, 2U, 5U);
    tx_brk.data[0] = 0x0FU;
    tx_brk.data[1] = 0xFFU;  // brake = 1
    __CPROVER_assert(!safety_tx_hook(&tx_brk), "ASCM brake blocks brake TX");

    CANPacket_t tx_gas = nondet_can_packet_for(0x2CBU, 0U, 8U);
    tx_gas.data[0] |= 0x01U;  // apply = 1
    __CPROVER_assert(!safety_tx_hook(&tx_gas), "ASCM brake blocks gas apply TX");
  } else if (event == 1U) {
    // 2. CAM brake press (0xC9) -> steering (0x180) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 1U) == 0, "init");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0xC9U, 0U, 8U);
    rx.data[5] |= 0x01U;  // bit 40 = 1
    __CPROVER_assert(safety_rx_hook(&rx), "CAM brake rx valid");

    CANPacket_t tx_steer = nondet_can_packet_for(0x180U, 0U, 4U);
    tx_steer.data[0] = 0x08U;
    tx_steer.data[1] = 0x05U;
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "CAM brake blocks steering TX");
  } else if (event == 2U) {
    // 3. ASCM gas press (0x1C4) -> brake (0x315) and non-inactive gas (0x2CB) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 0U) == 0, "init");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x1C4U, 0U, 8U);
    rx.data[5] = 1U;
    __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");

    CANPacket_t tx_brk = nondet_can_packet_for(0x315U, 2U, 5U);
    tx_brk.data[0] = 0x0FU;
    tx_brk.data[1] = 0xFFU;  // brake = 1
    __CPROVER_assert(!safety_tx_hook(&tx_brk), "gas press blocks brake TX");

    CANPacket_t tx_gas = nondet_can_packet_for(0x2CBU, 0U, 8U);
    // raw = 180272 => gas_regen = 0 (!= inactive_gas -5200)
    tx_gas.data[1] = 0x02U;
    tx_gas.data[2] = 0xC0U;
    tx_gas.data[3] = 0x30U;
    __CPROVER_assert(!safety_tx_hook(&tx_gas), "gas press blocks non-inactive gas TX");
  } else if (event == 3U) {
    // 4. EV regen paddle (0xBD) -> steering (0x180) and brake (0x315) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 4U) == 0, "init EV ASCM");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.regen_braking_prev = false;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0xBDU, 0U, 7U);
    rx.data[0] = 0x20U;
    __CPROVER_assert(safety_rx_hook(&rx), "regen rx valid");

    CANPacket_t tx_steer = nondet_can_packet_for(0x180U, 0U, 4U);
    tx_steer.data[0] = 0x08U;
    tx_steer.data[1] = 0x05U;
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "EV regen blocks steering TX");
  } else if (event == 4U) {
    // 5. ASCM cancel button (0x1E1) -> steering (0x180) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 0U) == 0, "init");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x1E1U, 0U, 7U);
    rx.data[5] = (uint8_t)(GM_BTN_CANCEL << 4);
    __CPROVER_assert(safety_rx_hook(&rx), "cancel rx valid");

    CANPacket_t tx_steer = nondet_can_packet_for(0x180U, 0U, 4U);
    tx_steer.data[0] = 0x08U;
    tx_steer.data[1] = 0x05U;
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "cancel button blocks steering TX");
  } else if (event == 5U) {
    // 6. CAM stock PCM cruise off (0x1C4) -> steering (0x180) and cancel button (0x1E1) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 1U) == 0, "init CAM stock");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    safety_a.state.cruise_engaged_prev = true;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(0x1C4U, 0U, 8U);
    rx.data[1] = 0U;  // CruiseState = 0
    __CPROVER_assert(safety_rx_hook(&rx), "pcm off rx valid");

    CANPacket_t tx_steer = nondet_can_packet_for(0x180U, 0U, 4U);
    tx_steer.data[0] = 0x08U;
    tx_steer.data[1] = 0x05U;
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "PCM off blocks steering TX");

    CANPacket_t tx_btn = nondet_can_packet_for(0x1E1U, 2U, 7U);
    tx_btn.data[5] = (uint8_t)(GM_BTN_CANCEL << 4);
    __CPROVER_assert(!safety_tx_hook(&tx_btn), "PCM off blocks cancel button TX");
  } else {
    // 7. Stale RX (> 1s) caught by safety_tick -> steering (0x180) blocked
    __CPROVER_assert(set_safety_hooks(SAFETY_GM, 0U) == 0, "init");
    cbmc_timer_val = 500000U;
    gm_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx_steer = nondet_can_packet_for(0x180U, 0U, 4U);
    tx_steer.data[0] = 0x08U;
    tx_steer.data[1] = 0x05U;
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "stale RX tick blocks steering TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}

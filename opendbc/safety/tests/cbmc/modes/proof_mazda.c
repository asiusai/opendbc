#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set all 5 Mazda RX checks to valid and fresh at cbmc_timer_val.
static void mazda_set_all_rx_valid(void) {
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

void proof_mazda_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_MAZDA, param);

  __CPROVER_assert(status == 0, "SAFETY_MAZDA init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "3 Mazda TX msgs");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Mazda RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_mazda_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_MAZDA, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-127, 128);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -800 && safety_a.state.desired_torque_last <= 800);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -800 && safety_a.state.rt_torque_last <= 800);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = msg_matches(&msg, MAZDA_LKAS, 0U, 8U) ||
                     msg_matches(&msg, MAZDA_CRZ_BTNS, 0U, 8U) ||
                     msg_matches(&msg, MAZDA_LKAS_HUD, 0U, 8U);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Mazda TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted packet blocked in Mazda TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy equality");
}

void proof_mazda_tx_steering_0x243(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MAZDA, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-127, 128);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -800 && safety_a.state.desired_torque_last <= 800);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -800 && safety_a.state.rt_torque_last <= 800);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(MAZDA_LKAS, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  int torque = from_offset(GET_BYTES_BE(&msg, 0, 2) & 0xFFFU, 2048);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_max = safety_a.state.torque_driver.max;
  int drv_min = safety_a.state.torque_driver.min;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay malfunction blocks 0x243");
  }
  if (!controls_before && torque != 0) {
    __CPROVER_assert(!allowed, "non-zero 0x243 torque blocked when disengaged");
  }
  if (allowed) {
    __CPROVER_assert(torque >= -800 && torque <= 800, "0x243 torque bounded by +/-800");
    if (controls_before) {
      int hi_rl = safety_max_int(last_before, 0) + 10;
      int lo_rl = safety_min_int(last_before, 0) - 10;
      __CPROVER_assert(torque <= hi_rl && torque >= lo_rl, "0x243 obeys max_rate_up = 10");
      int hi_rt = safety_max_int(rt_before, 0) + 300;
      int lo_rt = safety_min_int(rt_before, 0) - 300;
      __CPROVER_assert(torque <= hi_rt && torque >= lo_rt, "0x243 obeys max_rt_delta = 300");
      int drv_hi = safety_max_int(800 + (15 + drv_max), 0);
      int drv_lo = safety_min_int(-800 + (-15 + drv_min), 0);
      int hi_all = safety_max_int(last_before - 25, drv_hi);
      int lo_all = safety_min_int(last_before + 25, drv_lo);
      __CPROVER_assert(torque <= hi_all && torque >= lo_all, "0x243 obeys driver limit and rate_down = 25");
    }
  }
  // Non-vacuity: valid small torque while engaged is allowed
  if (!relay_before && controls_before && torque == 10 && last_before == 0 && rt_before == 0 &&
      drv_max >= 0 && drv_min <= 0) {
    __CPROVER_assert(allowed, "clean small torque command while engaged is allowed");
  }
  if (!controls_before) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque limiter resets when disengaged");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "0x243 preserves dual-copy equality");
}

void proof_mazda_tx_buttons_0x09d_and_hud(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MAZDA, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_hud = nondet_bool();
  CANPacket_t msg = is_hud ? nondet_can_packet_for(MAZDA_LKAS_HUD, 0U, 8U)
                           : nondet_can_packet_for(MAZDA_CRZ_BTNS, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  bool allowed = safety_tx_hook(&msg);
  bool expected = is_hud ? !relay_before : (!relay_before && (controls_before || (msg.data[0] == 0x1U)));
  __CPROVER_assert(allowed == expected, "0x09d cancel-only when disengaged and 0x440 HUD exact");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "TX preserves dual-copy equality");
}

void proof_mazda_rx_no_ub_and_disengage(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MAZDA, 0U) == 0, "init succeeds");
  cbmc_timer_val = nondet_uint32_t();
  mazda_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);

  if (scenario == 0U) {
    // Arbitrary packet: no UB, relay malfunction detection on bus 0 for 0x243 / 0x440
    safety_a.state.controls_allowed = true;
    safety_a.state.safety_mode_cnt = nondet_uint32_t();
    __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet();
    uint32_t cnt_before = safety_a.state.safety_mode_cnt;
    bool valid = safety_rx_hook(&msg);
    __CPROVER_assert(valid, "Mazda RX has no checksum/counter/qf rejections");
    if (cnt_before > 1U && msg.bus == 0U && (msg.addr == MAZDA_LKAS || msg.addr == MAZDA_LKAS_HUD)) {
      __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr on bus 0 sets relay_malfunction");
    }
  } else if (scenario == 1U) {
    // Brake press on PEDALS (0x165 bit 4) disengages on rising edge or while moving
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brk = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(MAZDA_PEDALS, 0U, 8U);
    bool brk = GET_BIT(&msg, 4U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x165 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "0x165 brake_pressed exact");
    if (brk && (!prev_brk || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "0x165 brake exits controls");
    }
  } else if (scenario == 2U) {
    // CRZ_CTRL (0x21c bit 3): rising edge engages, off exits
    bool prev_cruise = nondet_bool();
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(MAZDA_CRZ_CTRL, 0U, 8U);
    bool cruise = GET_BIT(&msg, 3U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x21c accepted");
    if (!cruise) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise off exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before, "cruise held preserves controls");
    }
  } else if (scenario == 3U) {
    // ENGINE_DATA (0x202): vehicle_moving (> 10) and gas_pressed
    CANPacket_t msg = nondet_can_packet_for(MAZDA_ENGINE_DATA, 0U, 8U);
    uint32_t spd = GET_BYTES_BE(&msg, 2, 2);
    bool gas = (msg.data[4] | (msg.data[5] & 0xF0U)) != 0U;
    __CPROVER_assert(safety_rx_hook(&msg), "0x202 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == (spd > 10U), "0x202 moving threshold > 10 exact");
    __CPROVER_assert(safety_a.state.gas_pressed == gas, "0x202 gas_pressed exact");
  } else {
    // STEER_TORQUE (0x240): driver torque = data[0] - 127
    CANPacket_t msg = nondet_can_packet_for(MAZDA_STEER_TORQUE, 0U, 8U);
    int expected_drv = (int)msg.data[0] - 127;
    __CPROVER_assert(safety_rx_hook(&msg), "0x240 accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_drv, "0x240 driver torque exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_mazda_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MAZDA, 0U) == 0, "init succeeds");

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
    bool blocked = (addr == (int)MAZDA_LKAS) || (addr == (int)MAZDA_LKAS_HUD);
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 blocks 0x243 and 0x440 only");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy");

  // 1s stale RX timeout
  cbmc_timer_val = 2000000U;
  mazda_set_all_rx_valid();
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
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy");
}

void proof_mazda_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MAZDA, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  mazda_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 3U);

  if (event == 0U) {
    // Brake press (0x165) -> steering torque 0x243 and resume 0x09d blocked
    CANPacket_t rx = nondet_can_packet_for(MAZDA_PEDALS, 0U, 8U);
    rx.data[0] |= (1U << 4);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx accepted");
  } else if (event == 1U) {
    // Cruise off (0x21c) -> steering torque 0x243 and resume 0x09d blocked
    CANPacket_t rx = nondet_can_packet_for(MAZDA_CRZ_CTRL, 0U, 8U);
    rx.data[0] &= (uint8_t)~(1U << 3);
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off rx accepted");
  } else {
    // Stale RX (>1s) caught by safety_tick -> steering torque 0x243 and resume 0x09d blocked
    cbmc_timer_val = 2000000U;
    safety_tick();
  }

  CANPacket_t tx_str = nondet_can_packet_for(MAZDA_LKAS, 0U, 8U);
  int torque = from_offset(GET_BYTES_BE(&tx_str, 0, 2) & 0xFFFU, 2048);
  __CPROVER_assume(torque != 0);
  __CPROVER_assert(!safety_tx_hook(&tx_str), "disengage blocks subsequent 0x243 steering torque");

  CANPacket_t tx_btn = nondet_can_packet_for(MAZDA_CRZ_BTNS, 0U, 8U);
  __CPROVER_assume(tx_btn.data[0] != 0x1U);
  __CPROVER_assert(!safety_tx_hook(&tx_btn), "disengage blocks non-cancel 0x09d buttons");

  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy equality");
}

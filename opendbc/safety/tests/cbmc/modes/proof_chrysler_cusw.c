#include "opendbc/safety/tests/cbmc/cbmc_common.h"

#ifdef ALLOW_DEBUG
// Helper: populate a valid Chrysler CUSW CRC-8 checksum on the final byte (len 5 or len 8).
static void cusw_set_valid_checksum(CANPacket_t *msg) {
  uint32_t len = GET_LEN(msg);
  msg->data[len - 1U] = (uint8_t)chrysler_compute_checksum(msg);
}

// Helper: set expected 4-bit counter in byte (len - 2) low nibble.
static void cusw_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  uint32_t cb = GET_LEN(msg) - 2U;
  msg->data[cb] = (uint8_t)((msg->data[cb] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: set all 5 Chrysler CUSW RX checks to valid and fresh at cbmc_timer_val.
static void cusw_set_all_rx_valid(void) {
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
#endif

void proof_chrysler_cusw_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
#ifdef ALLOW_DEBUG
  int status = set_safety_hooks(SAFETY_CHRYSLER_CUSW, param);

  __CPROVER_assert(status == 0, "SAFETY_CHRYSLER_CUSW init succeeds for all params under ALLOW_DEBUG");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Chrysler CUSW RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "3 Chrysler CUSW TX messages");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
#else
  // Mode 30 (SAFETY_CHRYSLER_CUSW) must never be registered in release builds
  int status = set_safety_hooks(30U, param);
  __CPROVER_assert(status == -1, "SAFETY_CHRYSLER_CUSW rejected in release builds");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls remain disallowed");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after rejected init");
#endif
}

#ifdef ALLOW_DEBUG
void proof_chrysler_cusw_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-2048, 2047);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -250 && safety_a.state.desired_torque_last <= 250);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -250 && safety_a.state.rt_torque_last <= 250);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = msg_matches(&msg, 0x1F6U, 0U, 4U) ||
                     msg_matches(&msg, 0x5DCU, 0U, 4U) ||
                     msg_matches(&msg, 0x2FAU, 0U, 3U);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Chrysler CUSW TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Chrysler CUSW TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "CUSW TX preserves dual-copy equality");
}

void proof_chrysler_cusw_tx_steering_0x1f6(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-2048, 2047);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -250 && safety_a.state.desired_torque_last <= 250);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -250 && safety_a.state.rt_torque_last <= 250);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x1F6U, 0U, 4U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = from_offset(GET_BYTES_BE(&msg, 0, 2) >> 5, 1024);
  bool steer_req = GET_BIT(&msg, 12U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x1F6 TX");
  }
  if (!controls_before) {
    if (desired_torque != 0) {
      __CPROVER_assert(!allowed, "non-zero torque blocked when controls disallowed");
    }
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque state resets when controls disallowed");
  }
  if (!steer_req && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque without LKAS_CONTROL_BIT blocked");
  }
  if (allowed) {
    __CPROVER_assert(desired_torque >= -250 && desired_torque <= 250, "CUSW torque within +/-250");
    if (controls_before) {
      __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + 4 &&
                       desired_torque >= safety_min_int(last_before, 0) - 4,
                       "CUSW torque rate-up <= 4");
      __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + 150 &&
                       desired_torque >= safety_min_int(rt_before, 0) - 150,
                       "CUSW RT torque delta <= 150");
    }
  }
  // Non-vacuity: valid small torque while engaged is allowed
  if (controls_before && !relay_before && steer_req && desired_torque == 3 &&
      last_before == 0 && rt_before == 0 &&
      safety_a.state.torque_meas.min == 0 && safety_a.state.torque_meas.max == 0) {
    __CPROVER_assert(allowed, "clean active CUSW steering command is allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x1F6 TX");
}

void proof_chrysler_cusw_tx_buttons_0x2fa(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x2FAU, 0U, 3U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_cancel = (msg.data[0] == 1U);
  bool is_resume = (msg.data[0] == 0x10U);

  bool allowed = safety_tx_hook(&msg);

  // Fixed-bug regression: ACC_Cancel cannot mask ACC_Resume or any other byte-0 button while disengaged
  if (!controls_before && allowed) {
    __CPROVER_assert(msg.data[0] == 1U, "Chrysler CUSW allows only pure ACC_Cancel when disengaged");
  }
  bool expected = !relay_before && (is_cancel || (is_resume && controls_before));
  __CPROVER_assert(allowed == expected, "0x2FA exact cancel/resume gating specification");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x2FA TX");
}

// Bug check for chrysler_cusw.h:80-89 against chrysler_cusw.dbc:118-128 & chrysler.h:167-168:
// Byte 0 of CRUISE_BUTTONS (0x2FA) holds ACC_Accel (bit 2), ACC_Decel (bit 3), ACC_Resume (bit 4),
// Cruise_OnOff (bit 6), and ACC_OnOff (bit 7). While disengaged, setting ACC_Cancel must NOT
// allow setting any of those cruise engage/accelerate buttons.
void proof_chrysler_cusw_tx_buttons_other_engage_bits_blocked(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");
  __CPROVER_assert(!safety_a.state.controls_allowed, "starts disengaged");

  CANPacket_t msg = nondet_can_packet_for(0x2FAU, 0U, 3U);
  if (safety_tx_hook(&msg)) {
    // Mask 0xDC = bit 2 (ACC_Accel) | bit 3 (ACC_Decel) | bit 4 (ACC_Resume) |
    //             bit 6 (Cruise_OnOff) | bit 7 (ACC_OnOff)
    __CPROVER_assert((msg.data[0] & 0xDCU) == 0U,
                     "0x2FA blocks ACC_Accel, ACC_Decel, ACC_Resume, Cruise_OnOff, ACC_OnOff when disengaged");
  }
}

void proof_chrysler_cusw_rx_no_ub_and_validation(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  cusw_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_meas = nondet_valid_sample(-2048, 2047);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid CUSW RX always exits controls");
  }
  if (cnt_before > 1U && msg.bus == 0U && (msg.addr == 0x1F6U || msg.addr == 0x5DCU)) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x1F6 or 0x5DC on bus 0 triggers relay_malfunction");
  }
  if (msg.addr == 0x2FAU) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "0x2FA never triggers relay_malfunction");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "CUSW RX preserves dual-copy equality");
}

void proof_chrysler_cusw_rx_bad_checksum_counter_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  cusw_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  // All 5 CUSW RX checks (both len-8 and len-5 messages) enforce CRC-8 checksum and mod-16 counter
  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 5U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  bool bad_checksum = nondet_bool();
  if (bad_checksum) {
    cusw_set_counter_on_msg(&msg, 1U);
    uint32_t comp = chrysler_compute_checksum(&msg);
    __CPROVER_assume(msg.data[m->len - 1U] != (uint8_t)comp);
  } else {
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 15U;
    sync_safety_copies();
    uint8_t actual_cnt = chrysler_cusw_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 0U);  // expected wraparound 15 -> 0
    cusw_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad CRC-8 checksum or wrong counter rejects CUSW RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected CUSW RX exits controls");
}

void proof_chrysler_cusw_rx_disengage_and_updates(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  cusw_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);

  if (scenario == 0U) {
    // Brake (0x1E8, len 5, bit 18)
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x1E8U, 0U, 5U);
    cusw_set_counter_on_msg(&msg, 1U);
    cusw_set_valid_checksum(&msg);
    bool pressed = GET_BIT(&msg, 18U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x1E8 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == pressed, "0x1E8 sets brake_pressed exact");
    if (pressed && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 1U) {
    // Cruise (0x2EC, len 8, bit 7)
    bool prev_engaged = nondet_bool();
    safety_a.state.controls_allowed = prev_engaged;
    safety_a.state.cruise_engaged_prev = prev_engaged;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x2ECU, 0U, 8U);
    cusw_set_counter_on_msg(&msg, 1U);
    cusw_set_valid_checksum(&msg);
    bool acc_active = GET_BIT(&msg, 7U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x2EC accepted");
    __CPROVER_assert(safety_a.state.controls_allowed == acc_active, "0x2EC ACC_ACTIVE controls engagement");
  } else if (scenario == 2U) {
    // Gas (0x1FE, len 5, data[1] != 0)
    CANPacket_t msg = nondet_can_packet_for(0x1FEU, 0U, 5U);
    cusw_set_counter_on_msg(&msg, 1U);
    cusw_set_valid_checksum(&msg);
    bool expected_gas = msg.data[1] != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x1FE accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas &&
                     safety_a.state.gas_pressed_prev == expected_gas,
                     "0x1FE sets gas_pressed exact");
  } else if (scenario == 3U) {
    // Vehicle moving (0x1E4, len 8)
    CANPacket_t msg = nondet_can_packet_for(0x1E4U, 0U, 8U);
    cusw_set_counter_on_msg(&msg, 1U);
    cusw_set_valid_checksum(&msg);
    bool expected = (GET_BYTES_BE(&msg, 4, 2) & 0xFFFU) != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x1E4 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == expected, "0x1E4 sets vehicle_moving exact");
  } else {
    // Measured motor torque (0x1EC, len 8)
    CANPacket_t msg = nondet_can_packet_for(0x1ECU, 0U, 8U);
    cusw_set_counter_on_msg(&msg, 1U);
    cusw_set_valid_checksum(&msg);
    int expected = from_offset(GET_BYTES_BE(&msg, 3, 2) & 0xFFFU, 2048);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x1EC accepted");
    __CPROVER_assert(safety_a.state.torque_meas.values[0] == expected, "0x1EC updates torque_meas exact");
  }
}

void proof_chrysler_cusw_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");

  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards all messages to bus 2");
  } else {
    bool blocked = (addr == 0x1F6) || (addr == 0x5DC);
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 blocks only 0x1F6 and 0x5DC");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // 1s stale RX timeout
  cbmc_timer_val = 2000000U;
  cusw_set_all_rx_valid();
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

void proof_chrysler_cusw_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  cusw_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  sync_safety_copies();

  // Active steering torque = +1 (raw = 1025 = 0x401 -> shifted left by 5 = 0x8020, bit 12 = 0x10 in byte 1)
  CANPacket_t tx_steer = nondet_can_packet_for(0x1F6U, 0U, 4U);
  tx_steer.data[0] = 0x80U;
  tx_steer.data[1] = 0x30U;  // top 3 bits = 001 (raw 1025 -> +1), bit 4 (bit 12) = 1

  // Resume + Cancel combined (0x11): regression ensures cancel cannot mask resume after disengage
  CANPacket_t tx_cancel_resume = nondet_can_packet_for(0x2FAU, 0U, 3U);
  tx_cancel_resume.data[0] = 0x11U;

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 4U);

  if (event == 0U) {
    // 1. Brake press on 0x1E8 -> steering and cancel+resume blocked
    CANPacket_t rx = nondet_can_packet_for(0x1E8U, 0U, 5U);
    rx.data[2] |= 0x04U;  // bit 18 = 1
    cusw_set_counter_on_msg(&rx, 1U);
    cusw_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "brake disengage blocks 0x1F6 steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_cancel_resume), "brake disengage blocks 0x2FA cancel+resume TX");
  } else if (event == 1U) {
    // 2. ACC off on 0x2EC -> steering and cancel+resume blocked
    CANPacket_t rx = nondet_can_packet_for(0x2ECU, 0U, 8U);
    rx.data[0] &= (uint8_t)~0x80U;  // bit 7 = 0
    cusw_set_counter_on_msg(&rx, 1U);
    cusw_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "ACC off rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "ACC off blocks 0x1F6 steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_cancel_resume), "ACC off blocks 0x2FA cancel+resume TX");
  } else if (event == 2U) {
    // 3. Bad CRC-8 checksum on len-5 0x1E8 -> steering blocked
    CANPacket_t rx = nondet_can_packet_for(0x1E8U, 0U, 5U);
    cusw_set_counter_on_msg(&rx, 1U);
    rx.data[4] = (uint8_t)(chrysler_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "bad checksum blocks 0x1F6 steering TX");
  } else {
    // 4. Stale RX (> 1s) caught by safety_tick -> steering blocked
    cbmc_timer_val = 2000000U;
    safety_tick();
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "stale RX tick blocks 0x1F6 steering TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
#endif

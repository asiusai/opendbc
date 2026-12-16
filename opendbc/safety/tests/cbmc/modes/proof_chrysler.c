#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid Chrysler CRC-8 checksum on the final byte.
static void chrysler_set_valid_checksum(CANPacket_t *msg) {
  uint32_t len = GET_LEN(msg);
  msg->data[len - 1U] = (uint8_t)chrysler_compute_checksum(msg);
}

// Helper: set expected 4-bit counter in byte 6 high nibble.
static void chrysler_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[6] = (uint8_t)((msg->data[6] & 0x0FU) | ((cnt & 0x0FU) << 4));
}

// Helper: set all 5 Chrysler RX checks to valid and fresh at cbmc_timer_val.
static void chrysler_set_all_rx_valid(void) {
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

// Helper: expected Chrysler platform for a given param.
static ChryslerPlatform chrysler_expected_platform(uint16_t param) {
  if ((param & 1U) == 1U) {
    return CHRYSLER_RAM_DT;
  }
#ifdef ALLOW_DEBUG
  if ((param & 2U) == 2U) {
    return CHRYSLER_RAM_HD;
  }
#endif
  return CHRYSLER_PACIFICA;
}

// Helper: check whether a packet is in Chrysler's active TX whitelist for platform.
static bool chrysler_is_tx_whitelisted(const CANPacket_t *msg, ChryslerPlatform plat) {
  if (plat == CHRYSLER_RAM_DT) {
    return msg_matches(msg, CHRYSLER_RAM_DT_CRUISE_BUTTONS, 2U, 3U) ||
           msg_matches(msg, CHRYSLER_RAM_DT_LKAS_COMMAND, 0U, 8U) ||
           msg_matches(msg, CHRYSLER_RAM_DT_DAS_6, 0U, 8U);
  }
#ifdef ALLOW_DEBUG
  if (plat == CHRYSLER_RAM_HD) {
    return msg_matches(msg, CHRYSLER_RAM_HD_CRUISE_BUTTONS, 2U, 3U) ||
           msg_matches(msg, CHRYSLER_RAM_HD_LKAS_COMMAND, 0U, 8U) ||
           msg_matches(msg, CHRYSLER_RAM_HD_DAS_6, 0U, 8U);
  }
#endif
  return msg_matches(msg, CHRYSLER_CRUISE_BUTTONS, 0U, 3U) ||
         msg_matches(msg, CHRYSLER_LKAS_COMMAND, 0U, 6U) ||
         msg_matches(msg, CHRYSLER_DAS_6, 0U, 8U);
}

void proof_chrysler_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_CHRYSLER, param);

  ChryslerPlatform expected_plat = chrysler_expected_platform(param);

  __CPROVER_assert(status == 0, "SAFETY_CHRYSLER init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.chrysler_platform == expected_plat,
                   "Chrysler platform selection exact (RAM_DT > RAM_HD > Pacifica; no RAM_HD in release)");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Chrysler RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 3, "3 Chrysler TX messages");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_chrysler_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -361 && safety_a.state.desired_torque_last <= 361);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -361 && safety_a.state.rt_torque_last <= 361);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = chrysler_is_tx_whitelisted(&msg, safety_a.setup.chrysler_platform);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Chrysler TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Chrysler TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "Chrysler TX preserves dual-copy equality");
}

void proof_chrysler_tx_steering(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");

  ChryslerPlatform plat = safety_a.setup.chrysler_platform;
  int max_torque = (plat == CHRYSLER_PACIFICA) ? 261 : ((plat == CHRYSLER_RAM_DT) ? 350 : 361);
  int max_rate = (plat == CHRYSLER_PACIFICA) ? 3 : ((plat == CHRYSLER_RAM_DT) ? 6 : 14);
  int max_rt = (plat == CHRYSLER_RAM_HD) ? 182 : 112;
  uint32_t lkas_addr = chrysler_get_addrs()->LKAS_COMMAND;
  uint8_t lkas_len = (plat == CHRYSLER_PACIFICA) ? 6U : 8U;

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_meas = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -max_torque &&
                   safety_a.state.desired_torque_last <= max_torque);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -max_torque &&
                   safety_a.state.rt_torque_last <= max_torque);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(lkas_addr, 0U, lkas_len);
  cbmc_timer_val = nondet_uint32_t();

  int start_byte = (plat == CHRYSLER_PACIFICA) ? 0 : 1;
  int desired_torque = from_offset(GET_BYTES_BE(&msg, start_byte, 2) & 0x7FFU, 1024);
  bool steer_req = (plat == CHRYSLER_PACIFICA) ? GET_BIT(&msg, 4U) : ((msg.data[3] & 0x7U) == 2U);

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks LKAS_COMMAND TX");
  }
  if (!controls_before) {
    if (desired_torque != 0) {
      __CPROVER_assert(!allowed, "non-zero torque blocked when controls disallowed");
    }
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque state resets when controls disallowed");
  }
  if (!steer_req && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque without valid steer_req blocked");
  }
  if (allowed) {
    __CPROVER_assert(desired_torque >= -max_torque && desired_torque <= max_torque,
                     "Chrysler torque within per-platform cap");
    if (controls_before) {
      __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + max_rate &&
                       desired_torque >= safety_min_int(last_before, 0) - max_rate,
                       "Chrysler torque rate-up bounded");
      __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + max_rt &&
                       desired_torque >= safety_min_int(rt_before, 0) - max_rt,
                       "Chrysler RT torque delta bounded");
    }
  }
  // Non-vacuity: valid small torque while engaged is allowed
  if (controls_before && !relay_before && steer_req && desired_torque == 2 &&
      last_before == 0 && rt_before == 0 &&
      safety_a.state.torque_meas.min == 0 && safety_a.state.torque_meas.max == 0) {
    __CPROVER_assert(allowed, "clean active Chrysler steering command is allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after steering TX");
}

void proof_chrysler_tx_buttons(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");

  ChryslerPlatform plat = safety_a.setup.chrysler_platform;
  uint32_t btn_addr = chrysler_get_addrs()->CRUISE_BUTTONS;
  uint8_t btn_bus = (plat == CHRYSLER_PACIFICA) ? 0U : 2U;

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(btn_addr, btn_bus, 3U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;

  bool allowed = safety_tx_hook(&msg);
  bool expected = !relay_before && ((msg.data[0] == 1U) || ((msg.data[0] == 0x10U) && controls_before));

  __CPROVER_assert(allowed == expected,
                   "Chrysler CRUISE_BUTTONS allows only exact cancel (0x01) or engaged resume (0x10)");
  if (allowed) {
    __CPROVER_assert(msg.data[0] == 1U || msg.data[0] == 0x10U,
                     "no combined buttons or non-cancel/non-resume buttons ever allowed");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after buttons TX");
}

void proof_chrysler_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  chrysler_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_meas = nondet_valid_sample(-1024, 1023);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  ChryslerPlatform plat = safety_a.setup.chrysler_platform;
  uint32_t lkas_addr = chrysler_get_addrs()->LKAS_COMMAND;
  uint32_t das6_addr = (plat == CHRYSLER_PACIFICA) ? CHRYSLER_DAS_6 :
#ifdef ALLOW_DEBUG
                       (plat == CHRYSLER_RAM_HD) ? CHRYSLER_RAM_HD_DAS_6 :
#endif
                       CHRYSLER_RAM_DT_DAS_6;
  uint32_t btn_addr = chrysler_get_addrs()->CRUISE_BUTTONS;

  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Chrysler RX always exits controls");
  }
  if (cnt_before > 1U && msg.bus == 0U && (msg.addr == lkas_addr || msg.addr == das6_addr)) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "LKAS_COMMAND or DAS_6 on bus 0 triggers relay_malfunction");
  }
  if (msg.addr == btn_addr) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "CRUISE_BUTTONS never triggers relay_malfunction");
  }
}

void proof_chrysler_rx_dual_copy(void) {
  uint16_t param = nondet_bool() ? 1U : 0U;
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  chrysler_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = 2U;
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  bool valid = safety_rx_hook(&msg);
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Chrysler RX exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "Chrysler RX preserves dual-copy equality");
}

void proof_chrysler_rx_bad_checksum_counter_blocks(void) {
  uint8_t plat_pick = nondet_uint8_t();
#ifdef ALLOW_DEBUG
  __CPROVER_assume(plat_pick < 3U);
  uint16_t params[3] = {0U, 1U, 2U};
#else
  __CPROVER_assume(plat_pick < 2U);
  uint16_t params[2] = {0U, 1U};
#endif
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, params[plat_pick]) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  chrysler_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 5U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  // Pacifica SPEED_1 (514) has ignore_checksum and ignore_counter; test all checked messages
  __CPROVER_assume(!m->ignore_checksum && !m->ignore_counter);

  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  bool bad_checksum = nondet_bool();
  if (bad_checksum) {
    chrysler_set_counter_on_msg(&msg, 1U);
    uint32_t comp = chrysler_compute_checksum(&msg);
    __CPROVER_assume(msg.data[7] != (uint8_t)comp);
  } else {
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 15U;
    sync_safety_copies();
    uint8_t actual_cnt = chrysler_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 0U);  // expected wraparound 15 -> 0
    chrysler_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad CRC-8 checksum or wrong counter rejects Chrysler RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected Chrysler RX exits controls");
}

void proof_chrysler_rx_disengage_and_updates(void) {
  uint8_t plat_pick = nondet_uint8_t();
#ifdef ALLOW_DEBUG
  __CPROVER_assume(plat_pick < 3U);
  uint16_t params[3] = {0U, 1U, 2U};
#else
  __CPROVER_assume(plat_pick < 2U);
  uint16_t params[2] = {0U, 1U};
#endif
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, params[plat_pick]) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  chrysler_set_all_rx_valid();
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;

  ChryslerPlatform plat = safety_a.setup.chrysler_platform;
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);

  if (scenario == 0U) {
    // Brake pressed (ESP_1, bus 0): ((data[0] & 0xF) >> 2) == 1
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(chrysler_get_addrs()->ESP_1, 0U, 8U);
    chrysler_set_counter_on_msg(&msg, 1U);
    chrysler_set_valid_checksum(&msg);
    bool pressed = ((msg.data[0] & 0xFU) >> 2U) == 1U;

    __CPROVER_assert(rx_hook_copy(&msg), "valid ESP_1 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == pressed, "ESP_1 sets brake_pressed exact");
    if (pressed && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 1U) {
    // Cruise state (DAS_3: bus 0 Pacifica, bus 2 RAM DT/HD)
    bool prev_engaged = nondet_bool();
    safety_a.state.controls_allowed = prev_engaged;
    safety_a.state.cruise_engaged_prev = prev_engaged;

    uint8_t das_bus = (plat == CHRYSLER_PACIFICA) ? 0U : 2U;
    CANPacket_t msg = nondet_can_packet_for(chrysler_get_addrs()->DAS_3, das_bus, 8U);
    chrysler_set_counter_on_msg(&msg, 1U);
    chrysler_set_valid_checksum(&msg);
    bool acc_active = GET_BIT(&msg, 21U);

    __CPROVER_assert(rx_hook_copy(&msg), "valid DAS_3 accepted");
    __CPROVER_assert(safety_a.state.controls_allowed == acc_active, "DAS_3 ACC_ACTIVE controls engagement");
  } else if (scenario == 2U) {
    // Gas pressed (ECM_5, bus 0)
    CANPacket_t msg = nondet_can_packet_for(chrysler_get_addrs()->ECM_5, 0U, 8U);
    chrysler_set_counter_on_msg(&msg, 1U);
    chrysler_set_valid_checksum(&msg);
    bool expected_gas = msg.data[0] != 0U;

    __CPROVER_assert(rx_hook_copy(&msg), "valid ECM_5 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas &&
                     safety_a.state.gas_pressed_prev == expected_gas,
                     "ECM_5 sets gas_pressed exact");
  } else if (scenario == 3U) {
    // Vehicle moving (514 on Pacifica, ESP_8 on RAM DT/HD)
    if (plat == CHRYSLER_PACIFICA) {
      CANPacket_t msg = nondet_can_packet_for(514U, 0U, 8U);
      uint32_t sl = GET_BYTES_BE(&msg, 0, 2) >> 4;
      uint32_t sr = GET_BYTES_BE(&msg, 2, 2) >> 4;
      __CPROVER_assert(rx_hook_copy(&msg), "Pacifica SPEED_1 accepted");
      __CPROVER_assert(safety_a.state.vehicle_moving == ((sl | sr) != 0U),
                       "Pacifica SPEED_1 sets vehicle_moving exact");
    } else {
      CANPacket_t msg = nondet_can_packet_for(chrysler_get_addrs()->ESP_8, 0U, 8U);
      chrysler_set_counter_on_msg(&msg, 1U);
      chrysler_set_valid_checksum(&msg);
      bool expected = GET_BYTES_BE(&msg, 4, 2) != 0U;
      __CPROVER_assert(rx_hook_copy(&msg), "RAM ESP_8 accepted");
      __CPROVER_assert(safety_a.state.vehicle_moving == expected, "RAM ESP_8 sets vehicle_moving exact");
    }
  } else {
    // Measured EPS torque (EPS_2, bus 0)
    CANPacket_t msg = nondet_can_packet_for(chrysler_get_addrs()->EPS_2, 0U, 8U);
    chrysler_set_counter_on_msg(&msg, 1U);
    chrysler_set_valid_checksum(&msg);
    int expected = from_offset(GET_BYTES_BE(&msg, 4, 2) & 0x7FFU, 1024);

    __CPROVER_assert(rx_hook_copy(&msg), "valid EPS_2 accepted");
    __CPROVER_assert(safety_a.state.torque_meas.values[0] == expected, "EPS_2 updates torque_meas exact");
  }
}

void proof_chrysler_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");

  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  ChryslerPlatform plat = safety_a.setup.chrysler_platform;
  int lkas_addr = (int)chrysler_get_addrs()->LKAS_COMMAND;
  int das6_addr = (plat == CHRYSLER_PACIFICA) ? CHRYSLER_DAS_6 :
#ifdef ALLOW_DEBUG
                  (plat == CHRYSLER_RAM_HD) ? CHRYSLER_RAM_HD_DAS_6 :
#endif
                  CHRYSLER_RAM_DT_DAS_6;

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards all messages to bus 2");
  } else {
    bool blocked = (addr == lkas_addr) || (addr == das6_addr);
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 blocks only LKAS_COMMAND and DAS_6");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // 1s stale RX timeout
  cbmc_timer_val = 2000000U;
  chrysler_set_all_rx_valid();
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

void proof_chrysler_end_to_end_rx_then_tx(void) {
  uint16_t param = nondet_bool() ? 1U : 0U;  // Pacifica or RAM DT
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER, param) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  chrysler_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  sync_safety_copies();

  ChryslerPlatform plat = safety_a.setup.chrysler_platform;
  uint32_t lkas_addr = chrysler_get_addrs()->LKAS_COMMAND;
  uint8_t lkas_len = (plat == CHRYSLER_PACIFICA) ? 6U : 8U;
  uint32_t btn_addr = chrysler_get_addrs()->CRUISE_BUTTONS;
  uint8_t btn_bus = (plat == CHRYSLER_PACIFICA) ? 0U : 2U;

  // Build a non-zero active steering command (torque = +1, raw = 1025 = 0x401)
  CANPacket_t tx_steer = nondet_can_packet_for(lkas_addr, 0U, lkas_len);
  if (plat == CHRYSLER_PACIFICA) {
    tx_steer.data[0] = 0x14U;  // bit 4 steer_req=1, bits 2..0 = 4
    tx_steer.data[1] = 0x01U;  // raw 0x401 = 1025 -> torque +1
  } else {
    tx_steer.data[1] = 0x04U;
    tx_steer.data[2] = 0x01U;  // raw 0x401 = 1025 -> torque +1
    tx_steer.data[3] = 0x02U;  // steer_req = 2
  }
  CANPacket_t tx_resume = nondet_can_packet_for(btn_addr, btn_bus, 3U);
  tx_resume.data[0] = 0x10U;

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 4U);

  if (event == 0U) {
    // 1. Brake press on ESP_1 -> steering & resume blocked
    CANPacket_t rx = {0};
    rx.addr = chrysler_get_addrs()->ESP_1;
    rx.bus = 0U;
    rx.data_len_code = 8U;
    rx.data[0] = 0x04U;  // ((data[0] & 0xF) >> 2) == 1
    chrysler_set_counter_on_msg(&rx, 1U);
    chrysler_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "brake disengage blocks steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_resume), "brake disengage blocks resume TX");
  } else if (event == 1U) {
    // 2. ACC off on DAS_3 -> steering & resume blocked
    uint8_t das_bus = (plat == CHRYSLER_PACIFICA) ? 0U : 2U;
    CANPacket_t rx = {0};
    rx.addr = chrysler_get_addrs()->DAS_3;
    rx.bus = das_bus;
    rx.data_len_code = 8U;
    chrysler_set_counter_on_msg(&rx, 1U);
    chrysler_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "DAS_3 off rx valid");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "ACC off blocks steering TX");
    __CPROVER_assert(!safety_tx_hook(&tx_resume), "ACC off blocks resume TX");
  } else if (event == 2U) {
    // 3. Bad CRC-8 checksum on EPS_2 -> steering blocked
    CANPacket_t rx = {0};
    rx.addr = chrysler_get_addrs()->EPS_2;
    rx.bus = 0U;
    rx.data_len_code = 8U;
    rx.data[4] = nondet_uint8_t();
    chrysler_set_counter_on_msg(&rx, 1U);
    rx.data[7] = (uint8_t)(chrysler_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "bad checksum blocks steering TX");
  } else {
    // 4. Stale RX (> 1s) caught by safety_tick -> steering blocked
    cbmc_timer_val = 2000000U;
    safety_tick();
    __CPROVER_assert(!safety_tx_hook(&tx_steer), "stale RX tick blocks steering TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}

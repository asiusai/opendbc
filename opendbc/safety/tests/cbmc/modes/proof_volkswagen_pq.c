#include "opendbc/safety/tests/cbmc/cbmc_common.h"

#define VW_PQ_FLAG_PT_BUS_1 4U

// Helper: set 4-bit counter on PQ checked messages (Lenkhilfe_3 byte 1 high nibble, GRA_Neu byte 2 high nibble).
static void pq_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == MSG_LENKHILFE_3) {
    msg->data[1] = (uint8_t)((msg->data[1] & 0x0FU) | ((cnt & 0x0FU) << 4));
  } else if (msg->addr == MSG_GRA_NEU) {
    msg->data[2] = (uint8_t)((msg->data[2] & 0x0FU) | ((cnt & 0x0FU) << 4));
  }
}

// Helper: populate valid PQ XOR checksum (byte 7 for Motor_5, byte 0 otherwise).
static void pq_set_valid_checksum(CANPacket_t *msg) {
  uint32_t cs_byte = (msg->addr == MSG_MOTOR_5) ? 7U : 0U;
  msg->data[cs_byte] = (uint8_t)volkswagen_pq_compute_checksum(msg);
}

// Helper: set all 6 PQ RX checks to valid and fresh at cbmc_timer_val.
static void pq_set_all_rx_valid(void) {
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

void proof_vw_pq_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
#ifdef ALLOW_DEBUG
  int status = set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param);

  __CPROVER_assert(status == 0, "SAFETY_VOLKSWAGEN_PQ init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.state.acc_main_on, "acc_main_on starts false");

  bool golf_mk6 = ((param & VW_PQ_FLAG_PT_BUS_1) == VW_PQ_FLAG_PT_BUS_1);
  bool expect_long = !golf_mk6 && ((param & FLAG_VOLKSWAGEN_LONG_CONTROL) == FLAG_VOLKSWAGEN_LONG_CONTROL);
  __CPROVER_assert(safety_a.setup.volkswagen_pq_pt_bus == (golf_mk6 ? 1U : 0U),
                   "PQ powertrain bus exact");
  __CPROVER_assert(safety_a.setup.volkswagen_longitudinal == expect_long,
                   "PQ longitudinal enabled if and only if LONG flag without PT_BUS_1");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 6, "6 PQ RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 4, "4 PQ TX messages");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");

  // Asius Golf Mk6 PQ35 (PT_BUS_1) config invariants
  const safety_config *cfg = &safety_a.setup.current_safety_config;
  for (int i = 0; i < cfg->rx_checks_len; i++) {
    __CPROVER_assert(cfg->rx_checks[i].msg[0].bus == safety_a.setup.volkswagen_pq_pt_bus,
                     "all PQ RX checks monitor configured pt_bus");
  }
  if (golf_mk6) {
    __CPROVER_assert(!safety_a.setup.volkswagen_longitudinal,
                     "Golf Mk6 bus-1 never enables longitudinal (even with LONG_CONTROL set)");
    for (int i = 0; i < cfg->tx_msgs_len; i++) {
      __CPROVER_assert(!cfg->tx_msgs[i].check_relay, "Golf Mk6 bus-1 has no relay checks");
      __CPROVER_assert(cfg->tx_msgs[i].bus != 0U, "Golf Mk6 bus-1 never whitelists bus 0");
      __CPROVER_assert(cfg->tx_msgs[i].addr != MSG_ACC_SYSTEM &&
                       cfg->tx_msgs[i].addr != MSG_ACC_GRA_ANZEIGE,
                       "Golf Mk6 bus-1 never whitelists longitudinal messages");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
#else
  // SAFETY_VOLKSWAGEN_PQ (21) is debug-only and must be rejected in release builds
  __CPROVER_assert(set_safety_hooks(21U, param) == -1,
                   "release build rejects SAFETY_VOLKSWAGEN_PQ");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls stay disallowed on rejected init");
#endif
}

#ifdef ALLOW_DEBUG
void proof_vw_pq_tx_whitelist_relay_and_golf_mk6(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -1023 && safety_a.state.desired_torque_last <= 1023);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -1023 && safety_a.state.rt_torque_last <= 1023);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  bool golf_mk6 = ((param & VW_PQ_FLAG_PT_BUS_1) == VW_PQ_FLAG_PT_BUS_1);
  bool is_long = safety_a.setup.volkswagen_longitudinal;

  bool mk6_wl = msg_matches(&msg, MSG_HCA_1, 1U, 5U) ||
                msg_matches(&msg, MSG_LDW_1, 1U, 8U) ||
                msg_matches(&msg, MSG_GRA_NEU, 1U, 4U) ||
                msg_matches(&msg, MSG_GRA_NEU, 2U, 4U);
  bool long_wl = msg_matches(&msg, MSG_HCA_1, 0U, 5U) ||
                 msg_matches(&msg, MSG_LDW_1, 0U, 8U) ||
                 msg_matches(&msg, MSG_ACC_SYSTEM, 0U, 8U) ||
                 msg_matches(&msg, MSG_ACC_GRA_ANZEIGE, 0U, 8U);
  bool stock_wl = msg_matches(&msg, MSG_HCA_1, 0U, 5U) ||
                  msg_matches(&msg, MSG_LDW_1, 0U, 8U) ||
                  msg_matches(&msg, MSG_GRA_NEU, 0U, 4U) ||
                  msg_matches(&msg, MSG_GRA_NEU, 2U, 4U);
  bool is_whitelisted = golf_mk6 ? mk6_wl : (is_long ? long_wl : stock_wl);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all PQ TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in PQ TX");
  }
  // Explicit Asius Golf Mk6 PQ35 (FLAG_VOLKSWAGEN_PQ_PT_BUS_1) TX invariants
  if (golf_mk6 && allowed) {
    __CPROVER_assert(!safety_a.setup.volkswagen_longitudinal, "Golf Mk6 never enables longitudinal");
    __CPROVER_assert(msg.bus != 0U, "Golf Mk6 never transmits on bus 0");
    __CPROVER_assert(msg.addr != MSG_ACC_SYSTEM, "Golf Mk6 never transmits MSG_ACC_SYSTEM");
    __CPROVER_assert(msg.addr != MSG_ACC_GRA_ANZEIGE, "Golf Mk6 never transmits MSG_ACC_GRA_ANZEIGE");
    __CPROVER_assert((msg.bus == 1U) || (msg.bus == 2U && msg.addr == MSG_GRA_NEU),
                     "Golf Mk6 TX bus routing exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "PQ TX preserves dual-copy equality");
}

void proof_vw_pq_tx_hca_1(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -1023 && safety_a.state.desired_torque_last <= 1023);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -1023 && safety_a.state.rt_torque_last <= 1023);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  uint8_t pt_bus = (uint8_t)safety_a.setup.volkswagen_pq_pt_bus;
  CANPacket_t msg = nondet_can_packet_for(MSG_HCA_1, pt_bus, 5U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = sign_magnitude((GET_BYTES_LE(&msg, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&msg, 31U));
  uint8_t hca_status = msg.data[1] >> 4;
  bool steer_req = (hca_status == 5U) || (hca_status == 7U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_max = safety_a.state.torque_driver.max;
  int drv_min = safety_a.state.torque_driver.min;

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction blocks HCA_1
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks HCA_1");
  }
  // Rule 2: No non-zero torque when controls disallowed
  if (!controls_before && (desired_torque != 0)) {
    __CPROVER_assert(!allowed, "non-zero HCA_1 torque blocked when controls disallowed");
  }
  // Rule 3: Only HCA_Status 5 or 7 may command non-zero torque
  if (!steer_req && (desired_torque != 0)) {
    __CPROVER_assert(!allowed, "non-zero HCA_1 torque without HCA_Status 5 or 7 blocked");
  }
  // Rule 4: Allowed torque obeys max torque, rate, driver-fighting, and RT limits
  if (allowed) {
    __CPROVER_assert(desired_torque >= -300 && desired_torque <= 300,
                     "PQ HCA_1 torque bounded by +/-300");
    if (controls_before) {
      int hi_rl = safety_max_int(last_before, 0) + 6;
      int lo_rl = safety_min_int(last_before, 0) - 6;
      int drv_hi = safety_max_int(300 + ((80 + drv_max) * 3), 0);
      int drv_lo = safety_min_int(-300 + ((-80 + drv_min) * 3), 0);
      int hi_allowed = safety_min_int(hi_rl, safety_max_int(last_before - 10, drv_hi));
      int lo_allowed = safety_max_int(lo_rl, safety_min_int(last_before + 10, drv_lo));
      __CPROVER_assert(desired_torque <= hi_allowed && desired_torque >= lo_allowed,
                       "PQ HCA_1 torque obeys rate and driver-fighting limits");
      int rt_hi = safety_max_int(rt_before, 0) + 113;
      int rt_lo = safety_min_int(rt_before, 0) - 113;
      __CPROVER_assert(desired_torque <= rt_hi && desired_torque >= rt_lo,
                       "PQ HCA_1 torque obeys RT delta limit (+/-113)");
    }
  }
  // Rule 5: Reset trackers on violation or disengage
  if ((!allowed && !relay_before) || !controls_before) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "PQ HCA_1 violation or disengage resets torque trackers to 0");
  }
  // Rule 6: Non-vacuity — both HCA_Status 5 and 7 allow clean 6-unit torque step when engaged
  if (controls_before && !relay_before && (hca_status == 5U || hca_status == 7U) &&
      desired_torque == 6 && last_before == 0 && rt_before == 0 && drv_max == 0 && drv_min == 0) {
    __CPROVER_assert(allowed, "clean active PQ HCA_1 torque step with status 5 or 7 allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "PQ HCA_1 TX preserves dual-copy equality");
}

void proof_vw_pq_tx_acc_system(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  uint8_t bus = nondet_bool() ? 0U : 1U;
  CANPacket_t msg = nondet_can_packet_for(MSG_ACC_SYSTEM, bus, 8U);
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool gas_prev = safety_a.state.gas_pressed_prev;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_long = safety_a.setup.volkswagen_longitudinal;
  int desired_accel = from_offset((GET_BYTES_LE(&msg, 3, 2) & 0x7FFU) * 5U, 7220);

  bool allowed = safety_tx_hook(&msg);

  if (!is_long || bus != 0U) {
    // Stock and Golf Mk6 PT_BUS_1 (even with LONG_CONTROL) NEVER allow MSG_ACC_SYSTEM
    __CPROVER_assert(!allowed, "ACC_System blocked unless bus-0 longitudinal mode");
  } else {
    bool long_allowed = controls_before && !gas_prev;
    bool accel_ok = (desired_accel == 3010) ||
                    (long_allowed && desired_accel >= -3500 && desired_accel <= 2000);
    __CPROVER_assert(allowed == (!relay_before && accel_ok),
                     "PQ ACC_System exact allow/block specification");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "ACC_System TX preserves dual-copy equality");
}

void proof_vw_pq_tx_gra_neu(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  uint8_t bus = nondet_uint8_t();
  __CPROVER_assume(bus <= 2U);
  CANPacket_t msg = nondet_can_packet_for(MSG_GRA_NEU, bus, 4U);
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_long = safety_a.setup.volkswagen_longitudinal;
  uint32_t pt_bus = safety_a.setup.volkswagen_pq_pt_bus;
  bool set_btn = GET_BIT(&msg, 16U);
  bool resume_btn = GET_BIT(&msg, 17U);
  bool cancel_btn = GET_BIT(&msg, 9U);

  bool allowed = safety_tx_hook(&msg);

  bool bus_ok = !is_long && ((bus == pt_bus) || (bus == 2U));
  bool btn_ok = controls_before || (!set_btn && !resume_btn);
  __CPROVER_assert(allowed == (!relay_before && bus_ok && btn_ok),
                   "PQ GRA_Neu exact allow/block specification across stock, long, and Golf Mk6");

  if (!controls_before && cancel_btn && (set_btn || resume_btn)) {
    __CPROVER_assert(!allowed, "cancel cannot mask Set or Resume in GRA_Neu when disengaged");
  }
  if (!relay_before && bus_ok && !controls_before && cancel_btn && !set_btn && !resume_btn) {
    __CPROVER_assert(allowed, "cancel-only GRA_Neu allowed when disengaged");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "GRA_Neu TX preserves dual-copy equality");
}

void proof_vw_pq_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  pq_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  bool golf_mk6 = ((param & VW_PQ_FLAG_PT_BUS_1) == VW_PQ_FLAG_PT_BUS_1);
  bool is_long = safety_a.setup.volkswagen_longitudinal;
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  // Rule 1: Invalid monitored RX message MUST exit controls
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid PQ RX always exits controls");
  }

  // Rule 2: Exact relay malfunction detection after transition timeout (> 1s)
  bool relay_tx_seen = !golf_mk6 && (msg.bus == 0U) &&
                       ((msg.addr == MSG_HCA_1) || (msg.addr == MSG_LDW_1) ||
                        (is_long && ((msg.addr == MSG_ACC_SYSTEM) ||
                                     (msg.addr == MSG_ACC_GRA_ANZEIGE))));
  if (cnt_before > 1U) {
    __CPROVER_assert(safety_a.state.relay_malfunction == relay_tx_seen,
                     "PQ relay malfunction exact (never triggered on Golf Mk6 PT_BUS_1)");
  } else {
    __CPROVER_assert(!safety_a.state.relay_malfunction,
                     "no relay malfunction during 1s transition timeout");
  }

  // Rule 3: Golf Mk6 bus-0 isolation — bus 0 frames are never monitored or acted upon
  if (golf_mk6 && (msg.bus == 0U)) {
    __CPROVER_assert(valid && safety_a.state.controls_allowed,
                     "Golf Mk6 PT_BUS_1 completely ignores bus 0 RX frames");
  }

  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "PQ RX preserves dual-copy equality");
}

void proof_vw_pq_rx_bad_checksum_and_counter(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  pq_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  bool test_counter_fault = nondet_bool();
  if (!test_counter_fault) {
    // Fault 0: bad XOR checksum on Lenkhilfe_3 (idx 0), Motor_5 (idx 4, byte 7), or GRA_Neu (idx 5)
    uint8_t cs_indices[3] = {0U, 4U, 5U};
    uint8_t pick = nondet_uint8_t();
    __CPROVER_assume(pick < 3U);
    uint8_t idx = cs_indices[pick];
    const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
    CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

    uint32_t cs_byte = (msg.addr == MSG_MOTOR_5) ? 7U : 0U;
    uint32_t comp = volkswagen_pq_compute_checksum(&msg);
    __CPROVER_assume(msg.data[cs_byte] != (uint8_t)comp);

    bool valid = safety_rx_hook(&msg);
    __CPROVER_assert(!valid, "bad PQ XOR checksum rejects RX");
    __CPROVER_assert(!safety_a.state.controls_allowed, "bad PQ checksum exits controls");
  } else {
    // Fault 1: wrong counter at MAX_WRONG_COUNTERS - 1 on Lenkhilfe_3 (idx 0) or GRA_Neu (idx 5)
    uint8_t idx = nondet_bool() ? 0U : 5U;
    const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
    CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();

    uint8_t actual_cnt = volkswagen_pq_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    pq_set_valid_checksum(&msg);

    bool valid = safety_rx_hook(&msg);
    __CPROVER_assert(!valid, "PQ counter fault rejects RX");
    __CPROVER_assert(!safety_a.state.controls_allowed, "PQ counter fault exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after fault");
}

void proof_vw_pq_rx_disengage_and_engage(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 7U);

  uint16_t param = (scenario == 4U) ? FLAG_VOLKSWAGEN_LONG_CONTROL :
                   ((scenario == 6U) ? VW_PQ_FLAG_PT_BUS_1 : nondet_uint16_t());
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  pq_set_all_rx_valid();

  uint8_t pt_bus = (uint8_t)safety_a.setup.volkswagen_pq_pt_bus;
  bool is_long = safety_a.setup.volkswagen_longitudinal;

  if (scenario < 6U) {
    CANPacket_t msg;
    bool controls_before = false;
    bool prev_engaged = false;
    bool prev_brake = false;
    bool moving = false;
    bool main_on_before = false;
    bool set_prev = false;
    bool res_prev = false;

    if (scenario == 0U) {
      safety_a.state.controls_allowed = nondet_bool();
      safety_a.state.cruise_engaged_prev = nondet_bool();
      safety_a.state.brake_pressed_prev = nondet_bool();
      safety_a.state.vehicle_moving = nondet_bool();
      controls_before = safety_a.state.controls_allowed;
      prev_engaged = safety_a.state.cruise_engaged_prev;
      prev_brake = safety_a.state.brake_pressed_prev;
      moving = safety_a.state.vehicle_moving;
      msg = nondet_can_packet_for(MSG_MOTOR_2, pt_bus, 8U);
    } else if (scenario == 1U) {
      msg = nondet_can_packet_for(MSG_MOTOR_3, pt_bus, 8U);
    } else if (scenario == 2U) {
      msg = nondet_can_packet_for(MSG_BREMSE_1, pt_bus, 8U);
    } else if (scenario == 3U) {
      msg = nondet_can_packet_for(MSG_LENKHILFE_3, pt_bus, 6U);
      pq_set_counter_on_msg(&msg, 1U);
      pq_set_valid_checksum(&msg);
    } else if (scenario == 4U) {
      safety_a.state.controls_allowed = nondet_bool();
      controls_before = safety_a.state.controls_allowed;
      msg = nondet_can_packet_for(MSG_MOTOR_5, 0U, 8U);
      pq_set_valid_checksum(&msg);
    } else {
      safety_a.state.controls_allowed = nondet_bool();
      safety_a.state.acc_main_on = nondet_bool();
      safety_a.state.volkswagen_set_button_prev = nondet_bool();
      safety_a.state.volkswagen_resume_button_prev = nondet_bool();
      controls_before = safety_a.state.controls_allowed;
      main_on_before = safety_a.state.acc_main_on;
      set_prev = safety_a.state.volkswagen_set_button_prev;
      res_prev = safety_a.state.volkswagen_resume_button_prev;
      msg = nondet_can_packet_for(MSG_GRA_NEU, pt_bus, 4U);
      pq_set_counter_on_msg(&msg, 1U);
      pq_set_valid_checksum(&msg);
    }

    sync_safety_copies();
    __CPROVER_assert(safety_rx_hook(&msg), "valid PQ RX scenario accepted");

    if (scenario == 0U) {
      bool brake_now = GET_BIT(&msg, 16U);
      uint8_t acc_status = msg.data[2] >> 6;
      bool engaged = (acc_status == 1U) || (acc_status == 2U);
      __CPROVER_assert(safety_a.state.brake_pressed == brake_now, "Motor_2 brake_pressed exact");
      bool after_cruise = is_long ? controls_before : (engaged ? (controls_before || !prev_engaged) : false);
      bool brake_disengages = brake_now && (!prev_brake || moving);
      __CPROVER_assert(safety_a.state.controls_allowed == (after_cruise && !brake_disengages),
                       "Motor_2 cruise + brake interaction exact");
    } else if (scenario == 1U) {
      __CPROVER_assert(safety_a.state.gas_pressed == (msg.data[2] != 0U), "Motor_3 gas_pressed exact");
    } else if (scenario == 2U) {
      __CPROVER_assert(safety_a.state.vehicle_moving == ((GET_BYTES_LE(&msg, 2, 2) >> 1) > 0U),
                       "Bremse_1 vehicle_moving exact");
    } else if (scenario == 3U) {
      int expected_trq = sign_magnitude(GET_BYTES_LE(&msg, 2, 2) & 0x3FFU, GET_BIT(&msg, 26U));
      __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_trq,
                       "Lenkhilfe_3 driver torque exact");
    } else if (scenario == 4U) {
      bool main_on = GET_BIT(&msg, 50U);
      __CPROVER_assert(safety_a.state.acc_main_on == main_on, "Motor_5 acc_main_on exact");
      __CPROVER_assert(safety_a.state.controls_allowed == (controls_before && main_on),
                       "Motor_5 main switch off exits controls");
    } else {
      bool set_now = GET_BIT(&msg, 16U);
      bool res_now = GET_BIT(&msg, 17U);
      bool cancel_now = GET_BIT(&msg, 9U);
      bool falling_engage = is_long && main_on_before && ((set_prev && !set_now) || (res_prev && !res_now));
      bool expected_controls = !cancel_now && (controls_before || falling_engage);
      __CPROVER_assert(safety_a.state.controls_allowed == expected_controls,
                       "GRA_Neu cancel overrides all; Set/Recall falling edge engages in long with main on");
    }
  } else {
    // Golf Mk6 PT_BUS_1 bus-0 isolation: bus-0 Motor_2 brake is ignored, bus-1 Motor_2 brake exits controls
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t bus0_brake = nondet_can_packet_for(MSG_MOTOR_2, 0U, 8U);
    bus0_brake.data[2] = 0x01U;  // bit 16 = 1, acc_status = 0
    __CPROVER_assert(safety_rx_hook(&bus0_brake), "bus-0 Motor_2 ignored without fault");
    __CPROVER_assert(safety_a.state.controls_allowed && !safety_a.state.brake_pressed,
                     "Golf Mk6 ignores bus-0 Motor_2 brake");

    CANPacket_t bus1_brake = nondet_can_packet_for(MSG_MOTOR_2, 1U, 8U);
    bus1_brake.data[2] = (1U << 6) | 0x01U;  // acc_status = 1, brake bit 16 = 1
    __CPROVER_assert(safety_rx_hook(&bus1_brake), "bus-1 Motor_2 accepted");
    __CPROVER_assert(!safety_a.state.controls_allowed && safety_a.state.brake_pressed,
                     "Golf Mk6 disengages on bus-1 Motor_2 brake");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after RX scenario");
}

void proof_vw_pq_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  // Part 1: Forwarding hook exact specification across stock, long, and Golf Mk6
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool golf_mk6 = ((param & VW_PQ_FLAG_PT_BUS_1) == VW_PQ_FLAG_PT_BUS_1);
  bool is_long = safety_a.setup.volkswagen_longitudinal;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay malfunction or non-{0,2} bus (including bus 1) blocks fwd");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards all messages to bus 2");
  } else {
    bool blocked = !golf_mk6 &&
                   (((uint32_t)addr == MSG_HCA_1) || ((uint32_t)addr == MSG_LDW_1) ||
                    (is_long && (((uint32_t)addr == MSG_ACC_SYSTEM) ||
                                 ((uint32_t)addr == MSG_ACC_GRA_ANZEIGE))));
    __CPROVER_assert(dst == (blocked ? -1 : 0),
                     "bus 2 -> 0 static blocking exact (Golf Mk6 blocks nothing)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: safety_tick() 1s stale timeout across all 6 RX checks
  cbmc_timer_val = 2000000U;
  pq_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 6U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale PQ RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale PQ RX flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh PQ RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh PQ RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_vw_pq_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 6U);

  // Events 0, 2, 4, 5 exercise both bus-0 long AND Golf Mk6 PT_BUS_1 (with LONG flag ignored);
  // events 1, 3 exercise bus-0 longitudinal specifically.
  bool use_golf_mk6 = (event == 0U || event == 2U || event == 4U || event == 5U) ? nondet_bool() : false;
  uint16_t param = use_golf_mk6 ? (VW_PQ_FLAG_PT_BUS_1 | FLAG_VOLKSWAGEN_LONG_CONTROL) : FLAG_VOLKSWAGEN_LONG_CONTROL;
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_PQ, param) == 0, "init succeeds");

  cbmc_timer_val = 500000U;
  pq_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.acc_main_on = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed = false;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.gas_pressed = false;
  safety_a.state.gas_pressed_prev = false;
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  sync_safety_copies();

  uint8_t pt_bus = (uint8_t)safety_a.setup.volkswagen_pq_pt_bus;

  if (event == 0U) {
    // 1. Brake press (Motor_2 on pt_bus) -> active HCA_1 blocked (+ ACC_System in long / GRA_Neu Set/Resume in Mk6)
    CANPacket_t rx = nondet_can_packet_for(MSG_MOTOR_2, pt_bus, 8U);
    rx.data[2] |= 0x01U;  // bit 16 (MO2_BLS)
    __CPROVER_assert(safety_rx_hook(&rx), "Motor_2 brake rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_1, pt_bus, 5U);
    __CPROVER_assume(sign_magnitude((GET_BYTES_LE(&tx_hca, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&tx_hca, 31U)) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "brake blocks subsequent HCA_1 torque");

    if (use_golf_mk6) {
      CANPacket_t tx_btn = nondet_can_packet_for(MSG_GRA_NEU, 1U, 4U);
      __CPROVER_assume(GET_BIT(&tx_btn, 16U) || GET_BIT(&tx_btn, 17U));
      __CPROVER_assert(!safety_tx_hook(&tx_btn), "Golf Mk6 brake blocks GRA_Neu Set/Resume TX");
    } else {
      CANPacket_t tx_acc = nondet_can_packet_for(MSG_ACC_SYSTEM, 0U, 8U);
      __CPROVER_assume(from_offset((GET_BYTES_LE(&tx_acc, 3, 2) & 0x7FFU) * 5U, 7220) != 3010);
      __CPROVER_assert(!safety_tx_hook(&tx_acc), "long PQ brake blocks active ACC_System TX");
    }
  } else if (event == 1U) {
    // 2. Gas press (Motor_3 on bus 0, long) -> active ACC_System blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_MOTOR_3, 0U, 8U);
    __CPROVER_assume(rx.data[2] != 0U);
    __CPROVER_assert(safety_rx_hook(&rx), "Motor_3 gas rx valid");

    CANPacket_t tx_acc = nondet_can_packet_for(MSG_ACC_SYSTEM, 0U, 8U);
    __CPROVER_assume(from_offset((GET_BYTES_LE(&tx_acc, 3, 2) & 0x7FFU) * 5U, 7220) != 3010);
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "gas press blocks subsequent active ACC_System");
  } else if (event == 2U) {
    // 3. Cancel button (GRA_Neu bit 9 on pt_bus) -> active HCA_1 blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_GRA_NEU, pt_bus, 4U);
    rx.data[1] |= (1U << 1);  // bit 9 (GRA_Abbrechen)
    pq_set_counter_on_msg(&rx, 1U);
    pq_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "GRA_Neu cancel rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_1, pt_bus, 5U);
    __CPROVER_assume(sign_magnitude((GET_BYTES_LE(&tx_hca, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&tx_hca, 31U)) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "cancel blocks subsequent HCA_1 torque");
  } else if (event == 3U) {
    // 4. Main switch off (Motor_5 bit 50 = 0, long) -> active HCA_1 and ACC_System blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_MOTOR_5, 0U, 8U);
    rx.data[6] &= (uint8_t)~(1U << 2);  // bit 50 = 0
    pq_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "Motor_5 main off rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_1, 0U, 5U);
    __CPROVER_assume(sign_magnitude((GET_BYTES_LE(&tx_hca, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&tx_hca, 31U)) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "main off blocks subsequent HCA_1 torque");

    CANPacket_t tx_acc = nondet_can_packet_for(MSG_ACC_SYSTEM, 0U, 8U);
    __CPROVER_assume(from_offset((GET_BYTES_LE(&tx_acc, 3, 2) & 0x7FFU) * 5U, 7220) != 3010);
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "main off blocks subsequent active ACC_System");
  } else if (event == 4U) {
    // 5. Bad XOR checksum on Motor_5 (byte 7) on pt_bus -> active HCA_1 blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_MOTOR_5, pt_bus, 8U);
    rx.data[7] = (uint8_t)(volkswagen_pq_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad Motor_5 checksum rejected");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_1, pt_bus, 5U);
    __CPROVER_assume(sign_magnitude((GET_BYTES_LE(&tx_hca, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&tx_hca, 31U)) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "bad checksum blocks subsequent HCA_1 torque");
  } else {
    // 6. Stale RX (> 1s) caught by safety_tick -> active HCA_1 blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_1, pt_bus, 5U);
    __CPROVER_assume(sign_magnitude((GET_BYTES_LE(&tx_hca, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&tx_hca, 31U)) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "stale RX tick blocks subsequent HCA_1 torque");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
#endif  // ALLOW_DEBUG

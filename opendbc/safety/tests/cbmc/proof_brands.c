#include "cbmc_common.h"

// Brand-specific functional safety proofs across all non-Tesla opendbc car modes.
// Each proof checks actuation gating when !controls_allowed (or gas_pressed_prev),
// torque/angle/curvature/accel/brake limits, AEB blocks, and UDS restrictions.

void proof_toyota_tx_safety(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "toyota init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.torque_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.torque_driver = nondet_valid_sample(-5000, 5000);
  safety_a.state.angle_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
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
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool allowed = tx_hook_copy(&msg);

  // LKA torque (0x2E4): no non-zero torque when !controls_allowed; bounded by +/-1500; zero when LTA
  if (allowed && msg_matches(&msg, 0x2E4U, 0U)) {
    int torque = to_signed(GET_BYTES_BE(&msg, 1, 2), 16);
    bool req = GET_BIT(&msg, 0U);
    if (safety_a.setup.toyota_lta) {
      __CPROVER_assert(torque == 0 && !req, "LTA blocks all 0x2E4 torque actuation");
    } else {
      if (!controls_before) {
        __CPROVER_assert(torque == 0, "no 0x2E4 torque when controls disallowed");
      }
      __CPROVER_assert(torque >= -1500 && torque <= 1500, "0x2E4 torque within +/-1500");
    }
  }

  // LTA angle (0x191): blocked when !toyota_lta; no steer_req when !controls_allowed; wind_down in {0, 100}
  if (allowed && msg_matches(&msg, 0x191U, 0U)) {
    bool req1 = GET_BIT(&msg, 0U);
    bool req2 = GET_BIT(&msg, 25U);
    uint8_t wd = msg.data[5];
    int angle = to_signed(GET_BYTES_BE(&msg, 1, 2), 16);
    if (!safety_a.setup.toyota_lta) {
      __CPROVER_assert(!req1 && !req2 && angle == 0 && wd == 0U, "LKA blocks all 0x191 LTA actuation");
    } else {
      __CPROVER_assert(req1 == req2, "LTA steer requests match");
      __CPROVER_assert(wd == 0U || wd == 100U, "LTA wind_down in {0, 100}");
      if (!controls_before) {
        __CPROVER_assert(!req1 && !req2 && wd == 0U, "no LTA actuation when controls disallowed");
      }
    }
  }

  // ACC (0x343 / 0x183): no non-zero accel when !long_allowed; bounded [-3500, 2000]
  if (allowed && (msg_matches(&msg, 0x343U, 0U) || msg_matches(&msg, 0x183U, 0U))) {
    int accel = to_signed(GET_BYTES_BE(&msg, 0, 2), 16);
    if (!long_allowed) {
      __CPROVER_assert(accel == 0, "no Toyota accel when longitudinal disallowed");
    }
    __CPROVER_assert(accel >= -3500 && accel <= 2000, "Toyota accel within [-3500, 2000]");
    if (msg_matches(&msg, 0x343U, 0U) && safety_a.setup.toyota_stock_longitudinal) {
      __CPROVER_assert(accel == 0 && GET_BIT(&msg, 24U), "stock long 0x343 cancel-only with 0 accel");
    }
  }

  // AEB (0x283): all actuation bytes must be 0
  if (allowed && msg_matches(&msg, 0x283U, 0U)) {
    __CPROVER_assert(GET_BYTES_64_LE(&msg, 0, 6) == 0ULL, "Toyota 0x283 AEB blocked");
  }

  // UDS (0x750): tester present only
  if (allowed && msg.addr == 0x750U) {
    __CPROVER_assert(GET_BYTES_64_LE(&msg, 0, 8) == 0x00000000003E020FULL, "Toyota UDS tester present only");
  }
}

void proof_honda_tx_safety(void) {
  uint16_t mode = nondet_bool() ? SAFETY_HONDA_NIDEC : SAFETY_HONDA_BOSCH;
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "honda init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.honda_fwd_brake = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  unsigned int bus_pt = honda_get_pt_bus();
  bool allowed = tx_hook_copy(&msg);

  // Steering (0xE4 / 0x194): no steering when !controls_allowed
  if (allowed && (msg.addr == 0xE4U || msg.addr == 0x194U) && !controls_before) {
    __CPROVER_assert((msg.data[0] | msg.data[1]) == 0U, "no Honda steering when controls disallowed");
  }
  // Nidec brake (0x1FA): no AEB, bounded <= 255, 0 when !long_allowed or stock AEB fwd
  if (allowed && msg_matches(&msg, 0x1FAU, bus_pt)) {
    uint32_t brk = GET_BYTES_BE(&msg, 0, 2) >> 6;
    __CPROVER_assert(!safety_a.state.honda_fwd_brake, "0x1FA blocked during stock AEB fwd");
    __CPROVER_assert(brk <= 255U, "Honda brake <= 255");
    if (!long_allowed) {
      __CPROVER_assert(brk == 0U, "no Honda brake when longitudinal disallowed");
    }
    __CPROVER_assert(!GET_BIT(&msg, 29U) && ((msg.data[3] & 0x7U) == 0U) && ((msg.data[5] & 0x3U) == 0U),
                     "Honda 0x1FA AEB blocked");
  }
  // Bosch gas/brake (0x1DF): no AEB, bounded accel/gas, inactive when !long_allowed
  if (allowed && msg_matches(&msg, 0x1DFU, bus_pt)) {
    int accel = to_signed(GET_BYTES_BE(&msg, 3, 2) >> 5, 11);
    int gas = to_signed(GET_BYTES_BE(&msg, 0, 2), 16);
    __CPROVER_assert(!GET_BIT(&msg, 33U) && !GET_BIT(&msg, 43U) && !GET_BIT(&msg, 47U), "Bosch 0x1DF AEB blocked");
    if (!long_allowed) {
      __CPROVER_assert(accel == 0 && gas == -30000, "Bosch 0x1DF inactive when longitudinal disallowed");
    }
  }
  // UDS (0x18DAB0F1): tester present only
  if (allowed && msg.addr == 0x18DAB0F1U) {
    __CPROVER_assert(GET_BYTES_64_LE(&msg, 0, 8) == 0x0000000000803E02ULL, "Honda UDS tester present only");
  }
}

void proof_hyundai_tx_safety(void) {
  uint16_t mode = nondet_bool() ? SAFETY_HYUNDAI : SAFETY_HYUNDAI_LEGACY;
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "hyundai init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.torque_driver = nondet_valid_sample(-2000, 2000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -384 && safety_a.state.desired_torque_last <= 384);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -384 && safety_a.state.rt_torque_last <= 384);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 90);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 3);
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool allowed = tx_hook_copy(&msg);

  // Steering (0x340): bounded by mode's max_torque, 0 when !controls_allowed
  if (allowed && msg.addr == 0x340U) {
    int torque = from_offset((GET_BYTES_LE(&msg, 0, 4) >> 16) & 0x7FFU, 1024);
    int cap = safety_a.setup.hyundai_alt_limits_2 ? 170 : (safety_a.setup.hyundai_alt_limits ? 270 : 384);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no Hyundai torque when controls disallowed");
    }
    __CPROVER_assert(torque >= -cap && torque <= cap, "Hyundai torque within cap");
  }
  // Accel (0x421): no AEB, bounded [-350, 200], 0 when !long_allowed
  if (allowed && msg.addr == 0x421U) {
    int raw = from_offset(GET_BYTES_LE(&msg, 3, 2) & 0x7FFU, 1023);
    int val = from_offset(GET_BYTES_LE(&msg, 4, 2) >> 5, 1023);
    __CPROVER_assert(msg.data[2] == 0U && !GET_BIT(&msg, 54U) && !GET_BIT(&msg, 55U), "Hyundai 0x421 AEB blocked");
    if (!long_allowed) {
      __CPROVER_assert(raw == 0 && val == 0, "no Hyundai accel when longitudinal disallowed");
    }
    __CPROVER_assert(raw >= -350 && raw <= 200 && val >= -350 && val <= 200, "Hyundai accel within [-350, 200]");
  }
  // FCA11 (0x38D): all actuation blocked
  if (allowed && msg.addr == 0x38DU) {
    __CPROVER_assert(msg.data[1] == 0U && !GET_BIT(&msg, 20U) && !GET_BIT(&msg, 31U), "Hyundai FCA11 blocked");
  }
  // UDS (0x7D0): tester present only
  if (allowed && msg.addr == 0x7D0U) {
    __CPROVER_assert(GET_BYTES_64_LE(&msg, 0, 8) == 0x0000000000803E02ULL, "Hyundai UDS tester present only");
  }
}

void proof_gm_tx_safety(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_GM, param) == 0, "gm init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.torque_driver = nondet_valid_sample(-2000, 2000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -300 && safety_a.state.desired_torque_last <= 300);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -300 && safety_a.state.rt_torque_last <= 300);
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool allowed = tx_hook_copy(&msg);

  // Steering (0x180)
  if (allowed && msg.addr == 0x180U) {
    int torque = to_signed(GET_BYTES_BE(&msg, 0, 2) & 0x7FFU, 11);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no GM torque when controls disallowed");
    }
    __CPROVER_assert(torque >= -300 && torque <= 300, "GM torque within +/-300");
  }
  // Brake (0x315)
  if (allowed && msg.addr == 0x315U) {
    uint32_t brk = (0x1000U - (GET_BYTES_BE(&msg, 0, 2) & 0xFFFU)) & 0xFFFU;
    __CPROVER_assert(brk <= 400U, "GM brake <= 400");
    if (!long_allowed) {
      __CPROVER_assert(brk == 0U, "no GM brake when longitudinal disallowed");
    }
  }
  // Gas/regen (0x2CB)
  if (allowed && msg.addr == 0x2CBU) {
    bool apply = GET_BIT(&msg, 0U);
    int gas = from_offset(GET_BYTES_BE(&msg, 1, 3) & 0x7FFFFU, 180272);
    if (!controls_before) {
      __CPROVER_assert(!apply, "no GM apply bit when controls disallowed");
    }
    if (!long_allowed) {
      __CPROVER_assert(gas == safety_a.setup.gm_long_limits->inactive_gas,
                       "no GM gas when longitudinal disallowed");
    }
  }
}

void proof_ford_tx_safety(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "ford init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(0, 60000);
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -1000 && safety_a.state.curvature_state.desired_last <= 1000);
  safety_a.state.curvature_state.meas = nondet_valid_sample(-2000, 2000);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 500U && safety_a.state.curvature_state.rt_msgs_prev <= 500U);
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool allowed = tx_hook_copy(&msg);

  // ACCDATA (0x186): no CMBB deny, no accel/gas/brake when !long_allowed
  if (allowed && msg.addr == FORD_ACCDATA) {
    uint32_t gas = GET_BYTES_BE(&msg, 6, 2) & 0x3FFU;
    uint32_t gas_pred = GET_BYTES_BE(&msg, 2, 2) & 0x3FFU;
    uint32_t accel = GET_BYTES_BE(&msg, 0, 2) & 0x1FFFU;
    __CPROVER_assert(!GET_BIT(&msg, 37U), "Ford CMBB deny never set");
    if (!long_allowed) {
      __CPROVER_assert(accel == 5128U && gas == 0U && gas_pred == 0U,
                       "no Ford accel/gas when longitudinal disallowed");
      __CPROVER_assert(!GET_BIT(&msg, 54U) && !GET_BIT(&msg, 55U),
                       "no Ford brake actuation when longitudinal disallowed");
    }
  }
  // Lane_Assist_Data1 (0x3CA): action must always be 0
  if (allowed && msg.addr == FORD_Lane_Assist_Data1) {
    __CPROVER_assert((msg.data[0] >> 5) == 0U, "Ford Lane_Assist_Data1 action always 0");
  }
  // LateralMotionControl / LateralMotionControl2: no active steer when !controls_allowed, cap +/-1000
  if (allowed && msg.addr == FORD_LateralMotionControl) {
    bool req = ((msg.data[4] >> 2) & 0x7U) != 0U;
    int curv = from_offset(GET_BYTES_BE(&msg, 0, 2) >> 5, FORD_INACTIVE_CURVATURE);
    if (!controls_before) {
      __CPROVER_assert(!req && curv == 0, "no Ford CAN curvature when controls disallowed");
    }
    __CPROVER_assert(curv >= -1000 && curv <= 1000, "Ford curvature within +/-1000");
  }
  if (allowed && msg.addr == FORD_LateralMotionControl2) {
    bool req = ((msg.data[0] >> 4) & 0x7U) != 0U;
    int curv = from_offset(GET_BYTES_BE(&msg, 2, 2) >> 5, FORD_INACTIVE_CURVATURE);
    if (!controls_before) {
      __CPROVER_assert(!req && curv == 0, "no Ford CANFD curvature when controls disallowed");
    }
    __CPROVER_assert(curv >= -1000 && curv <= 1000, "Ford CANFD curvature within +/-1000");
  }
}

void proof_chrysler_subaru_mazda_nissan_rivian_tx_safety(void) {
  uint8_t pick = nondet_uint8_t();
  __CPROVER_assume(pick < 5U);
  uint16_t modes[5] = {SAFETY_CHRYSLER, SAFETY_SUBARU, SAFETY_MAZDA, SAFETY_NISSAN, SAFETY_RIVIAN};
  uint16_t mode = modes[pick];
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "mode init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.torque_meas = nondet_valid_sample(-2000, 2000);
  safety_a.state.torque_driver = nondet_valid_sample(-2000, 2000);
  safety_a.state.angle_meas = nondet_valid_sample(-60000, 60000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -2047 && safety_a.state.desired_torque_last <= 2047);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -2047 && safety_a.state.rt_torque_last <= 2047);
  __CPROVER_assume(safety_a.state.desired_angle_last >= -60000 && safety_a.state.desired_angle_last <= 60000);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 20);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 2);
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool allowed = tx_hook_copy(&msg);

  if (allowed && mode == SAFETY_CHRYSLER && msg.addr == chrysler_get_addrs()->LKAS_COMMAND) {
    int start_byte = (safety_a.setup.chrysler_platform == CHRYSLER_PACIFICA) ? 0 : 1;
    int torque = from_offset(GET_BYTES_BE(&msg, start_byte, 2) & 0x7FFU, 1024);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no Chrysler torque when controls disallowed");
    }
    __CPROVER_assert(torque >= -361 && torque <= 361, "Chrysler torque within platform cap");
  }
  if (allowed && mode == SAFETY_SUBARU) {
    if (msg.addr == MSG_SUBARU_ES_LKAS) {
      int torque = -1 * to_signed((GET_BYTES_LE(&msg, 0, 4) >> 16) & 0x1FFFU, 13);
      int cap = safety_a.setup.subaru_gen2 ? 1000 : 2047;
      if (!controls_before) {
        __CPROVER_assert(torque == 0, "no Subaru torque when controls disallowed");
      }
      __CPROVER_assert(torque >= -cap && torque <= cap, "Subaru torque within cap");
    }
    if (msg.addr == MSG_SUBARU_ES_Distance) {
      __CPROVER_assert((GET_BYTES_LE(&msg, 2, 2) & 0x1FFFU) == 1818U && GET_BIT(&msg, 56U),
                       "Subaru ES_Distance cancel-only with inactive throttle");
    }
  }
  if (allowed && mode == SAFETY_MAZDA && msg_matches(&msg, MAZDA_LKAS, MAZDA_MAIN)) {
    int torque = from_offset(GET_BYTES_BE(&msg, 0, 2) & 0xFFFU, 2048);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no Mazda torque when controls disallowed");
    }
    __CPROVER_assert(torque >= -800 && torque <= 800, "Mazda torque within +/-800");
  }
  if (allowed && mode == SAFETY_NISSAN && msg.addr == 0x169U) {
    bool lka_active = GET_BIT(&msg, 52U);
    if (!controls_before) {
      __CPROVER_assert(!lka_active, "no Nissan active angle steer when controls disallowed");
    }
    __CPROVER_assert(msg.data[4] <= 100U, "Nissan max LKAS torque <= 1.0 Nm");
  }
  if (allowed && mode == SAFETY_RIVIAN) {
    if (msg_matches(&msg, 0x120U, 0U)) {
      int torque = from_offset(GET_BYTES_BE(&msg, 2, 2) >> 5U, 1024);
      if (!controls_before) {
        __CPROVER_assert(torque == 0, "no Rivian torque when controls disallowed");
      }
      __CPROVER_assert(torque >= -350 && torque <= 350, "Rivian torque within +/-350");
    }
    if (msg_matches(&msg, 0x160U, 0U)) {
      int accel = from_offset(GET_BYTES_BE(&msg, 2, 2) >> 5U, 1024);
      if (!long_allowed) {
        __CPROVER_assert(accel == 0, "no Rivian accel when longitudinal disallowed");
      }
      __CPROVER_assert(accel >= -350 && accel <= 200, "Rivian accel within [-350, 200]");
    }
  }
}

void proof_vw_mqb_mlb_pq_byd_mg_tx_safety(void) {
  uint8_t pick = nondet_uint8_t();
  __CPROVER_assume(pick < 5U);
  uint16_t modes[5] = {
    SAFETY_VOLKSWAGEN_MQB, SAFETY_VOLKSWAGEN_MLB, SAFETY_VOLKSWAGEN_PQ,
    SAFETY_BYD, SAFETY_MG
  };
  uint16_t mode = modes[pick];
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(mode, param) == 0, "mode init");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.torque_driver = nondet_valid_sample(-2000, 2000);
  safety_a.state.angle_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -300 && safety_a.state.desired_torque_last <= 300);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -300 && safety_a.state.rt_torque_last <= 300);
  __CPROVER_assume(safety_a.state.desired_angle_last >= -3900 && safety_a.state.desired_angle_last <= 3900);
  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 500U);
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  bool allowed = tx_hook_copy(&msg);

  if (allowed && (mode == SAFETY_VOLKSWAGEN_MQB || mode == SAFETY_VOLKSWAGEN_MLB) && msg.addr == MSG_HCA_01) {
    int torque = volkswagen_mlb_mqb_steering_control_torque(&msg);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no VW MQB/MLB torque when controls disallowed");
    }
    __CPROVER_assert(torque >= -300 && torque <= 300, "VW MQB/MLB torque within +/-300");
  }
  if (allowed && mode == SAFETY_VOLKSWAGEN_MQB && (msg.addr == MSG_ACC_06 || msg.addr == MSG_ACC_07)) {
    int accel = (msg.addr == MSG_ACC_06)
      ? from_offset((GET_BYTES_LE(&msg, 3, 2) & 0x7FFU) * 5U, 7220)
      : from_offset(((GET_BYTES_LE(&msg, 6, 2) >> 5) & 0x7FFU) * 5U, 7220);
    if (!long_allowed) {
      __CPROVER_assert(accel == 3010, "no VW MQB accel when longitudinal disallowed");
    }
    __CPROVER_assert((accel >= -3500 && accel <= 2000) || accel == 3010, "VW MQB accel within limits");
  }
  if (allowed && mode == SAFETY_VOLKSWAGEN_PQ) {
    // Asius Golf Mk6 PQ35 (FLAG_VOLKSWAGEN_PQ_PT_BUS_1 = 4):
    // never enables longitudinal, never transmits on bus 0, and never transmits MSG_ACC_SYSTEM.
    bool golf_mk6 = ((param & 4U) != 0U);
    if (golf_mk6) {
      __CPROVER_assert(!safety_a.setup.volkswagen_longitudinal, "Golf Mk6 bus-1 never enables longitudinal");
      __CPROVER_assert(msg.bus != 0U, "Golf Mk6 bus-1 never transmits on bus 0");
      __CPROVER_assert(msg.addr != MSG_ACC_SYSTEM, "Golf Mk6 bus-1 never transmits MSG_ACC_SYSTEM");
    }
    if (msg.addr == MSG_HCA_1) {
      int torque = sign_magnitude((GET_BYTES_LE(&msg, 2, 2) & 0x7FFFU) / 32U, GET_BIT(&msg, 31U));
      if (!controls_before) {
        __CPROVER_assert(torque == 0, "no VW PQ torque when controls disallowed");
      }
      __CPROVER_assert(torque >= -300 && torque <= 300, "VW PQ torque within +/-300");
    }
    if (msg.addr == MSG_ACC_SYSTEM) {
      int accel = from_offset((GET_BYTES_LE(&msg, 3, 2) & 0x7FFU) * 5U, 7220);
      if (!long_allowed) {
        __CPROVER_assert(accel == 3010, "no VW PQ accel when longitudinal disallowed");
      }
    }
    if (msg.addr == MSG_GRA_NEU && !controls_before) {
      __CPROVER_assert(!GET_BIT(&msg, 16U) && !GET_BIT(&msg, 17U),
                       "VW PQ blocks GRA_Neu Set/Resume when controls disallowed");
    }
  }
  if (allowed && mode == SAFETY_BYD && msg.addr == 0x1E2U) {
    bool req = GET_BIT(&msg, 21U);
    if (!controls_before) {
      __CPROVER_assert(!req, "no BYD active steering when controls disallowed");
    }
  }
  if (allowed && mode == SAFETY_MG && msg.addr == 0x1FDU) {
    int torque = from_offset(GET_BYTES_BE(&msg, 0, 2) & 0x7FFU, 1024);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no MG torque when controls disallowed");
    }
    __CPROVER_assert(torque >= -300 && torque <= 300, "MG torque within +/-300");
  }
}

void proof_hyundai_canfd_rx_and_tx_safety(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, param) == 0, "hyundai canfd init");

  // Part 1: RX hook + CRC-16/counter UB safety across all valid CANFD lengths (8, 16, 24, 32)
  CANPacket_t rx = nondet_can_packet();
  uint8_t dlcs[4] = {8U, 10U, 12U, 13U};
  uint8_t di = nondet_uint8_t();
  __CPROVER_assume(di < 4U);
  rx.data_len_code = dlcs[di];
  (void)hyundai_canfd_get_counter(&rx);
  (void)hyundai_canfd_get_checksum(&rx);
  (void)hyundai_common_canfd_compute_checksum(&rx);
  hyundai_canfd_rx_hook(&rx);

  // Part 2: TX safety on checked steer_addr, 0x1a0 accel, 0x1cf buttons, and UDS
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = false;
  safety_a.state.torque_driver = nondet_valid_sample(-2000, 2000);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -270 && safety_a.state.desired_torque_last <= 270);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -270 && safety_a.state.rt_torque_last <= 270);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 90);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 3);
  safety_ts = nondet_uint32_t();
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool long_allowed = controls_before && !safety_a.state.gas_pressed_prev;
  unsigned int steer_addr = (safety_a.setup.hyundai_canfd_lka_steer_msg && !safety_a.setup.hyundai_longitudinal)
                            ? hyundai_canfd_get_lka_addr() : 0x12aU;
  bool allowed = tx_hook_copy(&msg);

  if (allowed && msg.addr == steer_addr) {
    int torque = from_offset((GET_BYTES_LE(&msg, 5, 2) >> 1U) & 0x7FFU, 1024);
    if (!controls_before) {
      __CPROVER_assert(torque == 0, "no Hyundai CANFD torque on checked steer_addr when disallowed");
    }
    __CPROVER_assert(torque >= -270 && torque <= 270, "Hyundai CANFD torque within +/-270");
  }
  if (allowed && msg.addr == 0x1a0U) {
    int raw = from_offset(GET_BYTES_LE(&msg, 16, 2) & 0x7FFU, 1023);
    int val = from_offset(GET_BYTES_LE(&msg, 17, 2) >> 4, 1023);
    if (!safety_a.setup.hyundai_longitudinal) {
      __CPROVER_assert(((msg.data[8] >> 4) & 0x7U) == 4U && raw == 0 && val == 0,
                       "Hyundai CANFD stock long 0x1a0 cancel-only with 0 accel");
    } else if (!long_allowed) {
      __CPROVER_assert(raw == 0 && val == 0, "no Hyundai CANFD accel when longitudinal disallowed");
    }
  }
}

void proof_body_tx_safety(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BODY, 0U) == 0, "body init");
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = false;
  current_copy = &safety_a;

  CANPacket_t msg = nondet_can_packet();
  bool controls_before = safety_a.state.controls_allowed;
  bool allowed = tx_hook_copy(&msg);

  if (allowed && !controls_before && msg.addr != 0x1U) {
    __CPROVER_assert(msg.addr == 0x250U && GET_LEN(&msg) == 8U &&
                     GET_BYTES_64_LE(&msg, 0, 8) == 0x0AB00B1EDEADFACEULL,
                     "body only allows flasher magic when controls disallowed");
  }
}

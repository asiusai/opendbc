#include "cbmc_common.h"

// Regression proofs for the 6 safety bugs found by CBMC and fixed in opendbc/safety.

// 1. VW MEB (lateral.h):
// (a) A rejected HCA_03 frame must not poison steer_power_last while disengaged.
// (b) Disengaged wind-down frames must still obey max_curvature (and ISO/RT checks).
void proof_fix_vw_meb_disengaged_steering(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, 0U) == 0, "meb init");
  __CPROVER_assert(!safety_a.state.controls_allowed, "starts disengaged");
  __CPROVER_assert(safety_a.state.curvature_state.steer_power_last == 0, "starts with 0 steer power");

  // Two consecutive HCA_03 frames while controls_allowed remains false from cold start
  CANPacket_t f1 = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  CANPacket_t f2 = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  cbmc_timer_val = 0U;
  (void)safety_tx_hook(&f1);
  bool allowed2 = safety_tx_hook(&f2);

  if (allowed2) {
    bool steer_req2 = (((f2.data[1] >> 4) & 0x0FU) == 4U);
    int power2 = (int)f2.data[2];
    int curv2 = sign_magnitude(GET_BYTES_LE(&f2, 3, 2) & 0x7FFFU, !GET_BIT(&f2, 39U));
    __CPROVER_assert(!(steer_req2 && power2 > 0),
                     "VW MEB never allows active steering power from cold-start disengaged state");
    __CPROVER_assert(curv2 >= -29105 && curv2 <= 29105,
                     "VW MEB always enforces max_curvature");
  }

  // Even during legitimate wind-down (steer_power_last > 0), curvature cap holds
  safety_a.state.controls_allowed = false;
  safety_a.state.curvature_state.steer_power_last = 50;
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.vehicle_speed_2 = safety_a.state.vehicle_speed;
  sync_safety_copies();

  CANPacket_t wd = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  if (safety_tx_hook(&wd)) {
    int curv = sign_magnitude(GET_BYTES_LE(&wd, 3, 2) & 0x7FFFU, !GET_BIT(&wd, 39U));
    __CPROVER_assert(curv >= -29105 && curv <= 29105,
                     "VW MEB wind-down enforces max_curvature");
  }
}

// 2. PSA (modes/psa.h): any non-zero TORQUE_FACTOR is treated as active and blocked when disengaged.
void proof_fix_psa_torque_factor(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_PSA, 0U) == 0, "psa init");
  __CPROVER_assert(!safety_a.state.controls_allowed, "starts disengaged");

  CANPacket_t msg = nondet_can_packet_for(PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8U);
  if (safety_tx_hook(&msg)) {
    uint8_t torque_factor = msg.data[5] >> 1;
    __CPROVER_assert(torque_factor == 0U, "PSA blocks every non-zero TORQUE_FACTOR when disengaged");
  }
}

// 3. Hyundai CAN-FD LKA_STEER_MSG | LONG (modes/hyundai_canfd.h):
// LKAS (0x50) is gated on controls_allowed and max_torque (+/-270).
void proof_fix_hyundai_canfd_lka_long_0x50(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_HYUNDAI_CANFD, 16U | 4U) == 0, "hyundai canfd lka+long init");
  safety_a.state.controls_allowed = nondet_bool();
  sync_safety_copies();
  bool controls_before = safety_a.state.controls_allowed;

  CANPacket_t msg = nondet_can_packet_for(0x50U, 0U, 10U);
  if (safety_tx_hook(&msg)) {
    int desired_torque = from_offset((GET_BYTES_LE(&msg, 5, 2) >> 1U) & 0x7FFU, 1024);
    bool steer_req = GET_BIT(&msg, 52U);
    if (!controls_before) {
      __CPROVER_assert(desired_torque == 0 && !steer_req, "0x50 blocks torque/req when disengaged");
    }
    __CPROVER_assert(desired_torque >= -270 && desired_torque <= 270, "0x50 torque within +/-270");
  }
}

// 4. Toyota LTA | ALT_BRAKE (modes/toyota.h): 0x224 brake message is accepted and disengages controls.
void proof_fix_toyota_lta_alt_brake(void) {
  uint16_t param = (4U << 8) | (1U << 8) | 73U;  // LTA | ALT_BRAKE | eps_factor=73
  __CPROVER_assert(set_safety_hooks(SAFETY_TOYOTA, param) == 0, "toyota lta+alt_brake init");
  safety_a.state.controls_allowed = true;
  safety_a.state.brake_pressed_prev = false;
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x224U, 0U, 8U);
  msg.data[0] |= (1U << 5);
  __CPROVER_assert(safety_rx_hook(&msg), "Toyota LTA|ALT_BRAKE accepts 0x224 brake message");
  __CPROVER_assert(!safety_a.state.controls_allowed, "Toyota LTA|ALT_BRAKE disengages on 0x224 brake");
}

// 5. Chrysler CUSW (modes/chrysler_cusw.h): ACC_Cancel cannot mask ACC_Resume while disengaged.
void proof_fix_chrysler_cusw_cancel_resume(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_CHRYSLER_CUSW, 0U) == 0, "chrysler cusw init");
  __CPROVER_assert(!safety_a.state.controls_allowed, "starts disengaged");

  CANPacket_t msg = nondet_can_packet_for(0x2FAU, 0U, 3U);
  if (safety_tx_hook(&msg)) {
    __CPROVER_assert(!GET_BIT(&msg, 4U), "Chrysler CUSW blocks ACC_Resume when disengaged even with ACC_Cancel");
  }
}

// 6. Asius Tesla CAN ignition (ignition.h): VEHICLE_POWER_STATE_OFF clears stale drive gear and ignition_can.
void proof_fix_ignition_tesla_power_off(void) {
  ignition_can_reset();

  CANPacket_t p0 = nondet_can_packet_for(0x221U, 0U, 8U);
  CANPacket_t p1 = nondet_can_packet_for(0x221U, 0U, 8U);
  p0.data[6] = 0x00U;
  p1.data[6] = 0x10U;
  p1.data[0] = (uint8_t)(3U << 5U);  // DRIVE
  ignition_can_hook(&p0);
  ignition_can_hook(&p1);

  CANPacket_t d0 = nondet_can_packet_for(0x118U, 0U, 8U);
  CANPacket_t d1 = nondet_can_packet_for(0x118U, 0U, 8U);
  d0.data[1] = 0x00U;
  d1.data[1] = 0x01U;
  d1.data[2] = (uint8_t)(4U << 5U);  // DI_GEAR_D
  ignition_can_hook(&d0);
  ignition_can_hook(&d1);

  CANPacket_t p2 = nondet_can_packet_for(0x221U, 0U, 8U);
  p2.data[6] = 0x20U;
  p2.data[0] = 0x00U;  // VEHICLE_POWER_STATE_OFF
  ignition_can_hook(&p2);
  __CPROVER_assert(!wake_on_can && !ignition_can, "0x221(OFF) clears wake_on_can and ignition_can");

  CANPacket_t p3 = nondet_can_packet_for(0x221U, 0U, 8U);
  p3.data[6] = 0x30U;
  p3.data[0] = 0x00U;
  ignition_can_hook(&p3);
  __CPROVER_assert(!ignition_can, "subsequent 0x221(OFF) keeps ignition_can false");
}

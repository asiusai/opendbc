#include "cbmc_common.h"

void proof_ignition_no_ub(void) {
  ignition_can_reset();
  // Two arbitrary CAN packets of any addr, bus, dlc, and payload must never trigger UB
  CANPacket_t m1 = nondet_can_packet();
  CANPacket_t m2 = nondet_can_packet();
  ignition_can_hook(&m1);
  ignition_can_hook(&m2);
}

void proof_ignition_tesla_counter_protection(void) {
  ignition_can_reset();
  __CPROVER_assert(!ignition_can && ignition_can_cnt == 0U, "reset clears ignition state");

  // First 0x221 message on bus 0, len 8: must NEVER change ignition_can (no prior counter)
  CANPacket_t m1 = nondet_can_packet_for(0x221U, 0U, 8U);
  ignition_can_cnt = 42U;
  ignition_can_hook(&m1);
  __CPROVER_assert(!ignition_can, "first Tesla 0x221 never enables ignition");
  __CPROVER_assert(ignition_can_cnt == 42U, "first Tesla 0x221 does not reset counter");

  uint8_t c1 = m1.data[6] >> 4;

  // Second 0x221 message on bus 0, len 8
  CANPacket_t m2 = nondet_can_packet_for(0x221U, 0U, 8U);
  uint8_t c2 = m2.data[6] >> 4;
  uint8_t power_state = (m2.data[0] >> 5U) & 0x3U;
  bool valid_step = (c2 == ((c1 + 1U) % 16U));

  ignition_can_hook(&m2);

  if (valid_step) {
    __CPROVER_assert(ignition_can == (power_state == 3U), "valid counter updates Tesla ignition exact");
    __CPROVER_assert(wake_on_can == (power_state != 0U), "valid counter updates wake_on_can exact");
    __CPROVER_assert(ignition_can_cnt == 0U, "valid counter resets ignition_can_cnt");
    __CPROVER_assert(wake_on_can_cnt == 0U, "valid counter resets wake_on_can_cnt");
  } else {
    __CPROVER_assert(!ignition_can, "invalid counter never enables Tesla ignition");
    __CPROVER_assert(!wake_on_can, "invalid counter never enables wake_on_can");
    __CPROVER_assert(ignition_can_cnt == 42U, "invalid counter does not reset ignition_can_cnt");
  }
}

void proof_ignition_tesla_gear_and_park_offroad(void) {
  ignition_can_reset();

  // Without wake_on_can, 0x118 (shared with Chrysler/BMW) must NEVER set ignition_can
  CANPacket_t g0 = nondet_can_packet_for(0x118U, 0U, 8U);
  CANPacket_t g1 = nondet_can_packet_for(0x118U, 0U, 8U);
  g0.data[1] = 0U;
  g1.data[1] = 1U;
  ignition_can_hook(&g0);
  ignition_can_hook(&g1);
  __CPROVER_assert(!ignition_can, "0x118 ignored while wake_on_can is false");

  // Establish wake_on_can via two counter-stepped 0x221 frames with symbolic power_state != 0
  CANPacket_t p0 = nondet_can_packet_for(0x221U, 0U, 8U);
  CANPacket_t p1 = nondet_can_packet_for(0x221U, 0U, 8U);
  p0.data[6] = 0x00U;
  p1.data[6] = 0x10U;
  uint8_t pstate = nondet_uint8_t();
  __CPROVER_assume(pstate >= 1U && pstate <= 3U);
  p1.data[0] = (uint8_t)(pstate << 5U);
  ignition_can_hook(&p0);
  ignition_can_hook(&p1);
  __CPROVER_assert(wake_on_can, "non-OFF 0x221 sets wake_on_can");

  // Feed two counter-stepped 0x311 UI_warning frames (symbolic buckle & door)
  CANPacket_t u0 = nondet_can_packet_for(0x311U, 0U, 7U);
  CANPacket_t u1 = nondet_can_packet_for(0x311U, 0U, 7U);
  u0.data[1] = 0x00U;
  bool buckled = nondet_bool();
  bool door_open = nondet_bool();
  u1.data[1] = (uint8_t)(0x01U | (buckled ? (1U << 5U) : 0U));
  u1.data[3] = (uint8_t)(door_open ? (1U << 4U) : 0U);
  ignition_can_hook(&u0);
  ignition_can_hook(&u1);

  // Feed two counter-stepped 0x118 DI_systemStatus frames (symbolic gear 0..7)
  CANPacket_t d0 = nondet_can_packet_for(0x118U, 0U, 8U);
  CANPacket_t d1 = nondet_can_packet_for(0x118U, 0U, 8U);
  d0.data[1] = 0x00U;
  d1.data[1] = 0x01U;
  uint8_t gear = nondet_uint8_t();
  __CPROVER_assume(gear <= 7U);
  d1.data[2] = (uint8_t)(gear << 5U);
  ignition_can_hook(&d0);
  ignition_can_hook(&d1);

  bool driving_gear = (gear >= 2U) && (gear <= 4U);  // R, N, D
  bool left_in_park = (gear == 1U) && (!buckled || door_open);
  bool power_drive = (pstate == 3U);
  __CPROVER_assert(ignition_can == (driving_gear || (power_drive && !left_in_park)),
                   "Tesla gear/park/door ignition formula exact");
}

void proof_ignition_rivian_vw_psa_counter_protection(void) {
  // Verify that no counter-protected message can enable ignition on its first frame
  ignition_can_reset();

  uint8_t which = nondet_uint8_t();
  __CPROVER_assume(which < 4U);
  CANPacket_t m1;
  if (which == 0U) {
    m1 = nondet_can_packet_for(0x152U, 0U, 8U);  // Rivian
  } else if (which == 1U) {
    m1 = nondet_can_packet_for(0x3C0U, 0U, 4U);  // VW MEB
  } else if (which == 2U) {
    m1 = nondet_can_packet_for(0x432U, 0U, 8U);  // PSA bus 0
  } else {
    m1 = nondet_can_packet_for(0x432U, 2U, 8U);  // PSA bus 2
  }

  ignition_can_hook(&m1);
  __CPROVER_assert(!ignition_can, "first frame of counter-protected ignition msg never enables ignition");
}

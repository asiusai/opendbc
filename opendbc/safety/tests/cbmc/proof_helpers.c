#include "opendbc/safety/tests/cbmc/cbmc_common.h"

void proof_min_max_clamp(void) {
  int a = nondet_int();
  int b = nondet_int();
  int x = nondet_int();
  uint8_t ua = nondet_uint8_t();
  uint8_t ub = nondet_uint8_t();

  int mn = safety_min_int(a, b);
  int mx = safety_max_int(a, b);
  __CPROVER_assert(mn <= a && mn <= b && (mn == a || mn == b), "safety_min_int exact");
  __CPROVER_assert(mx >= a && mx >= b && (mx == a || mx == b), "safety_max_int exact");

  uint8_t umn = safety_min_uint8(ua, ub);
  __CPROVER_assert(umn <= ua && umn <= ub && (umn == ua || umn == ub), "safety_min_uint8 exact");

  if (a <= b) {
    int c = safety_clamp_int(x, a, b);
    __CPROVER_assert(c >= a && c <= b, "safety_clamp_int within [low, high]");
    if (x >= a && x <= b) {
      __CPROVER_assert(c == x, "safety_clamp_int identity in range");
    } else if (x < a) {
      __CPROVER_assert(c == a, "safety_clamp_int clamps low");
    } else {
      __CPROVER_assert(c == b, "safety_clamp_int clamps high");
    }

    bool viol = safety_max_limit_check(x, b, a);
    __CPROVER_assert(viol == ((x > b) || (x < a)), "safety_max_limit_check exact");
  }
}

void proof_ts_elapsed(void) {
  uint32_t ts = nondet_uint32_t();
  uint32_t ts_last = nondet_uint32_t();
  uint32_t elapsed = safety_get_ts_elapsed(ts, ts_last);
  // Modular wrap-around identity: ts_last + elapsed == ts (mod 2^32)
  __CPROVER_assert((uint32_t)(ts_last + elapsed) == ts, "ts wrap-around identity");
  if (ts >= ts_last) {
    __CPROVER_assert(elapsed == ts - ts_last, "monotonic elapsed exact");
  }
}

void proof_msg_matches(void) {
  CANPacket_t msg = nondet_can_packet();
  uint32_t addr = nondet_uint32_t() & 0x1FFFFFFFU;
  uint32_t bus = nondet_uint32_t() & 7U;
  uint32_t len = nondet_uint32_t() & 0x7FU;

  bool m2 = msg_matches(&msg, addr, bus);
  __CPROVER_assert(m2 == (((uint32_t)msg.addr == addr) && ((uint32_t)msg.bus == bus)),
                   "msg_matches(addr, bus) exact");

  bool m3 = msg_matches(&msg, addr, bus, len);
  __CPROVER_assert(m3 == (((uint32_t)msg.addr == addr) && ((uint32_t)msg.bus == bus) && (GET_LEN(&msg) == len)),
                   "msg_matches(addr, bus, len) exact");
}

void proof_can_bit_and_byte_extractors(void) {
  CANPacket_t msg = nondet_can_packet();

  // GET_BIT across all 512 bits of CANPacket_t.data[64]
  uint32_t b = nondet_uint32_t();
  __CPROVER_assume(b < CANPACKET_DATA_SIZE_MAX * 8U);
  bool bit = GET_BIT(&msg, b);
  __CPROVER_assert(bit == (((msg.data[b / 8U] >> (b % 8U)) & 1U) != 0U), "GET_BIT exact");

  // GET_BYTES_LE for 1..4 bytes within 64-byte payload
  int start = nondet_int();
  int len = nondet_int();
  __CPROVER_assume(len >= 1 && len <= 4);
  __CPROVER_assume(start >= 0 && start <= (int)CANPACKET_DATA_SIZE_MAX - len);
  uint32_t le = GET_BYTES_LE(&msg, start, len);
  __CPROVER_assert((le & 0xFFU) == msg.data[start], "GET_BYTES_LE LSB exact");
  if (len == 2) {
    __CPROVER_assert(le == ((uint32_t)msg.data[start] | ((uint32_t)msg.data[start + 1] << 8U)),
                     "GET_BYTES_LE 2-byte exact");
  }

  // GET_BYTES_BE for 1..4 bytes within 64-byte payload
  uint32_t be = GET_BYTES_BE(&msg, start, len);
  __CPROVER_assert((be & 0xFFU) == msg.data[start + len - 1], "GET_BYTES_BE LSB exact");
  if (len == 2) {
    __CPROVER_assert(be == (((uint32_t)msg.data[start] << 8U) | (uint32_t)msg.data[start + 1]),
                     "GET_BYTES_BE 2-byte exact");
  }

  // GET_BYTES_64_LE for 1..8 bytes within 64-byte payload
  int start64 = nondet_int();
  int len64 = nondet_int();
  __CPROVER_assume(len64 >= 1 && len64 <= 8);
  __CPROVER_assume(start64 >= 0 && start64 <= (int)CANPACKET_DATA_SIZE_MAX - len64);
  uint64_t le64 = GET_BYTES_64_LE(&msg, start64, len64);
  __CPROVER_assert((le64 & 0xFFULL) == msg.data[start64], "GET_BYTES_64_LE LSB exact");
}

void proof_signed_conversions(void) {
  // to_signed for bit widths 2..30 (all CAN signals in opendbc are <= 24 bits)
  int bits = nondet_int();
  __CPROVER_assume(bits >= 2 && bits <= 30);
  uint32_t max_raw = (1U << (uint32_t)bits) - 1U;
  uint32_t d = nondet_uint32_t();
  __CPROVER_assume(d <= max_raw);

  int s = to_signed(d, bits);
  int min_s = -(int)(1U << ((uint32_t)bits - 1U));
  int max_s = (int)((1U << ((uint32_t)bits - 1U)) - 1U);
  __CPROVER_assert(s >= min_s && s <= max_s, "to_signed within [-2^(b-1), 2^(b-1)-1]");
  if (d < (1U << ((uint32_t)bits - 1U))) {
    __CPROVER_assert(s == (int)d, "to_signed non-negative exact");
  } else {
    __CPROVER_assert(s < 0, "to_signed negative when sign bit set");
  }

  // sign_magnitude for realistic CAN signal magnitudes (up to 30 bits)
  uint32_t mag = nondet_uint32_t();
  __CPROVER_assume(mag <= 0x3FFFFFFFU);
  bool neg = nondet_bool();
  int sm = sign_magnitude(mag, neg);
  __CPROVER_assert(neg ? (sm == -(int)mag) : (sm == (int)mag), "sign_magnitude exact");

  // from_offset for realistic CAN signal ranges
  uint32_t raw = nondet_uint32_t();
  int offset = nondet_int();
  __CPROVER_assume(raw <= 0x3FFFFFFFU && offset >= -0x3FFFFFFF && offset <= 0x3FFFFFFF);
  int off = from_offset(raw, offset);
  __CPROVER_assert(off == (int)raw - offset, "from_offset exact");
}

void proof_update_sample(void) {
  struct sample_t s = nondet_valid_sample(-100000, 100000);
  struct sample_t before = s;
  int sample_new = nondet_int();
  __CPROVER_assume(sample_new >= -100000 && sample_new <= 100000);

  update_sample(&s, sample_new);

  // Shift register correctness
  __CPROVER_assert(s.values[0] == sample_new, "newest sample at index 0");
  for (int i = 1; i < MAX_SAMPLE_VALS; i++) {
    __CPROVER_assert(s.values[i] == before.values[i - 1], "previous samples shifted by 1");
  }

  // Exact min/max invariants
  bool min_achieved = false;
  bool max_achieved = false;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    __CPROVER_assert(s.min <= s.values[i], "min <= all values");
    __CPROVER_assert(s.max >= s.values[i], "max >= all values");
    if (s.values[i] == s.min) {
      min_achieved = true;
    }
    if (s.values[i] == s.max) {
      max_achieved = true;
    }
  }
  __CPROVER_assert(min_achieved && max_achieved, "min and max achieved by window");
  __CPROVER_assert(s.min <= s.max, "min <= max");
}

void proof_crc8_update(void) {
  uint8_t init = nondet_uint8_t();
  uint8_t data = nondet_uint8_t();
  uint8_t poly = nondet_uint8_t();
  uint8_t out = crc8_update(init, data, poly);
  // Zero input with zero init always yields 0 regardless of polynomial
  if (init == 0U && data == 0U) {
    __CPROVER_assert(out == 0U, "crc8_update(0, 0, poly) == 0");
  }
  // Known vector: CRC-8 SAE J1850 (poly 0x1D), init 0xFF, data 0xA5 => 0x0C
  if (init == 0xFFU && data == 0xA5U && poly == 0x1DU) {
    __CPROVER_assert(out == 0x0CU, "crc8_update known J1850 vector");
  }
}

void proof_safety_interpolate(void) {
  // Strictly ordered breakpoints with bounded finite y values (like all opendbc lookup tables)
  struct lookup_t xy = {
    .x = {5.0f, 15.0f, 25.0f},
    .y = {0.3f, 0.2f, 0.15f},
  };
  float x = nondet_float();
  __CPROVER_assume(!isnan(x) && !isinf(x));
  __CPROVER_assume(x >= -1000.0f && x <= 1000.0f);

  float y = safety_interpolate(xy, x);
  __CPROVER_assert(!isnan(y) && !isinf(y), "interpolate returns finite float");
  // Monotone decreasing y in [0.15, 0.30] stays clamped in [0.15, 0.30] (allow 1 ULP for float rounding)
  __CPROVER_assert(y >= 0.149999f && y <= 0.300001f, "interpolate stays within output range");
  if (x <= 5.0f) {
    __CPROVER_assert(y == 0.3f, "interpolate clamps low");
  }
  if (x >= 25.0f) {
    __CPROVER_assert(y == 0.15f, "interpolate clamps high");
  }
}

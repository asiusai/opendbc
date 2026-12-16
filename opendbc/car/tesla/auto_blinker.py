from opendbc.car.can_definitions import CanData
from opendbc.car.tesla.teslacan import (
  BODY_CONTROLS_ADDR,
  TURN_INDICATOR_CANCEL,
  TURN_INDICATOR_LEFT,
  TURN_INDICATOR_NONE,
  TURN_INDICATOR_RIGHT,
  TURN_REASON_CANCEL_MANUAL_BLINKER,
  TURN_REASON_COMMANDED_LANE_CHANGE,
  TURN_REASON_NONE,
  body_controls_valid,
  create_body_controls,
)
from opendbc.car.tesla.values import CANBUS

NONE = TURN_INDICATOR_NONE
LEFT = TURN_INDICATOR_LEFT
RIGHT = TURN_INDICATOR_RIGHT

STOCK_LOST_FRAMES = 125          # 1.25 s at 100 Hz (2 Hz stock frame allows 1 missed frame)
STOCK_RISING_FRESH_FRAMES = 65   # 0.65 s: fresh enough to immediately send on a new request
OFF_STABLE_FRAMES = 20           # 0.20 s dark (2 consecutive 10 Hz UI_warning frames) before unmasking
STUCK_OFF_FRAMES = 50            # 0.50 s dark before unmasking if a lamp outlasted cancel attempts
MAX_CANCEL_ATTEMPTS = 2          # matches TESLA_BODY_CANCEL_MAX in safety/modes/tesla.h
CANCEL_WINDOW_FRAMES = 280       # 2.80 s (< TESLA_BODY_CANCEL_WINDOW_US = 3.0 s)


class _StockBus:
  __slots__ = ("dat", "rx_frame", "seq")

  def __init__(self) -> None:
    self.dat: bytes | None = None
    self.rx_frame: int = -10_000
    self.seq: int = 0


class TeslaAutoBlinker:
  """Manages Tesla Model 3/Y auto-blinker TX on DAS_bodyControls (0x3E9) and masks self-commanded UI_warning feedback."""

  def __init__(self) -> None:
    self.frame = 0
    self._party = _StockBus()
    self._vehicle = _StockBus()
    self._last_sent_seq = {CANBUS.party: 0, CANBUS.vehicle: 0}

    self.owned_side = NONE
    self.canceling_side = NONE
    self.lamp_lit = False
    self.cancel_attempts = 0
    self.last_turn_tx_frame = -10_000
    self.party_owned = False
    self.raw_left = False
    self.raw_right = False

    # Per-side echo mask: keeps self-commanded blinkers out of CarState.leftBlinker/rightBlinker
    self._masked = {LEFT: False, RIGHT: False}
    self._stuck_mask = {LEFT: False, RIGHT: False}
    self._dark_frames = {LEFT: 0, RIGHT: 0}

  def observe_can(self, can_packets: list[tuple[int, list[CanData]]]) -> None:
    for _, frames in can_packets:
      for frame in frames:
        if frame.address != BODY_CONTROLS_ADDR:
          continue
        if frame.src not in (CANBUS.autopilot_party, CANBUS.vehicle):
          continue
        dat = frame.dat
        if not body_controls_valid(dat):
          continue
        # Never copy a stock frame requesting hazards
        if ((dat[0] >> 2) & 0x03) != 0:
          continue
        bus = self._vehicle if frame.src == CANBUS.vehicle else self._party
        bus.dat = bytes(dat)
        bus.rx_frame = self.frame
        bus.seq += 1

  def _abort_for_driver(self) -> None:
    self.owned_side = NONE
    self.canceling_side = NONE
    self.lamp_lit = False
    self.cancel_attempts = 0
    self._masked[LEFT] = False
    self._masked[RIGHT] = False
    self._stuck_mask[LEFT] = False
    self._stuck_mask[RIGHT] = False
    self._dark_frames[LEFT] = 0
    self._dark_frames[RIGHT] = 0

  def filter_blinkers(self, raw_left: bool, raw_right: bool) -> tuple[bool, bool]:
    """Filter UI_warning blinker lamps so openpilot's own auto-blinkers do not trigger DesireHelper lane changes or turns."""
    self.frame += 1
    self.raw_left = raw_left
    self.raw_right = raw_right
    raw = {LEFT: raw_left, RIGHT: raw_right}

    # Hazards: immediately yield to driver without canceling
    if raw_left and raw_right:
      self._abort_for_driver()
      return True, True

    # Driver pressed the unmasked opposite side: immediately yield without canceling
    for side in (LEFT, RIGHT):
      if raw[side] and not self._masked[side] and (self.owned_side != NONE or self.canceling_side != NONE):
        self._abort_for_driver()
        return raw_left, raw_right

    # Track lamp feedback and lift masks once released sides stay dark
    for side in (LEFT, RIGHT):
      if raw[side]:
        self._dark_frames[side] = 0
        if side == self.owned_side:
          self.lamp_lit = True
      else:
        self._dark_frames[side] += 1

      if self._masked[side] and side != self.owned_side:
        need = STUCK_OFF_FRAMES if self._stuck_mask[side] else OFF_STABLE_FRAMES
        if self._dark_frames[side] >= need:
          self._masked[side] = False
          self._stuck_mask[side] = False
          if self.canceling_side == side:
            self.canceling_side = NONE
            self.cancel_attempts = 0

    pub_left = False if self._masked[LEFT] else raw_left
    pub_right = False if self._masked[RIGHT] else raw_right
    return pub_left, pub_right

  def _active_stock(self) -> tuple[int, _StockBus] | None:
    if self._vehicle.dat is not None and (self.frame - self._vehicle.rx_frame) <= STOCK_LOST_FRAMES:
      return CANBUS.vehicle, self._vehicle
    if self._party.dat is not None and (self.frame - self._party.rx_frame) <= STOCK_LOST_FRAMES:
      return CANBUS.party, self._party
    return None

  def _release_side(self, side: int) -> None:
    raw_lit = self.raw_left if side == LEFT else self.raw_right
    sent_recently = (self.frame - self.last_turn_tx_frame) <= 100
    self.owned_side = NONE
    if raw_lit or self.lamp_lit or sent_recently:
      self.canceling_side = side
      self.cancel_attempts = 0
      self._dark_frames[side] = 0
    else:
      self.canceling_side = NONE
      self._masked[side] = False
      self._stuck_mask[side] = False
    self.lamp_lit = False

  def control(self, want: int, active: bool) -> list[CanData]:
    """Produce DAS_bodyControls CAN frame(s) for desired turn signal direction (NONE, LEFT, RIGHT)."""
    if not active or want not in (LEFT, RIGHT):
      want = NONE

    # Never command over an active driver blinker
    if self.owned_side == NONE and self.canceling_side == NONE and (self.raw_left or self.raw_right):
      want = NONE

    stock_info = self._active_stock()
    if stock_info is None:
      if self.owned_side != NONE:
        self._release_side(self.owned_side)
      return []

    tx_bus, stock = stock_info
    assert stock.dat is not None

    # Update state transitions before checking whether we can TX on this stock sequence
    if want != NONE:
      if self.owned_side != want:
        self.owned_side = want
        self.canceling_side = NONE
        self.cancel_attempts = 0
        self.lamp_lit = False
        self._masked[want] = True
        self._stuck_mask[want] = False
        self._dark_frames[want] = 0
    elif self.owned_side != NONE:
      self._release_side(self.owned_side)

    # Emit at most one frame per stock DAS_bodyControls sequence (keeps counter strictly stock + 1)
    if stock.seq == self._last_sent_seq[tx_bus]:
      return []
    # For a new send on an existing stock frame, ensure it is fresh enough
    if (self.frame - stock.rx_frame) > STOCK_RISING_FRESH_FRAMES:
      return []

    if self.owned_side in (LEFT, RIGHT):
      msg = create_body_controls(tx_bus, stock.dat, self.owned_side, TURN_REASON_COMMANDED_LANE_CHANGE)
      self._last_sent_seq[tx_bus] = stock.seq
      self.last_turn_tx_frame = self.frame
      if tx_bus == CANBUS.party:
        self.party_owned = True
      return [msg]

    if self.canceling_side in (LEFT, RIGHT):
      raw_lit = self.raw_left if self.canceling_side == LEFT else self.raw_right
      within_window = (self.frame - self.last_turn_tx_frame) < CANCEL_WINDOW_FRAMES
      if raw_lit and self.cancel_attempts < MAX_CANCEL_ATTEMPTS and within_window:
        msg = create_body_controls(tx_bus, stock.dat, TURN_INDICATOR_CANCEL, TURN_REASON_CANCEL_MANUAL_BLINKER)
        self._last_sent_seq[tx_bus] = stock.seq
        self.cancel_attempts += 1
        if tx_bus == CANBUS.party:
          self.party_owned = True
        return [msg]

      # Lamp is off, or we reached max cancel attempts / cancel window expired: release bus ownership cleanly
      if raw_lit and (self.cancel_attempts >= MAX_CANCEL_ATTEMPTS or not within_window):
        self._stuck_mask[self.canceling_side] = True
        self.canceling_side = NONE
      elif not raw_lit:
        # Still masked until OFF_STABLE_FRAMES in filter_blinkers, but no more CANCEL needed
        pass

    # Release party bus forwarding ownership cleanly with one NONE frame
    if self.party_owned and tx_bus == CANBUS.party:
      msg = create_body_controls(tx_bus, stock.dat, TURN_INDICATOR_NONE, TURN_REASON_NONE)
      self._last_sent_seq[tx_bus] = stock.seq
      self.party_owned = False
      return [msg]

    return []

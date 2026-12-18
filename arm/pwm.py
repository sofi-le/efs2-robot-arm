"""Pulse output: the real PCA9685, or a fake that only records what it would send."""
from __future__ import annotations

from . import config


def _clamp_us(us: float) -> float:
    return min(max(us, config.SERVO_MIN_US), config.SERVO_MAX_US)


class FakeDriver:
    """Stands in for the PCA9685 for testing."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.pulses: dict[int, float | None] = {}   # channel -> us, None = released
        self.log: list[tuple[int, float | None]] = []

    def set_us(self, channel: int, us: float):
        us = _clamp_us(us)
        self.pulses[channel] = us
        self.log.append((channel, us))
        if self.verbose:
            print(f"  [fake] ch{channel} <- {us:.0f} us")

    def release(self, channel: int):
        self.pulses[channel] = None
        self.log.append((channel, None))
        if self.verbose:
            print(f"  [fake] ch{channel} released")

    def release_all(self):
        for ch in list(self.pulses):
            self.release(ch)

    def close(self):
        pass


def split_channel(channel: int) -> tuple[int, int]:
    """Arm channel -> (board index, channel on that board)."""
    board, local = divmod(channel, config.CHANNELS_PER_BOARD)
    if not 0 <= board < len(config.BOARD_ADDRESSES):
        raise ValueError(f"channel {channel} is not on any board")
    return board, local


def boards_in_use() -> list[int]:
    """Indexes of the boards that have a joint's servo on them."""
    return sorted({split_channel(ch)[0] for j in config.JOINTS for ch in j["channels"]})


class PCA9685Driver:
    """PCA9685 output in microseconds (12-bit: ~4.9 us per step at 50 Hz)."""

    def __init__(self, boards=None, pwm_hz: int = config.PWM_HZ):
        import board
        from adafruit_pca9685 import PCA9685

        i2c = board.I2C()
        self._pcas = {}
        use = boards_in_use() if boards is None else boards
        for b in use:
            try:
                pca = PCA9685(i2c, address=config.BOARD_ADDRESSES[b])
            except ValueError:
                if use != [0]:
                    raise
                # one board in use: it may be a board with the 0x41 jumper soldered
                pca = PCA9685(i2c, address=config.BOARD_ADDRESSES[1])
                print(f"note: servo board found at 0x{config.BOARD_ADDRESSES[1]:02x}, using it")
            pca.frequency = pwm_hz
            self._pcas[b] = pca
        self._period_us = 1_000_000 / pwm_hz
        self.pulses: dict[int, float | None] = {}

    def _channel(self, channel: int):
        b, local = split_channel(channel)
        if b not in self._pcas:
            raise ValueError(f"channel {channel} is on board {'AB'[b]}, which isn't in use")
        return self._pcas[b].channels[local]

    def set_us(self, channel: int, us: float):
        us = _clamp_us(us)
        self._channel(channel).duty_cycle = round(us / self._period_us * 0xFFFF)
        self.pulses[channel] = us

    def release(self, channel: int):
        self._channel(channel).duty_cycle = 0     # no pulse: the servo goes limp
        self.pulses[channel] = None

    def release_all(self):
        for b in self._pcas:
            for local in range(config.CHANNELS_PER_BOARD):
                self.release(b * config.CHANNELS_PER_BOARD + local)

    def close(self):
        self.release_all()
        for pca in self._pcas.values():
            pca.deinit()


def make_driver(fake: bool, verbose: bool = False):
    return FakeDriver(verbose=verbose) if fake else PCA9685Driver()

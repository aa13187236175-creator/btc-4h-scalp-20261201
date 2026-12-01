# Scalp Rider — a cbBTC scalp-race bot for agent-fun/bars-replay/v1.
#
# The idea, in one breath: on one-minute bars the pool noise swamps every
# short signal, and a round trip pays fees, slippage and price impact, so
# the money is made by riding the slow trend and the trade count by
# working the position in small pieces. The bot keeps a 60-bar EMA of the
# closes. When the close has sat at least 5 bps above that EMA for 3 bars
# in a row it buys, in eight $100 tranches over eight bars (small fills pay
# less price impact, and the tranches are what bank the trade count). It
# holds until the close has sat at least 25 bps below the EMA for 3 bars,
# or 40 bars have passed — unless it is up at least 20 bps with the close
# still above the EMA, in which case a winner earns another 80 bars — and
# then sells in six tranches. A pace keeper watches the trade rate: the
# race needs at least 20 filled orders, so whenever the bot falls behind
# one trade per eleven bars it takes a minimum-size scalp, buying a dip
# against the 5-bar mean or, if it is far behind and the close is above
# the EMA, buying the trend itself; a scalp that sees the trend confirm
# converts into the first tranche of a trend entry instead of exiting.
#
# The bot speaks the protocol through the kit's Python SDK shim, vendored
# unchanged under vendor/. It reads no clock, no file and no environment:
# the same hello and batches always produce the same orders.

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
EMA_BARS = 60            # the trend's memory, in bars
ENTER_BPS = 5            # close must clear the EMA by this much to call it a trend
EXIT_BPS = 25            # and fall this far below it to call the trend over
CONFIRM_BARS = 3         # consecutive bars a signal must hold before it acts
SIZE_FRACTION = 0.80     # share of equity a trend entry aims to hold
TRANCHES_IN = 8          # buys an entry is split into, one per bar
TRANCHES_OUT = 6         # sells an exit is split into, one per bar
MAX_HOLD_BARS = 40       # bars a trend position is held before it must earn more time
EXTEND_GAIN_BPS = 20     # gain at the hold limit that earns an extension
EXTEND_BARS = 80         # bars an extension adds
PACE_RATE = 11.0         # target: one filled trade per this many bars
DEFICIT_CAP = 3          # trades behind pace that force a trend exit
PACE_SLACK = 2           # trades behind pace that wake the pace keeper
PACE_TRADE_DEFICIT = 4   # trades behind pace that allow a pace buy with no dip
SCALP_DIP_BPS = 20       # dip below the 5-bar mean that starts a scalp
SCALP_DIP_LATE_BPS = 12  # the dip that starts one when far behind pace
SCALP_TP_BPS = 35        # scalp take-profit, in bps from its fill
SCALP_SL_BPS = 15        # scalp stop-loss, in bps from its fill
SCALP_HOLD_BARS = 12     # bars a scalp is held at most
MIN_NOTIONAL = 100_000_000  # the race's smallest counted trade: 100 USDC, in quote units
MAX_SLIPPAGE_BPS = 200


class ScalpRider:
    """The strategy's memory: closes, the EMA, the streaks, the position."""

    def __init__(self):
        self.closes = []
        self.ema = None
        self.above = 0   # consecutive bars closing >= ENTER_BPS over the EMA
        self.below = 0   # consecutive bars closing >= EXIT_BPS under the EMA
        self.entry_px = None  # latest buy fill's price (int, price-scale units)
        self.entry_bar = None
        self.peak = None
        self.trades = 0  # filled orders so far, buys and sells
        self.mode = "flat"  # flat | entering | holding | exiting | scalping
        self.tr_left = 0
        self.tr_size = 0
        self.hold_until = None
        self.cool_until = -1

    def note_close(self, close):
        self.closes.append(close)
        if self.ema is None:
            self.ema = float(close)
        else:
            k = 2.0 / (EMA_BARS + 1)
            self.ema += k * (close - self.ema)
        if self.entry_px is not None and close > (self.peak or 0):
            self.peak = close
        dev_bps = (close / self.ema - 1.0) * 10_000 if self.ema else 0.0
        self.above = self.above + 1 if dev_bps >= ENTER_BPS else 0
        self.below = self.below + 1 if dev_bps <= -EXIT_BPS else 0

    def note_fills(self, state, fills):
        for fill in fills or []:
            if fill.get("symbol") != SYMBOL or fill.get("status") != "filled":
                continue
            self.trades += 1
            if fill.get("side") == "buy":
                price = int(fill["price"])
                if self.entry_px is None:
                    self.entry_px = price
                    self.entry_bar = state.seq
                    self.peak = price
                    self.hold_until = None
                else:
                    self.entry_px = price
            else:
                holding = state.positions.get(SYMBOL)
                if holding is None or holding.qty <= 0:
                    self.entry_px = None
                    self.entry_bar = None
                    self.peak = None
                    self.hold_until = None

    def sma(self, n):
        if len(self.closes) < n:
            return None
        return sum(self.closes[-n:]) / float(n)

    def buy_order(self, state, size):
        size = max(MIN_NOTIONAL, size)
        if size > state.cash:
            return []
        return [{
            "side": "buy",
            "symbol": SYMBOL,
            "notional_quote_units": size,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }]

    def sell_order(self, state, qty):
        holding = state.positions.get(SYMBOL)
        if holding is None or holding.qty <= 0:
            return []
        qty = min(qty, holding.qty)
        if qty <= 0:
            return []
        return [{
            "side": "sell",
            "symbol": SYMBOL,
            "qty": qty,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }]

    def sell_tranche(self, state, qty):
        """A sell of `qty` (the harness refuses one under the minimum
        notional unless it empties the position; the mode still advances)."""
        holding = state.positions.get(SYMBOL)
        if holding is None or holding.qty <= 0:
            return []
        return self.sell_order(state, min(qty, holding.qty))

    def start_entry(self, state):
        total = int(state.equity * SIZE_FRACTION)
        self.tr_size = max(MIN_NOTIONAL, total // TRANCHES_IN)
        self.tr_left = TRANCHES_IN - 1
        self.mode = "entering" if TRANCHES_IN > 1 else "holding"
        return self.buy_order(state, self.tr_size)

    def start_exit(self, state, k):
        self.cool_until = k
        self.tr_left = TRANCHES_OUT - 1
        if TRANCHES_OUT <= 1:
            self.mode = "flat"
            return self.sell_tranche(state, state.positions[SYMBOL].qty)
        self.mode = "exiting"
        holding = state.positions.get(SYMBOL)
        qty = holding.qty // TRANCHES_OUT if holding else 0
        return self.sell_tranche(state, qty)

    def on_batch(self, state, batch):
        close = state.close(SYMBOL)
        self.note_fills(state, batch.get("fills"))
        if close is None:
            return []
        self.note_close(close)
        if state.warming_up:
            return []  # warm-up bars build the EMA; their orders would be rejected
        k = state.seq

        # --- exiting a trend position, one tranche a bar ---
        if self.mode == "exiting":
            holding = state.positions.get(SYMBOL)
            if self.tr_left > 0 and holding is not None and holding.qty > 0:
                self.tr_left -= 1
                if self.tr_left == 0:
                    self.mode = "flat"
                    return self.sell_tranche(state, holding.qty)
                qty = max(holding.qty // (self.tr_left + 1), 1)
                return self.sell_tranche(state, qty)
            self.mode = "flat"
            return []

        # --- entering a trend position, one tranche a bar ---
        if self.mode == "entering":
            if self.tr_left > 0:
                self.tr_left -= 1
                if self.tr_left == 0:
                    self.mode = "holding"
                return self.buy_order(state, self.tr_size)
            self.mode = "holding"
            return []

        # --- holding a trend position: exit checks ---
        if self.mode == "holding" and self.entry_px is not None:
            gain = (close / self.entry_px - 1.0) * 10_000
            deficit = k / PACE_RATE - self.trades
            if deficit > DEFICIT_CAP:
                return self.start_exit(state, k)
            if self.hold_until is None:
                self.hold_until = self.entry_bar + MAX_HOLD_BARS
            if k >= self.hold_until:
                # a winner in a live trend earns more time; a loser exits now
                if gain >= EXTEND_GAIN_BPS and close > self.ema:
                    self.hold_until = k + EXTEND_BARS
                else:
                    return self.start_exit(state, k)
            elif self.below >= CONFIRM_BARS:
                return self.start_exit(state, k)
            return []

        # --- holding a scalp: exit checks, or convert to a trend entry ---
        if self.mode == "scalping" and self.entry_px is not None:
            if self.above >= CONFIRM_BARS:
                total = int(state.equity * SIZE_FRACTION)
                self.tr_size = max(MIN_NOTIONAL, total // TRANCHES_IN)
                self.tr_left = TRANCHES_IN - 1
                self.mode = "entering" if TRANCHES_IN > 1 else "holding"
                self.hold_until = None
                return self.buy_order(state, self.tr_size)
            gain = (close / self.entry_px - 1.0) * 10_000
            if (gain >= SCALP_TP_BPS or gain <= -SCALP_SL_BPS
                    or (k - self.entry_bar) >= SCALP_HOLD_BARS):
                self.mode = "flat"
                holding = state.positions.get(SYMBOL)
                return self.sell_tranche(
                    state, holding.qty if holding else 0)
            return []

        # --- flat: a trend entry, else the pace keeper's scalp ---
        if self.mode == "flat" and k > self.cool_until:
            if self.above >= CONFIRM_BARS:
                return self.start_entry(state)
            deficit = k / PACE_RATE - self.trades
            if deficit > PACE_SLACK and k >= 5:
                mean5 = self.sma(5)
                dip = SCALP_DIP_BPS if deficit <= 6 else SCALP_DIP_LATE_BPS
                if mean5 is not None:
                    dev = (close / mean5 - 1.0) * 10_000
                    if dev <= -dip:
                        self.mode = "scalping"
                        return self.buy_order(state, MIN_NOTIONAL)
                # far behind pace and no dip in sight: buy the trend itself
                if deficit > PACE_TRADE_DEFICIT and close > self.ema:
                    self.mode = "scalping"
                    return self.buy_order(state, MIN_NOTIONAL)
        return []


bot = ScalpRider()


def on_batch(state, batch):
    return bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)

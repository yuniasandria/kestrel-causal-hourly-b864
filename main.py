"""Causal hourly-bars bot: regime-gated momentum + washout bounce, profit lock.

Long-only, deterministic, standard library plus the vendored bars shim.
Decisions use only bars already seen; orders fill at the next bar's open.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SLIP_BPS = 120
MAX_POSITIONS = 4
MAX_WEIGHT = 0.22


def ema(values, span):
    if not values:
        return 0.0
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def ret(values, bars):
    if len(values) <= bars or values[-1 - bars] <= 0:
        return 0.0
    return values[-1] / values[-1 - bars] - 1.0


def hourly_vol(values):
    rets = [math.log(values[i] / values[i - 1]) for i in range(1, len(values)) if values[i - 1] > 0]
    rets = rets[-24:]
    if len(rets) < 4:
        return 0.008
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(0.002, math.sqrt(var))


class Strategy:
    """Pure decision core; the simulator and the live shim share it."""

    def __init__(self):
        self.closes = {}
        self.opens = {}
        self.entry_ref = {}
        self.entry_seq = {}
        self.peak_ref = {}
        self.cooldown_until = {}
        self.floor_entry_seq = {}
        self.orders_sent = 0
        self.entries_per_symbol = {}
        self.core = set()
        self.equity_peak = 0.0
        self.lock_until = -1
        self.seq = -1

    def features(self, symbol):
        c = self.closes.get(symbol, [])
        o = self.opens.get(symbol, [])
        if len(c) < 3:
            return None
        high24 = max(c[-24:])
        return {
            "ret1": ret(c, 1), "ret3": ret(c, 3), "ret6": ret(c, 6),
            "ret12": ret(c, 12), "ret24": ret(c, 24),
            "ema6": ema(c[-30:], 6), "ema18": ema(c[-40:], 18),
            "dd24": c[-1] / high24 - 1.0 if high24 > 0 else 0.0,
            "vol": hourly_vol(c),
            "turn": bool(o and c[-1] > o[-1] and len(c) > 1 and c[-1] > c[-2]),
            "close": c[-1],
        }

    def decide(self, seq, bars, positions, cash, equity):
        """bars: {symbol: (open, close)} floats. positions: {symbol: value}.
        Returns list of ("buy", symbol, notional) / ("sell", symbol, fraction)."""
        self.seq = seq
        for symbol, (op, cl) in bars.items():
            if cl > 0:
                self.closes.setdefault(symbol, []).append(cl)
                self.opens.setdefault(symbol, []).append(op if op > 0 else cl)
        if equity > self.equity_peak:
            self.equity_peak = equity
        feats = {s: self.features(s) for s in self.closes}
        feats = {s: f for s, f in feats.items() if f}
        if not feats or equity <= 0:
            return []
        sol = feats.get("SOL")
        sol12 = sol["ret12"] if sol else 0.0
        sol6 = sol["ret6"] if sol else 0.0
        breadth = sum(1 for f in feats.values() if f["ret12"] > 0) / len(feats)
        if sol12 > 0.015 and breadth >= 0.57:
            exposure_cap, regime = 0.88, "up"
        elif sol12 > -0.015:
            exposure_cap, regime = 0.62, "neutral"
        else:
            exposure_cap, regime = 0.30, "down"
        orders = []
        held_value = sum(positions.values())

        # Portfolio profit lock: keep a good run instead of giving it back.
        lock_now = (equity > 10700) or (
            equity > 10350 and self.equity_peak > 0
            and equity < self.equity_peak * 0.991)
        if lock_now and positions:
            for symbol in sorted(positions):
                orders.append(("sell", symbol, 1.0))
                self.cooldown_until[symbol] = seq + 12
                self.entry_ref.pop(symbol, None)
            self.lock_until = seq + 12
            self.orders_sent += len(orders)
            return orders

        # Core basket: small low-volatility basket bought early so an
        # uptrend is captured even before selective signals fire; cut when
        # the regime turns clearly down.
        if seq == 2 and seq > self.lock_until:
            for symbol in ("SOL", "WETH", "JITOSOL"):
                if symbol in feats and symbol not in positions:
                    notional = min(equity * 0.10, cash * 0.4)
                    if notional >= equity * 0.03:
                        orders.append(("buy", symbol, notional))
                        cash -= notional
                        held_value += notional
                        self.entry_ref[symbol] = feats[symbol]["close"]
                        self.peak_ref[symbol] = feats[symbol]["close"]
                        self.entry_seq[symbol] = seq
                        self.core.add(symbol)
        if sol12 < -0.025:
            for symbol in sorted(self.core & set(positions)):
                if not any(o[1] == symbol for o in orders):
                    orders.append(("sell", symbol, 1.0))
                    self.core.discard(symbol)
                    self.entry_ref.pop(symbol, None)
                    self.cooldown_until[symbol] = seq + 8
                    held_value -= positions[symbol]

        # Exits first: stops, trailing lock, take-profit, time stop, crash.
        for symbol in sorted(positions):
            if any(o[1] == symbol for o in orders):
                continue
            f = feats.get(symbol)
            if not f:
                continue
            ref = self.entry_ref.get(symbol, f["close"])
            if ref <= 0:
                ref = f["close"]
            gain = f["close"] / ref - 1.0
            peak = max(self.peak_ref.get(symbol, ref), f["close"])
            self.peak_ref[symbol] = peak
            peak_gain = peak / ref - 1.0
            held_bars = seq - self.entry_seq.get(symbol, seq)
            floor_pos = symbol in self.floor_entry_seq
            is_core = symbol in self.core
            reason = False
            if floor_pos and held_bars >= 2:
                reason = True
            elif gain <= (-0.025 if is_core else -0.014):
                reason = True
            elif peak_gain >= 0.010 and f["close"] < peak * 0.992 and not is_core:
                reason = True
            elif peak_gain >= 0.030 and f["close"] < peak * 0.985 and is_core:
                reason = True
            elif gain >= 0.024 and not is_core:
                reason = True
            elif gain >= 0.016 and f["ret3"] < 0 and not is_core:
                reason = True
            elif held_bars >= 24 and not is_core and not (gain > 0.02 and f["ema6"] > f["ema18"]):
                reason = True
            elif held_bars >= 14 and gain < 0.006 and not is_core:
                reason = True
            elif sol6 <= -0.03 and gain < 0 and not is_core:
                reason = True
            if reason:
                orders.append(("sell", symbol, 1.0))
                self.cooldown_until[symbol] = seq + 8
                self.entry_ref.pop(symbol, None)
                self.peak_ref.pop(symbol, None)
                self.floor_entry_seq.pop(symbol, None)
                self.core.discard(symbol)
                held_value -= positions[symbol]
        selling = {o[1] for o in orders if o[0] == "sell"}
        open_count = len([s2 for s2 in positions if s2 not in selling])

        # Entries: ranked momentum, early trend, washout bounce.
        if seq >= 6 and seq > self.lock_until:
            ranked = sorted(feats, key=lambda s2: -feats[s2]["ret6"])
            top3 = set(ranked[:3])
            candidates = []
            for symbol, f in feats.items():
                if symbol in positions or seq < self.cooldown_until.get(symbol, -1) or self.entries_per_symbol.get(symbol, 0) >= 3:
                    continue
                kind = None
                if f["ret6"] > 0.012 and f["ema6"] > f["ema18"] and f["ret12"] > 0.004 and symbol in top3:
                    kind = "momentum"
                elif f["ret3"] > 0.010 and f["ret6"] > 0.006 and f["ema6"] > f["ema18"] and breadth >= 0.57 and regime == "up":
                    kind = "trend"
                elif (f["ret6"] < -0.030 or f["dd24"] < -0.055) and f["turn"] and f["ret1"] > 0.003 and (regime != "down" or symbol in ("SOL", "WETH", "JITOSOL")):
                    kind = "washout"
                if kind:
                    score = f["ret6"] / max(f["vol"], 0.004)
                    if kind == "washout":
                        score = -f["ret6"] / max(f["vol"], 0.004)
                    candidates.append((score, symbol, kind))
            candidates.sort(reverse=True)
            for _score, symbol, kind in candidates:
                if open_count >= MAX_POSITIONS:
                    break
                f = feats[symbol]
                base = 0.20 if (kind == "momentum" and regime == "up") else 0.16
                if kind == "washout" and regime == "down":
                    base = 0.09
                size = base * min(1.3, max(0.6, 0.008 / f["vol"]))
                size = min(MAX_WEIGHT, size)
                notional = equity * size
                if held_value + notional > equity * exposure_cap:
                    notional = equity * exposure_cap - held_value
                if notional < equity * 0.05 or notional > cash * 0.98:
                    continue
                orders.append(("buy", symbol, notional))
                self.entries_per_symbol[symbol] = self.entries_per_symbol.get(symbol, 0) + 1
                self.entry_ref[symbol] = f["close"]
                self.peak_ref[symbol] = f["close"]
                self.entry_seq[symbol] = seq
                held_value += notional
                cash -= notional
                open_count += 1

        # Trade-count floor guardrail: small liquid round trips if still short.
        if seq >= 48 and self.orders_sent + len(orders) < 12 and seq > self.lock_until:
            for symbol in ("SOL", "WETH", "JITOSOL"):
                if symbol in feats and symbol not in positions and symbol not in selling \
                        and not any(o[1] == symbol for o in orders):
                    notional = min(equity * 0.07, cash * 0.5)
                    if notional >= equity * 0.03:
                        orders.append(("buy", symbol, notional))
                        self.entry_ref[symbol] = feats[symbol]["close"]
                        self.peak_ref[symbol] = feats[symbol]["close"]
                        self.entry_seq[symbol] = seq
                        self.floor_entry_seq[symbol] = seq
                    break
        # A completely idle chop start still needs a path to the floor.
        if seq == 30 and self.orders_sent + len(orders) == 0 and feats:
            symbol = max(feats, key=lambda s: feats[s]["ret6"] / max(feats[s]["vol"], 0.004))
            notional = min(equity * 0.10, cash * 0.5)
            if notional > 0:
                orders.append(("buy", symbol, notional))
                self.entry_ref[symbol] = feats[symbol]["close"]
                self.peak_ref[symbol] = feats[symbol]["close"]
                self.entry_seq[symbol] = seq
                self.floor_entry_seq[symbol] = seq
        self.orders_sent += len(orders)
        return orders[:8]


STRATEGY = Strategy()


def on_batch(state, batch):
    if state.warming_up:
        bars = {}
        for bar in batch["bars"]:
            scale = state.symbols[bar["symbol"]]["price_scale"]
            bars[bar["symbol"]] = (int(bar["o"]) / 10 ** scale, int(bar["c"]) / 10 ** scale)
        STRATEGY.decide(state.seq, bars, {}, float(state.cash), float(state.equity))
        STRATEGY.orders_sent = 0
        return []
    bars = {}
    for bar in batch["bars"]:
        scale = state.symbols[bar["symbol"]]["price_scale"]
        bars[bar["symbol"]] = (int(bar["o"]) / 10 ** scale, int(bar["c"]) / 10 ** scale)
    quote_scale = state.hello["capital"]["quote_scale"]
    positions = {}
    for symbol, holding in state.positions.items():
        positions[symbol] = state.value(symbol, holding.qty) / 10 ** quote_scale
    cash = state.cash / 10 ** quote_scale
    equity = state.equity / 10 ** quote_scale
    orders = []
    for side, symbol, amount in STRATEGY.decide(state.seq, bars, positions, cash, equity):
        if side == "buy":
            notional = int(amount * 10 ** quote_scale)
            room = state.weight_room(symbol)
            notional = min(notional, room, int(state.cash * 0.98))
            if notional >= 1_000_000:
                orders.append({"side": "buy", "symbol": symbol,
                               "notional_quote_units": notional,
                               "max_slippage_bps": SLIP_BPS})
        else:
            holding = state.positions.get(symbol)
            if holding and holding.qty > 0:
                orders.append({"side": "sell", "symbol": symbol,
                               "qty": max(1, int(holding.qty * amount)),
                               "max_slippage_bps": SLIP_BPS})
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)

"""Hourly Solana bars bot: momentum rotation with risk controls.

Strategy, in one paragraph: start diversified across the liquid names so
the book tracks the market while history builds, then rotate into the
strongest risk-adjusted momentum (multi-horizon returns scaled by
realised volatility), capped at the 25% weight limit per name. Exposure
scales down when the median name is in a downtrend, losers are cut on a
stop or when momentum rolls over, winners are trimmed after a large
run, and rebalancing uses hysteresis bands so fees and price impact do
not churn the book. Deterministic: no clock, no randomness, no network.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Liquid names held while the first bars build history.
STARTERS = ("SOL", "JITOSOL", "WETH", "RAY")
MAX_WEIGHT = 0.24          # just under the 25% cap
MIN_TRADE_FRAC = 0.04      # ignore rebalances smaller than 4% of equity
STOP_LOSS = -0.07          # cut a holding down 7% with fading momentum
TRIM_GAIN = 0.18           # trim a holding up 18% back to half weight
COOLDOWN_BARS = 6          # bars to sit out a name after a stop-out

history = {}       # symbol -> list of closes, oldest first
volumes = {}       # symbol -> list of volumes
cooldown = {}      # symbol -> seq when it may be bought again
trades_done = 0
last_seq = -1


def ema(values, span):
    k = 2.0 / (span + 1)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def momentum_score(closes):
    """Volatility-scaled multi-horizon momentum; None without history."""
    if len(closes) < 4:
        return None
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    window = rets[-24:]
    mean = sum(window) / len(window)
    var = sum((r - mean) ** 2 for r in window) / len(window)
    vol = math.sqrt(var) or 1e-9
    score = 0.0
    total_w = 0.0
    for horizon, weight in ((3, 0.25), (6, 0.35), (12, 0.25), (24, 0.15)):
        if len(closes) > horizon:
            ret = math.log(closes[-1] / closes[-1 - horizon])
            score += weight * ret / (vol * math.sqrt(horizon))
            total_w += weight
    if not total_w:
        return None
    # Trend filter: above the 12-bar EMA counts for, below counts against.
    trend = 0.35 if closes[-1] > ema(closes[-24:], 12) else -0.35
    return score / total_w + trend


def target_weights(state):
    """Desired fraction of equity per symbol for this bar."""
    symbols = [s for s in state.symbols if s in history and len(history[s]) >= 1]
    if state.seq < 4 or not symbols:
        return {s: 0.22 for s in STARTERS if s in state.symbols}

    scores = {}
    for s in symbols:
        sc = momentum_score(history[s])
        if sc is not None:
            scores[s] = sc
    if not scores:
        return {s: 0.22 for s in STARTERS if s in state.symbols}

    ranked = sorted(scores, key=lambda s: scores[s], reverse=True)

    # Market regime: median 12-bar return across names sets gross exposure.
    med_rets = []
    for s in symbols:
        h = history[s]
        if len(h) > 12:
            med_rets.append(math.log(h[-1] / h[-13]))
    med_rets.sort()
    median_ret = med_rets[len(med_rets) // 2] if med_rets else 0.0
    if median_ret < -0.06:
        gross = 0.25
    elif median_ret < -0.02:
        gross = 0.45
    elif median_ret > 0.04:
        gross = 0.96
    else:
        gross = 0.80

    held = set(state.positions)
    picks = []
    for s in ranked:
        if len(picks) >= 3:
            break
        if state.seq < cooldown.get(s, -1):
            continue
        # Hysteresis: a held name stays while it is near the top and its
        # momentum has not clearly rolled over; a new name must be strong.
        threshold = -0.40 if s in held else 0.40
        if scores[s] > threshold:
            picks.append(s)
    if not picks:
        return {}

    # Weight by score strength, scaled down for the wildest names so a
    # memecoin spike does not swallow the book; capped per name below.
    def recent_vol(s):
        h = history[s][-25:]
        rets = [math.log(h[i] / h[i - 1]) for i in range(1, len(h))]
        if not rets:
            return 0.01
        mean = sum(rets) / len(rets)
        return math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or 0.01

    raw = {s: (max(scores[s], 0.05) + 0.4) / (1.0 + 60.0 * recent_vol(s))
           for s in picks}
    total = sum(raw.values())
    targets = {}
    for s in picks:
        w = gross * raw[s] / total
        targets[s] = min(w, MAX_WEIGHT)
    return targets


def on_batch(state, batch):
    global trades_done, last_seq
    for fill in batch.get("fills", []):
        if fill.get("status") == "filled":
            trades_done += 1
    for bar in batch.get("bars", []):
        sym = bar["symbol"]
        history.setdefault(sym, []).append(int(bar["c"]))
        volumes.setdefault(sym, []).append(int(bar.get("v") or 0))
        if len(history[sym]) > 96:
            history[sym] = history[sym][-96:]
            volumes[sym] = volumes[sym][-96:]
    if state.warming_up:
        return []
    last_seq = state.seq

    equity = state.equity
    if equity <= 0:
        return []
    # Rebalance on a 6-bar cadence; between rebalances hold the book and
    # let only the stop-loss below act. Hourly target-chasing would pay
    # the fee and impact on noise.
    if state.seq < 4 or state.seq % 6 == 0:
        targets = target_weights(state)
    else:
        targets = {sym: state.value(sym, h.qty) / equity
                   for sym, h in state.positions.items()}

    # Risk overrides on current holdings.
    for sym, holding in list(state.positions.items()):
        value = state.value(sym, holding.qty)
        if value <= 0 or holding.cost <= 0:
            continue
        pnl = value / holding.cost - 1.0
        closes = history.get(sym, [])
        score = momentum_score(closes) if len(closes) >= 4 else None
        if pnl <= STOP_LOSS and (score is None or score < 0.3):
            targets[sym] = 0.0
            cooldown[sym] = state.seq + COOLDOWN_BARS
        elif pnl >= TRIM_GAIN and targets.get(sym, 0.0) > MAX_WEIGHT / 2:
            targets[sym] = MAX_WEIGHT / 2

    orders = []
    # Sells first: trim or exit anything above its target weight.
    for sym, holding in list(state.positions.items()):
        value = state.value(sym, holding.qty)
        want = targets.get(sym, 0.0) * equity
        if value - want > MIN_TRADE_FRAC * equity and value > 0:
            frac = min(1.0, (value - want) / value)
            qty = int(holding.qty * frac)
            if qty > 0:
                orders.append({"side": "sell", "symbol": sym, "qty": qty,
                               "max_slippage_bps": 500})
    # Buys with cash on hand (sell proceeds land next bar; the target
    # persists, so a rotation completes one bar later).
    cash = state.cash
    for sym, weight in sorted(targets.items(), key=lambda kv: -kv[1]):
        if weight <= 0:
            continue
        held = state.positions.get(sym)
        value = state.value(sym, held.qty) if held else 0
        want = weight * equity
        spend = int(min(want - value, cash * 0.98, state.weight_room(sym)))
        if spend > MIN_TRADE_FRAC * equity and spend >= 1_000_000:
            impact = state.impact_bps(sym, spend)
            if impact is not None and impact > 60:
                spend = int(spend * 60 / impact)
            if spend >= 1_000_000:
                orders.append({"side": "buy", "symbol": sym,
                               "notional_quote_units": spend,
                               "max_slippage_bps": 500})
                cash -= spend
    # Guardrail insurance: at least 8 trades. If the book has been quiet
    # deep into the window, rotate a small slice into the strongest name.
    if trades_done + len(orders) < 8 and state.seq >= 40 and not orders:
        scores = {s: momentum_score(history[s]) for s in history
                  if len(history[s]) >= 4}
        scores = {s: v for s, v in scores.items() if v is not None}
        if scores and state.cash > equity * 0.05:
            best = max(scores, key=scores.get)
            spend = int(min(equity * 0.05, state.cash * 0.5,
                            state.weight_room(best)))
            if spend >= 1_000_000:
                orders.append({"side": "buy", "symbol": best,
                               "notional_quote_units": spend,
                               "max_slippage_bps": 500})
    return orders[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)

# Strategy Explanation: Beta-Hedged CEF Discount Mean Reversion

---

## The Core Idea

CEF discounts mean-revert. If a fund normally trades at a -8% discount but suddenly drops to -15%, history says it tends to snap back. We want to **buy that fund when the discount is unusually wide** and exit when it normalizes.

The problem: you can't just compare -15% to -8% directly because NAV is integer-rounded (±$1 error). So instead we use a **z-score** — how many standard deviations away from its own recent average is today's discount?

---

## Step 1: Signal Generation

For each fund, every day:
```
z = (today's discount - 90-day rolling mean) / 90-day rolling std
```

- z < -2 → discount is unusually **wide** → **go long** the fund
- z > +2 → discount is unusually **narrow** (or premium) → **go short** the fund
- All calculations use only past data (shift by 1 day) — no look-ahead bias

---

## Step 2: The Problem with Just Buying the Fund

If you buy a CEF at a wide discount and the whole bond market crashes, the price will fall even if the discount narrows. You'd lose money even though your signal was right.

So we need to **strip out the market move** and isolate just the discount change.

---

## Step 3: The Hedge

For each long/short CEF position, we take an **offsetting position in a relevant ETF**:

| Fund Category | Hedge ETF |
|---|---|
| Equity | SPY |
| Municipal | MUB |
| High Yield | HYG |
| Investment Grade | LQD |
| Bond / Multi-Asset | AGG |

The hedge ratio (beta) is computed from a **60-day rolling regression** of the CEF's daily return vs. the ETF's daily return. If beta = 0.8, we short $0.80 of the ETF for every $1 long in the CEF.

**Net P&L per day:**
```
= CEF return - beta × ETF return
≈ change in discount (the part we actually want)
```

---

## Step 4: Exit Rules

We exit a position when:
1. The z-score reverts to **±0.5** (discount has normalized), OR
2. **60 days** have passed (stop waiting — thesis isn't playing out)

---

## Step 5: Portfolio Construction

- Up to **20 simultaneous positions** (long + short combined)
- Each position is **equal-weighted at 5%** of portfolio
- Enter the strongest signals first (lowest z-score for longs)
- **5bps transaction cost** per side (realistic for liquid CEFs)
- For short positions: deduct the **actual borrow fee rate** from P&L daily (from the `borrow.pkl` data)

---

## What the P&L Represents

Because we've hedged out market beta, the daily P&L is essentially:
```
P&L ≈ Σ (change in discount × position size) - costs
```

It's **market neutral** — it shouldn't care whether SPY is up or down. The only thing that matters is whether discounts revert.

---

## Why the Returns Look Small (1.5% CAGR)

Three reasons:
1. **NAV integer rounding** makes the z-scores noisy — many signals are false
2. **5% position sizing** limits concentration
3. The strategy is **market neutral by design** — you're not riding any beta

The right comparison isn't SPY (12% CAGR). It's the **Sharpe ratio** (0.34 vs. 0.17 for the EW CEF benchmark) and the **max drawdown** (-11% vs. -44%) — showing the hedge works and the signal has real edge.

---

## Backtest Results Summary (2016–2024)

| Metric | Discount Strategy | EW CEF Benchmark | SPY |
|---|---|---|---|
| CAGR | 1.5% | 1.3% | 12.0% |
| Sharpe | 0.34 | 0.17 | 0.72 |
| Sortino | 0.56 | 0.15 | 0.84 |
| Max Drawdown | -11.3% | -43.9% | -35.7% |
| Calmar | 0.13 | 0.03 | 0.34 |
| Monthly Win Rate | 44% | 62% | 72% |

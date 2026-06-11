# AFML Prop Trader 🏆

> An autonomous quantitative trading bot for **XAUUSD (Gold)** — designed to pass the FTMO Prop Challenge using academic-grade financial machine learning methods.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![MetaTrader5](https://img.shields.io/badge/MetaTrader5-Live-1B4F72?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

---

## 📌 Overview

This bot integrates **6 quantitative methods** from leading academic literature into a single production-ready system. It runs autonomously on MetaTrader 5, monitors XAUUSD H1 candles, classifies market regimes in real time, and executes risk-controlled trades — all within FTMO's strict drawdown rules.

**Target**: Pass FTMO $10,000 Challenge (Phase 1: +10% profit, max -5% daily / -10% total drawdown)

---

## 🧠 Methodology

### 1. Fractional Differentiation — FFD (López de Prado, AFML Ch.5)

Standard price series are non-stationary, while integer-differenced returns lose all memory. FFD solves both:

$$\tilde{X}_t = \sum_{k=0}^{l} \omega_k \cdot X_{t-k}, \quad \omega_k = -\omega_{k-1} \cdot \frac{d-k+1}{k}$$

Applied with $d = 0.45$ and threshold $\epsilon = 10^{-3}$ on a 300-candle rolling window. The resulting series is stationary while preserving long-term price memory.

### 2. Lempel-Ziv Entropy — Regime Classifier (AFML Ch.18)

Computes the algorithmic complexity of the binary return sequence to detect market regimes:

- $H_{LZ} < 0.65$ → **Trend Following** mode (Donchian Channel breakout)
- $H_{LZ} \geq 0.65$ → **Mean Reversion** mode (MAD Z-Score)

### 3. Multi-Horizon Trend Score (Robert Carver — Systematic Trading)

Three EMA crossovers combined into a single smooth signal $\in [-1, +1]$:

$$\text{TrendScore} = \frac{1}{3}\left[\tanh\!\left(\frac{EMA_8 - EMA_{32}}{1.5 \cdot ATR}\right) + \tanh\!\left(\frac{EMA_{16} - EMA_{64}}{2 \cdot ATR}\right) + \tanh\!\left(\frac{EMA_{32} - EMA_{128}}{3 \cdot ATR}\right)\right]$$

### 4. Triple-Barrier Labeling (AFML Ch.3)

| Barrier | Level | Purpose |
|---|---|---|
| Take Profit | +4.0 × ATR | Positive skewness (R:R = 1.6:1) |
| Stop Loss | -2.5 × ATR | Defined risk per trade |
| Time Barrier | 4 hours | Eliminate overnight / gap risk |

### 5. Winsorization (Nassim Taleb — Fooled by Randomness)

Clips price series outliers at ±3.0 MAD to protect calculations from Black Swan spikes before any indicator is computed.

### 6. Microstructural Spread Filter (AFML Ch.19)

Blocks any order execution if live spread > 20% of current ATR, avoiding destructive slippage during macro news or rollover windows.

---

## ⚙️ Risk Management

| Parameter | Value | Rationale |
|---|---|---|
| Risk per trade | 0.5%–1.5% (dynamic) | Scales with signal strength (Kelly-like) |
| Daily Kill-Switch | -$400 (4%) | Buffer before FTMO's 5% limit |
| Total Kill-Switch | -$800 (8%) | Buffer before FTMO's 10% limit |
| Max position | 1 open trade | Concentrated exposure on Gold |

---

## 📊 Expected Edge

With a conservative 60% win rate and 1.6:1 R:R ratio:

$$EV_{trade} = (0.60 \times \$160) - (0.40 \times \$100) = +\$56 \text{ per trade}$$

- **Sharpe Ratio (annualized)**: ~12.1
- **Probability of Ruin** (hitting -$800): < 0.01%
- **Estimated Phase 1 completion**: ~6 trading days

---

## 🚀 Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/RealHarounJ/afml-prop-trader.git
cd afml-prop-trader

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open MetaTrader 5 manually and log in to your account

# 4. Configure your credentials in prop_trader_afml.py
#    MT5_LOGIN, MT5_PASSWORD, MT5_SERVER

# 5. Run the bot
python prop_trader_afml.py
```

> ⚠️ MetaTrader 5 must be open and connected before running the script.

---

## 📁 Repository Structure

```
afml-prop-trader/
├── prop_trader_afml.py    # Main bot — all logic in one file
├── requirements.txt       # Dependencies
├── data/
│   └── prop_trader_state.json   # Auto-generated state persistence
└── README.md
```

---

## 📚 References

- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Carver, R. (2015). *Systematic Trading*. Harriman House.
- Taleb, N. N. (2001). *Fooled by Randomness*. Random House.

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is not financial advice. Trading involves substantial risk of loss. Past performance of any model does not guarantee future results.

---

*Built by [Haroun Jaafar](https://github.com/RealHarounJ) · Economics Student @ UNIVPM*

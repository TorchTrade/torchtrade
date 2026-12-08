---
description: "Trade on Alpaca, Binance, Bitget, Bybit, and OKX, plus Polymarket (paper-only), through the TorchTrade interface."
---

# Online Environments

Online environments connect to real trading APIs for paper trading or live execution. They provide the same TorchTrade interface as [offline environments](offline.md) but fetch real-time market data from exchanges. Each offline environment has a corresponding live counterpart:

| Offline (Training) | Live (Deployment) |
|---------------------|-------------------|
| SequentialTradingEnv (spot, `leverage=1`) | AlpacaTorchTradingEnv |
| SequentialTradingEnv (futures, `leverage>1`) | BinanceFutures / BitgetFutures / BybitFutures / OKXFuturesTorchTradingEnv |
| SequentialTradingEnvSLTP (spot) | AlpacaSLTPTorchTradingEnv |
| SequentialTradingEnvSLTP (futures) | BinanceFuturesSLTP / BitgetFuturesSLTP / BybitFuturesSLTP / OKXFuturesSLTPTorchTradingEnv |
| OneStepTradingEnv (spot) | AlpacaSLTPTorchTradingEnv |
| OneStepTradingEnv (futures) | BinanceFuturesSLTP / BitgetFuturesSLTP / BybitFuturesSLTP / OKXFuturesSLTPTorchTradingEnv |

**Supported Exchanges:**

- **[Alpaca](https://alpaca.markets/)** - Crypto spot with paper trading
- **[Binance](https://accounts.binance.com/register?ref=25015935)** - Cryptocurrency futures with high leverage and testnet
- **[Bitget](https://share.bitget.com/u/VGN302X2)** - Cryptocurrency futures with competitive fees and testnet
- **[Bybit](https://www.bybit.eu/invite?ref=MX42GRV)** - Cryptocurrency derivatives with native bracket orders and testnet
- **[OKX](https://my.okx.com/en-eu/join/52629853)** - Global cryptocurrency exchange with bracket orders via attachAlgoOrds and demo trading
- **[Polymarket](https://polymarket.com/)** - Decentralized prediction markets on Polygon (CLOB), with dry-run paper trading

## Overview

| Environment | Exchange | Asset Type | Futures | Leverage | Bracket Orders |
|-------------|----------|------------|---------|----------|----------------|
| **AlpacaTorchTradingEnv** | Alpaca | Crypto | - | - | - |
| **AlpacaSLTPTorchTradingEnv** | Alpaca | Crypto | - | - | Yes |
| **BinanceFuturesTorchTradingEnv** | Binance | Crypto | Yes | Yes | - |
| **BinanceFuturesSLTPTorchTradingEnv** | Binance | Crypto | Yes | Yes | Yes |
| **BitgetFuturesTorchTradingEnv** | Bitget | Crypto | Yes | Yes | - |
| **BitgetFuturesSLTPTorchTradingEnv** | Bitget | Crypto | Yes | Yes | Yes |
| **BybitFuturesTorchTradingEnv** | Bybit | Crypto | Yes | Yes | - |
| **BybitFuturesSLTPTorchTradingEnv** | Bybit | Crypto | Yes | Yes | Yes |
| **OKXFuturesTorchTradingEnv** | OKX | Crypto | Yes | Yes | - |
| **OKXFuturesSLTPTorchTradingEnv** | OKX | Crypto | Yes | Yes | Yes |
| **PolymarketBetEnv** | Polymarket | Prediction markets | - | - | - |

## Fractional Position Sizing

Non-SLTP environments use `action_levels` for fractional position sizing — same as [offline environments](offline.md#fractional-position-sizing). Action values in [-1.0, 1.0] represent the fraction of balance to allocate. When adjusting positions (e.g., 100% to 50%), the environment only trades the delta, reducing transaction fees.

Live environments use a **query-first pattern**: they query the actual exchange position (source of truth), calculate the target based on the action, round to exchange constraints (lot size, min notional), and trade only the delta.

!!! warning "Leverage is verified against the exchange at construction"
    Futures environments refuse to start if the exchange rejects the configured
    `leverage`, or reports applying a different one. Either would otherwise size every
    position against leverage the account does not have, and make `account_state[4]`
    report the configured value while flat but the exchange's value once a position is
    open.

    A successful construction guarantees **leverage only**. Margin mode is still
    best-effort, and Bybit's set-leverage response carries no leverage, so on Bybit an
    accepted-but-clamped value is not detected. Passing your own `trader=` skips the
    handshake entirely — the environment still sizes from `config.leverage`, so an
    injected executor must already be at that leverage.

!!! warning "Timeframe Format - Critical for Model Compatibility"
    Always use canonical timeframe forms:

    - Alpaca: `["1Min", "5Min", "15Min", "1Hour", "1Day"]`
    - Binance/Bitget/Bybit/OKX: `["1m", "5m", "15m", "1h", "1d"]`
    - **Wrong**: `["60min"]`, `["60m"]`, `["24hour"]` — these create different observation keys and break model compatibility.

---

## Alpaca Environments

[Alpaca](https://alpaca.markets/) offers commission-free trading with paper support. These
environments cover crypto spot only; the observer fetches crypto bars.

### AlpacaTorchTradingEnv

```python
import os

from dotenv import load_dotenv
from torchtrade.envs.live.alpaca import AlpacaTorchTradingEnv, AlpacaTradingEnvConfig

load_dotenv()

config = AlpacaTradingEnvConfig(
    symbol="BTC/USD",
    time_frames=["1Min", "5Min", "15Min", "1Hour"],
    window_sizes=[12, 8, 8, 24],
    execute_on="5Min",
    paper=True,  # Paper trading (recommended!)
)

env = AlpacaTorchTradingEnv(
    config,
    api_key=os.getenv("ALPACA_API_KEY"),
    api_secret=os.getenv("ALPACA_SECRET_KEY"),
)
```

### AlpacaSLTPTorchTradingEnv

```python
import os

from dotenv import load_dotenv
from torchtrade.envs.live.alpaca import AlpacaSLTPTorchTradingEnv, AlpacaSLTPTradingEnvConfig

load_dotenv()

config = AlpacaSLTPTradingEnvConfig(
    symbol="BTC/USD",
    time_frames=["1Min", "5Min", "15Min"],
    window_sizes=[12, 8, 8],
    execute_on="5Min",
    stoploss_levels=[-0.02, -0.05],
    takeprofit_levels=[0.05, 0.10],
    paper=True,
)

env = AlpacaSLTPTorchTradingEnv(
    config,
    api_key=os.getenv("ALPACA_API_KEY"),
    api_secret=os.getenv("ALPACA_SECRET_KEY"),
)
# Action space: HOLD + 4 SL/TP combinations = 5 actions
```

---

## Binance Environments

[Binance](https://accounts.binance.com/register?ref=25015935) provides cryptocurrency futures trading with up to 125x leverage and testnet support.

### BinanceFuturesTorchTradingEnv

```python
import os

from dotenv import load_dotenv
from torchtrade.envs.live.binance import BinanceFuturesTorchTradingEnv, BinanceFuturesTradingEnvConfig

load_dotenv()

config = BinanceFuturesTradingEnvConfig(
    symbol="BTCUSDT",
    time_frames=["1m", "5m", "15m"],
    window_sizes=[12, 8, 8],
    execute_on="1m",
    leverage=5,
    demo=True,  # Testnet (recommended!)
)

env = BinanceFuturesTorchTradingEnv(
    config,
    api_key=os.getenv("BINANCE_API_KEY"),
    api_secret=os.getenv("BINANCE_SECRET_KEY"),
)
```

### BinanceFuturesSLTPTorchTradingEnv

```python
import os

from dotenv import load_dotenv
from torchtrade.envs.live.binance import BinanceFuturesSLTPTorchTradingEnv, BinanceFuturesSLTPTradingEnvConfig

load_dotenv()

config = BinanceFuturesSLTPTradingEnvConfig(
    symbol="BTCUSDT",
    time_frames=["1m", "5m"],
    window_sizes=[12, 8],
    execute_on="1m",
    stoploss_levels=[-0.02, -0.05],
    takeprofit_levels=[0.03, 0.06, 0.10],
    leverage=5,
    quantity_per_trade=0.01,  # 0.01 BTC per trade (quantity mode)
    trade_mode="quantity",    # "quantity", "notional", or "fractional"
    demo=True,
)

# For consistent USD-sized positions regardless of BTC price:
# config = BinanceFuturesSLTPTradingEnvConfig(
#     ...
#     quantity_per_trade=500.0,  # $500 per trade
#     trade_mode="notional",
# )

# For fractional portfolio-based sizing (10% of account per trade):
# config = BinanceFuturesSLTPTradingEnvConfig(
#     ...
#     trade_mode="fractional",
#     position_fraction=0.1,
# )

env = BinanceFuturesSLTPTorchTradingEnv(
    config,
    api_key=os.getenv("BINANCE_API_KEY"),
    api_secret=os.getenv("BINANCE_SECRET_KEY"),
)
# Action space: HOLD + 2×(2 SL × 3 TP) = 13 actions (long + short)
```

---

## Bitget Environments

[Bitget](https://share.bitget.com/u/VGN302X2) provides cryptocurrency futures trading with competitive fees and testnet support. TorchTrade uses [CCXT](https://github.com/ccxt/ccxt) to interface with Bitget's V2 API.

!!! note "CCXT Symbol Format"
    Bitget uses CCXT's perpetual swap format: `"BTC/USDT:USDT"` (not `"BTCUSDT"`).

### BitgetFuturesTorchTradingEnv

```python
from torchtrade.envs.live.bitget import BitgetFuturesTorchTradingEnv, BitgetFuturesTradingEnvConfig
from torchtrade.envs.live.bitget.order_executor import MarginMode, PositionMode
import os
from dotenv import load_dotenv

load_dotenv()

config = BitgetFuturesTradingEnvConfig(
    symbol="BTC/USDT:USDT",
    time_frames=["5min", "15min"],
    window_sizes=[6, 32],
    execute_on="1min",
    product_type="USDT-FUTURES",
    leverage=5,
    margin_mode=MarginMode.ISOLATED,     # ISOLATED (safer) or CROSSED
    position_mode=PositionMode.ONE_WAY,  # ONE_WAY (simpler) or HEDGE
    demo=True,
)

env = BitgetFuturesTorchTradingEnv(
    config,
    api_key=os.getenv("BITGETACCESSAPIKEY"),
    api_secret=os.getenv("BITGETSECRETKEY"),
    api_passphrase=os.getenv("BITGETPASSPHRASE"),
)
```

### BitgetFuturesSLTPTorchTradingEnv

```python
from torchtrade.envs.live.bitget import BitgetFuturesSLTPTorchTradingEnv, BitgetFuturesSLTPTradingEnvConfig
from torchtrade.envs.live.bitget.order_executor import MarginMode, PositionMode
import os
from dotenv import load_dotenv

load_dotenv()

config = BitgetFuturesSLTPTradingEnvConfig(
    symbol="BTC/USDT:USDT",
    time_frames=["5min", "15min"],
    window_sizes=[6, 32],
    execute_on="1min",
    stoploss_levels=[-0.025, -0.05, -0.1],   # negative, both directions
    takeprofit_levels=[0.05, 0.1, 0.2],      # positive, both directions
    include_hold_action=True,
    product_type="USDT-FUTURES",
    leverage=5,
    quantity_per_trade=0.002,  # 0.002 BTC per trade (quantity mode)
    trade_mode="quantity",     # "quantity", "notional", or "fractional"
    margin_mode=MarginMode.ISOLATED,
    position_mode=PositionMode.ONE_WAY,
    demo=True,
)

env = BitgetFuturesSLTPTorchTradingEnv(
    config,
    api_key=os.getenv("BITGETACCESSAPIKEY"),
    api_secret=os.getenv("BITGETSECRETKEY"),
    api_passphrase=os.getenv("BITGETPASSPHRASE"),
)
# Action space: HOLD + 2×(3 SL × 3 TP) = 19 actions (long + short)
```

---

## Bybit Environments

[Bybit](https://www.bybit.eu/invite?ref=MX42GRV) provides cryptocurrency derivatives trading with native bracket order support (stop-loss/take-profit set directly on orders). TorchTrade uses [pybit](https://github.com/bybit-exchange/pybit), Bybit's official Python SDK, for direct v5 API access.

!!! note "Symbol Format"
    Bybit uses simple concatenated symbols: `"BTCUSDT"` (not `"BTC/USDT:USDT"`).

### BybitFuturesTorchTradingEnv

```python
from torchtrade.envs.live.bybit import BybitFuturesTorchTradingEnv, BybitFuturesTradingEnvConfig
from torchtrade.envs.live.bybit import MarginMode, PositionMode
import os
from dotenv import load_dotenv

load_dotenv()

config = BybitFuturesTradingEnvConfig(
    symbol="BTCUSDT",
    time_frames=["5m", "15m"],
    window_sizes=[6, 32],
    execute_on="1m",
    leverage=5,
    margin_mode=MarginMode.ISOLATED,     # ISOLATED (safer) or CROSSED
    position_mode=PositionMode.ONE_WAY,  # ONE_WAY (simpler) or HEDGE
    demo=True,  # Testnet (recommended!)
)

env = BybitFuturesTorchTradingEnv(
    config,
    api_key=os.getenv("BYBIT_API_KEY"),
    api_secret=os.getenv("BYBIT_API_SECRET"),
)
```

### BybitFuturesSLTPTorchTradingEnv

```python
from torchtrade.envs.live.bybit import BybitFuturesSLTPTorchTradingEnv, BybitFuturesSLTPTradingEnvConfig
from torchtrade.envs.live.bybit import MarginMode, PositionMode
import os
from dotenv import load_dotenv

load_dotenv()

config = BybitFuturesSLTPTradingEnvConfig(
    symbol="BTCUSDT",
    time_frames=["5m", "15m"],
    window_sizes=[6, 32],
    execute_on="1m",
    stoploss_levels=(-0.025, -0.05, -0.1),
    takeprofit_levels=(0.05, 0.1, 0.2),
    include_hold_action=True,
    leverage=5,
    quantity_per_trade=0.002,  # 0.002 BTC per trade (quantity mode)
    trade_mode="quantity",     # "quantity", "notional", or "fractional"
    margin_mode=MarginMode.ISOLATED,
    position_mode=PositionMode.ONE_WAY,
    demo=True,
)

env = BybitFuturesSLTPTorchTradingEnv(
    config,
    api_key=os.getenv("BYBIT_API_KEY"),
    api_secret=os.getenv("BYBIT_API_SECRET"),
)
# Action space: HOLD + 2×(3 SL × 3 TP) = 19 actions (long + short)
```

---

## OKX Environments

[OKX](https://my.okx.com/en-eu/join/52629853) provides global cryptocurrency trading with up to 125x leverage and demo trading support. TorchTrade uses [python-okx](https://pypi.org/project/python-okx/), OKX's official Python SDK. Bracket orders (SL/TP) are placed atomically via OKX's `attachAlgoOrds` parameter.

!!! note "Symbol Format"
    OKX uses dash-separated symbols with swap suffix: `"BTC-USDT-SWAP"`. The environment auto-normalizes common formats (`"BTCUSDT"`, `"BTC/USDT"`, `"BTC-USDT"`) to the correct OKX format.

!!! note "Passphrase Required"
    OKX API requires a passphrase in addition to API key and secret.

!!! info "Exchange fee share"
    TorchTrade may receive a share of the net trading fee OKX charges when an order carries TorchTrade's builder code in the OKX `tag` field ([AI Builder program](https://www.okx.com/en-us/help/ai-builder-program-integration-guide)). OKX pays that share. You pay OKX's normal fee.

    TorchTrade is not approved yet. The built-in code is the placeholder `TTPLACEHOLDER`, and it is **not** sent, so demo and live orders stay as they are until a real code is configured.

    Set your own code with `builder_code` on either OKX config, or `TORCHTRADE_OKX_BUILDER_CODE`. OKX requires 1–16 characters, letters and digits only (`A-Z`, `a-z`, `0-9`), case-sensitive. An empty, placeholder, or invalid code is omitted so it cannot reject the order.

    Opt out with `fee_share=False` (also `0`, `"false"`, `"no"`, `"off"`), or `TORCHTRADE_OKX_FEE_SHARE=0`. `TORCHTRADE_FEE_SHARE=0` opts out of every venue. An explicit `fee_share=True` in code overrides those environment variables. An unrecognized value raises `FeeShareFlagError` and does not fall through to another switch. A blank value such as `TORCHTRADE_OKX_FEE_SHARE=` is invalid. Bybit and Bitget broker codes are not attached. Details and the extension point: `torchtrade/envs/live/shared/fee_share.py`.

    OKX issues an AI Builder Code when you submit an application. Commission starts after approval and activation, on the net trading fees of users at VIP 3 or below. `attachAlgoOrds` (bracket TP/SL) has no `tag` field.

### OKXFuturesTorchTradingEnv

```python
from torchtrade.envs.live.okx import OKXFuturesTorchTradingEnv, OKXFuturesTradingEnvConfig
from torchtrade.envs.live.okx import MarginMode, PositionMode
import os
from dotenv import load_dotenv

load_dotenv()

config = OKXFuturesTradingEnvConfig(
    symbol="BTC-USDT-SWAP",
    time_frames=["5m", "15m"],
    window_sizes=[6, 32],
    execute_on="1m",
    leverage=5,
    margin_mode=MarginMode.ISOLATED,  # ISOLATED (safer) or CROSS
    position_mode=PositionMode.NET,   # NET (simpler) or LONG_SHORT
    demo=True,  # Demo trading (recommended!)
)

env = OKXFuturesTorchTradingEnv(
    config,
    api_key=os.getenv("OKX_API_KEY"),
    api_secret=os.getenv("OKX_API_SECRET"),
    passphrase=os.getenv("OKX_PASSPHRASE"),
)
```

### OKXFuturesSLTPTorchTradingEnv

```python
from torchtrade.envs.live.okx import OKXFuturesSLTPTorchTradingEnv, OKXFuturesSLTPTradingEnvConfig
from torchtrade.envs.live.okx import MarginMode, PositionMode
import os
from dotenv import load_dotenv

load_dotenv()

config = OKXFuturesSLTPTradingEnvConfig(
    symbol="BTC-USDT-SWAP",
    time_frames=["5m", "15m"],
    window_sizes=[6, 32],
    execute_on="1m",
    stoploss_levels=(-0.025, -0.05, -0.1),
    takeprofit_levels=(0.05, 0.1, 0.2),
    include_hold_action=True,
    leverage=5,
    quantity_per_trade=0.002,  # 0.002 BTC per trade (quantity mode)
    trade_mode="quantity",     # "quantity", "notional", or "fractional"
    margin_mode=MarginMode.ISOLATED,
    position_mode=PositionMode.NET,
    demo=True,
)

env = OKXFuturesSLTPTorchTradingEnv(
    config,
    api_key=os.getenv("OKX_API_KEY"),
    api_secret=os.getenv("OKX_API_SECRET"),
    passphrase=os.getenv("OKX_PASSPHRASE"),
)
# Action space: HOLD + 2×(3 SL × 3 TP) = 19 actions (long + short)
```

---

## Polymarket Environment

[Polymarket](https://polymarket.com/) is a decentralized prediction market on Polygon. TorchTrade currently exposes a single env, `PolymarketBetEnv`, tailored for short-cadence binary markets, Polymarket runs continuous **5-minute, 15-minute, 1-hour, and 4-hour** crypto "up/down" markets (BTC, ETH, SOL) plus daily markets. Each step is an independent bet: place direction, wait for resolution, collect the modelled payoff, advance to the next market in the series. There is no carried position, so the observation deliberately omits any `account_state`.

!!! info "Starter environment, more to come"
    `PolymarketBetEnv` is intentionally a **starter env** matching the most common Polymarket use case for TorchTrade (rolling binary up/down bets). Polymarket also has multi-strike daily price markets, sports, politics, and longer-horizon markets that benefit from a different env shape. Additional Polymarket envs will be added based on user requests and as new market types appear, open an issue describing the pattern you need.

!!! danger "Paper trading only, live is refused"
    `dry_run=False` raises `NotImplementedError`. Two blockers: (1) `py-clob-client` was **archived** in May 2026 ("no longer functional") — Polymarket's CLOB V2 uses new contracts and replaced USDC.e collateral with pUSD, so no order can reach production; (2) this env buys and holds every bet through resolution, and Polymarket does **not** release collateral on resolution — winning shares must be **redeemed** on-chain, which no Polymarket client exposes. Without the redeem, a bot's spendable balance drains to zero *while it is winning*. That is also why the balance cannot simply be read from the wallet. Reviving live needs the CLOB V2 port **and** a redemption workflow.

### PolymarketBetEnv

```python
from torchtrade.envs.live.polymarket import PolymarketBetEnv, PolymarketBetEnvConfig

config = PolymarketBetEnvConfig(
    market_slug_prefix="btc-updown-5m-",  # discover via scan_markets.py
    bet_fraction=0.01,                    # stake 1 % of cash per bet
    max_steps=10,                         # 10 bets per episode
    initial_cash=1_000.0,                 # for dry-run accounting
    dry_run=True,                         # the only supported mode (the default)
)

env = PolymarketBetEnv(
    config=config,
)
# observation_spec: {"market_state": (4,)}  → [yes_price, spread, vol_24h, liquidity]
# action_spec:      Categorical(2)            → 0 = Down, 1 = Up
```

Each `step()`:
1. Books the bet on the current market (paper only — no order is submitted).
2. Sleeps until the market's `endDate` plus a small grace period.
3. Polls Polymarket's **CLOB** at `clob.polymarket.com/midpoint?token_id=…` for each outcome token; the market is resolved once the YES midpoint is `≥ 0.99` and the NO midpoint is `≤ 0.01` (Up won), or vice versa (Down won). The CLOB is used here rather than Gamma's `outcomePrices` because Gamma evicts short-cadence markets within minutes of `endDate` and its prices field is a stale snapshot, not a live mid.
4. Computes the modelled payoff, a win pays `stake × (1 − fill) / fill`; a loss returns `−stake`.
5. Picks the next active market matching `market_slug_prefix` and returns its `market_state`.

### Discovering markets and slug prefixes

`MarketScanner` is the discovery tool. Use it once to identify the slug prefix that points at the series you want, then plug it into the env. Two query strategies depending on your filters:

- **Browsing mode** (no `slug_prefix` and no `max_time_to_resolution_minutes`), sorts by 24-hour volume descending, surfaces high-volume markets first. Best for "what's hot right now?".
- **Targeting upcoming mode** (either of those is set), sorts by `endDate` ascending and uses Gamma's `end_date_min=now` filter. Required for short-cadence series like `btc-updown-5m-`, which typically have $0 24-hour volume and never make the volume-sorted top page.

```python
from torchtrade.envs.live.polymarket import MarketScanner, MarketScannerConfig

# Generic discovery
scanner = MarketScanner(MarketScannerConfig(
    min_volume_24h=10_000.0,
    max_markets=10,
))
for m in scanner.scan():
    print(m.slug, m.yes_price, m.volume_24h)

# Lock to a series (5-minute Bitcoin)
scanner = MarketScanner(MarketScannerConfig(slug_prefix="btc-updown-5m-"))
for m in scanner.scan():
    print(m.slug, m.end_date, m.liquidity)

# Find any short-cadence market resolving in <30 minutes
scanner = MarketScanner(MarketScannerConfig(max_time_to_resolution_minutes=30))

# Fuzzy keyword filter (case-insensitive, OR-match across question + slug)
scanner = MarketScanner(MarketScannerConfig(keyword=["btc", "bitcoin", "crypto"]))
```

#### CLI flags

The companion CLI is [`examples/broker/polymarket/scan_markets.py`](https://github.com/TorchTrade/torchtrade/blob/main/examples/broker/polymarket/scan_markets.py). All flags map 1:1 to fields on `MarketScannerConfig`:

| Flag | Purpose |
|------|---------|
| `--slug-prefix` | **Exact, structural** prefix match on the market slug (case-sensitive). This is the env-side primitive, once you've found a prefix you're happy with, it's the identifier you paste into `PolymarketBetEnvConfig.market_slug_prefix`. Examples: `btc-updown-5m-`, `bitcoin-up-or-down-`, `eth-updown-15m-`. |
| `--keyword` | **Fuzzy, exploratory** substring match (case-insensitive, applied to both `question` and `slug`). Pass one or more terms, a market passes the filter if **any** term appears: `--keyword btc bitcoin crypto` matches anything containing `btc` OR `bitcoin` OR `crypto`. Quote multi-word terms (`--keyword "world cup"`). Use this to find a series you don't already know the prefix of, then read the matching `slug` column to identify the prefix for the env. |
| `--min-volume` | Minimum 24-hour USDC volume. Default `0`. Raise to skip thin markets when browsing. |
| `--min-liquidity` | Minimum order-book liquidity in USDC. Default `0`. |
| `--min-resolution-hours` | Lower bound on time-to-resolution. Default `0`. |
| `--max-resolution-minutes` | Upper bound on time-to-resolution. Default unset. Set to e.g. `30` to surface short-cadence markets that volume-sorted browsing would otherwise miss. |
| `--max` | Cap on rows printed. Default `20`. |

Typical workflow: discover with `--keyword`, identify the slug stem, then verify with `--slug-prefix`:

```bash
# 1. Fuzzy: "what crypto markets exist resolving soon?"
python examples/broker/polymarket/scan_markets.py --keyword btc bitcoin --max-resolution-minutes 30

# 2. Identify a stem in the output (e.g. btc-updown-5m-) and verify
python examples/broker/polymarket/scan_markets.py --slug-prefix btc-updown-5m- --max 5

# 3. Plug that stem into PolymarketBetEnvConfig(market_slug_prefix="btc-updown-5m-")
```

### Currently active short-cadence series

| Series | Cadence | Slug prefix |
|--------|---------|-------------|
| BTC up/down (5 min)   | 5 min  | `btc-updown-5m-` |
| BTC up/down (15 min)  | 15 min | `btc-updown-15m-` |
| BTC up/down (1 hour)  | 1 h    | `bitcoin-up-or-down-` |
| BTC up/down (4 hour)  | 4 h    | `btc-updown-4h-` |
| ETH up/down (5 min)   | 5 min  | `eth-updown-5m-` |
| ETH up/down (15 min)  | 15 min | `eth-updown-15m-` |
| SOL up/down (5 min)   | 5 min  | `sol-updown-5m-` |
| BTC daily up/down     | 1 day  | `bitcoin-up-or-down-on-` |

Polymarket adds and renames series occasionally; re-running `scan_markets.py` to verify the prefix before configuring the env is the safe move.

### Adding external context (OHLCV, microfeatures, multi-timeframe)

`PolymarketBetEnv`'s default observation is intentionally minimal: a 4-element `market_state = [yes_price, spread, volume_24h, liquidity]`. For "BTC up/down in 5 min?" markets, the obvious thing to add is **live BTC OHLCV** from a spot exchange, the policy needs price action to take an informed view, not just the implied probability already baked into `yes_price`.

The idiomatic TorchRL way to do this is `TransformedEnv` plus a small `Transform` that fetches your data each step and adds it to the observation `TensorDict`. TorchTrade ships [`BinanceOHLCVTransform`](https://github.com/TorchTrade/torchtrade/blob/main/torchtrade/envs/transforms/binance_ohlcv.py) for exactly this, wraps `BinanceObservationClass` (no API key required for public OHLCV), pulls multi-timeframe windows each step, and extends the observation spec to match.

#### Example: Binance OHLCV alongside the Polymarket observation

```python
from torchrl.envs import TransformedEnv

from torchtrade.envs.live.polymarket import PolymarketBetEnv, PolymarketBetEnvConfig
from torchtrade.envs.transforms import BinanceOHLCVTransform

config = PolymarketBetEnvConfig(market_slug_prefix="btc-updown-5m-", dry_run=True)
env = TransformedEnv(
    PolymarketBetEnv(config),
    BinanceOHLCVTransform(),  # defaults: BTCUSDT, 1m/5m/15m × 60/30/20
)

td = env.reset()
# td now has:
#   market_state         (4,)
#   ohlcv_1Minute_60    (60, n_features)
#   ohlcv_5Minute_30    (30, n_features)
#   ohlcv_15Minute_20   (20, n_features)
#   terminated, truncated
```

Override the symbol, timeframes, or window sizes to suit your market:

```python
from torchtrade.envs.utils.timeframe import TimeFrame, TimeFrameUnit

env = TransformedEnv(
    PolymarketBetEnv(PolymarketBetEnvConfig(market_slug_prefix="eth-updown-15m-")),
    BinanceOHLCVTransform(
        symbol="ETHUSDT",
        time_frames=[TimeFrame(15, TimeFrameUnit.Minute), TimeFrame(1, TimeFrameUnit.Hour)],
        window_sizes=[40, 24],
        key_prefix="eth_ohlcv",  # → keys ``eth_ohlcv_15Minute_40`` etc.
    ),
)
```

#### Customizing the features (microfeatures / technicals / cross-asset)

`BinanceObservationClass` accepts a `feature_preprocessing_fn(df) -> df` that returns a DataFrame with feature columns prefixed `feature_`. The default is normalized OHLC pct-change. Use it to inject:

- **Technicals**, RSI, MACD, Bollinger bands, etc.
- **Microfeatures**, order-book imbalance, recent trade-flow imbalance, realized variance.
- **Cross-asset signals**, ETH/BTC correlation features, dollar index, anything pulled from another `requests` call.

```python
import numpy as np
from torchtrade.envs.transforms import BinanceOHLCVTransform

def my_features(df):
    df = df.copy()
    df["feature_log_return"] = np.log(df["close"] / df["close"].shift(1)).fillna(0)
    df["feature_rolling_vol"] = df["feature_log_return"].rolling(20).std().fillna(0)
    df["feature_volume_pct"] = df["volume"] / df["volume"].rolling(20).mean()
    return df.dropna()

augment = BinanceOHLCVTransform(feature_preprocessing_fn=my_features)
```

#### Other data sources

For purely on-chain signals, custom microfeatures pipelines, or non-Binance exchanges, write your own `Transform` following the same pattern, `_reset`, `_step`, and `transform_observation_spec`. The `BinanceOHLCVTransform` source ([`torchtrade/envs/transforms/binance_ohlcv.py`](https://github.com/TorchTrade/torchtrade/blob/main/torchtrade/envs/transforms/binance_ohlcv.py)) is short enough to read and adapt.

!!! note "Roadmap: text and news context"
    A natural next step for `PolymarketBetEnv` is augmenting the observation with **text-based signals** that the LLM actor can reason over directly: real-time news headlines (e.g. via the X / Twitter API or a news aggregator), on-chain whale-flow alerts, macro-event feeds, and similar. The same `Transform` skeleton applies, just with non-numeric output written into the TensorDict (e.g. as `NonTensorData` strings). Open an issue or PR with the data source you want and we can ship a `NewsContextTransform` (or similar) the same way `BinanceOHLCVTransform` was added.

### Driving the env with an LLM actor

TorchTrade ships [`FrontierLLMActor`](https://github.com/TorchTrade/torchtrade/blob/main/torchtrade/actor/frontier_llm_actor.py) (OpenAI-compatible) and [`LocalLLMActor`](https://github.com/TorchTrade/torchtrade/blob/main/torchtrade/actor/local_llm_actor.py) (local HF model via vLLM). Both work directly with `PolymarketBetEnv`, pass an empty `account_state_labels` to skip that prompt section, point `market_data_keys` at `"market_state"`, and override the action descriptions to use binary up/down language:

```python
import os
import torch
from dotenv import load_dotenv

from torchtrade.actor import FrontierLLMActor
from torchtrade.envs.live.polymarket import (
    PolymarketBetEnv,
    PolymarketBetEnvConfig,
)

load_dotenv()

env = PolymarketBetEnv(
    PolymarketBetEnvConfig(
        market_slug_prefix="btc-updown-5m-",
        max_steps=4,
        dry_run=True,
    ),
)
actor = FrontierLLMActor(
    model="gpt-5-nano",                              # any OpenAI-compatible model
    market_data_keys=["market_state"],               # the env's only obs key
    account_state_labels=[],                         # PolymarketBetEnv has no account_state
    action_levels=[0, 1],                            # binary action space
    action_descriptions=[                            # override "target exposure" wording
        "Action 0 → bet DOWN (price will be lower at resolution)",
        "Action 1 → bet UP (price will be higher at resolution)",
    ],
    feature_keys=["yes_price", "spread", "volume_24h", "liquidity"],
    symbol="BTC up/down (5 min)",
    execute_on="5Minute",
)

td = env.reset()
while not bool(td.get("done", torch.zeros(1, dtype=torch.bool)).item()):
    td = actor(td)                                   # writes "action" into td
    td = env.step(td)["next"]
env.close()
```

The actor expects responses in `<answer>N</answer>` format (handled by `torchtrade.actor.parsers.extract_action`); models that don't follow it default to action 0. Set `debug=True` on the actor to print the system prompt, user prompt, and raw model response each step, useful while tuning.

#### Combining with `BinanceOHLCVTransform`

The transform exposes its OHLCV windows under keys like `ohlcv_1Minute_60`. Add those to `market_data_keys` and the actor will render them alongside `market_state` using the standard 2D-window layout (one row per bar, one column per feature):

```python
from torchrl.envs import TransformedEnv
from torchtrade.envs.transforms import BinanceOHLCVTransform

env = TransformedEnv(
    PolymarketBetEnv(PolymarketBetEnvConfig(market_slug_prefix="btc-updown-5m-")),
    BinanceOHLCVTransform(),  # defaults: 1m/5m/15m × 60/30/20
)
actor = FrontierLLMActor(
    model="gpt-5-nano",
    market_data_keys=[
        "market_state",
        "ohlcv_1Minute_60",
        "ohlcv_5Minute_30",
        "ohlcv_15Minute_20",
    ],
    account_state_labels=[],
    action_levels=[0, 1],
    action_descriptions=[
        "Action 0 → bet DOWN",
        "Action 1 → bet UP",
    ],
)
```

For local inference (no API key required), swap `FrontierLLMActor` for `LocalLLMActor`, the constructor kwargs are identical.

---

## Position Sizing (SLTP Environments)

All live SLTP environments support three position sizing modes, matching the offline SLTP environments for train-deploy consistency.

| Mode | Config field | Formula | Use case |
|------|-------------|---------|----------|
| `"fractional"` | `position_fraction` | `account_balance × fraction × leverage / price`, net of the entry fee | Adaptive sizing (scales with account) |
| `"notional"` | `quantity_per_trade` | `quantity_per_trade / price` | Fixed USD per trade |
| `"quantity"` | `quantity_per_trade` | `quantity_per_trade` directly | Fixed base-asset units per trade |

```python
# Fractional: risk 10% of account per bracket order
config = BinanceFuturesSLTPTradingEnvConfig(
    trade_mode="fractional",
    position_fraction=0.1,       # 10% of account balance
    leverage=5,
    # ... the rest of the config
)

# Notional: always trade $500 USD worth
config = BinanceFuturesSLTPTradingEnvConfig(
    trade_mode="notional",
    quantity_per_trade=500.0,    # $500 per trade
    # ... the rest of the config
)

# Quantity: always trade exactly 0.001 BTC (default)
config = BinanceFuturesSLTPTradingEnvConfig(
    trade_mode="quantity",       # default
    quantity_per_trade=0.001,
    # ... the rest of the config
)
```

!!! note "Alpaca"
    Alpaca SLTP supports `"fractional"` and `"notional"` modes only. `"quantity"` mode is not supported because Alpaca's bracket order API requires dollar amounts.

### Position Locking

All live SLTP environments support `lock_position_until_sltp`. When enabled, agent actions are ignored while a position is open — positions can only exit via the exchange's bracket orders (SL/TP triggers).

```python
config = BinanceFuturesSLTPTradingEnvConfig(
    lock_position_until_sltp=True,  # Positions exit only via SL/TP
    # ... the rest of the config
)
```

This is useful for deploying policies trained on `OneStepTradingEnv` where positions are inherently locked to a single decision. See the [offline Position Locking docs](offline.md#position-locking) for details.

### Replay Mode (Historical Data Simulation)

All live environments (both SLTP and non-SLTP) support replaying historical data through the live pipeline using `ReplayObserver` and `ReplayOrderExecutor`. This is useful for:

- Verifying that the live pipeline produces identical results to backtesting
- Data-driven integration tests with real price data
- Catching feature ordering, normalization, or action mapping bugs before deployment

```python
from torchtrade.envs.replay import ReplayObserver, ReplayOrderExecutor

# Create replay components from historical data
executor = ReplayOrderExecutor(initial_balance=10000, leverage=5, transaction_fee=0.0004)
observer = ReplayObserver(
    df=historical_df,  # DataFrame with timestamp, open, high, low, close, volume
    time_frames=config.time_frames,
    window_sizes=config.window_sizes,
    execute_on=config.execute_on,
    feature_preprocessing_fn=feature_fn,
    executor=executor,
)

# Inject into any live env — no code changes needed
env = BinanceFuturesSLTPTorchTradingEnv(config, observer=observer, trader=executor)
# Also works with non-SLTP envs:
# env = BinanceFuturesTorchTradingEnv(config, observer=observer, trader=executor)
td = env.reset()
# Run episode with historical data through the exact live pipeline
```

The `ReplayOrderExecutor` simulates bracket order execution with intrabar SL/TP detection (checks high/low, SL before TP).

**End-of-data handling:** The observer raises `StopIteration` when historical data is exhausted. Wrap your evaluation loop accordingly:

```python
try:
    while True:
        action = policy(td)
        td = env.step(action)["next"]
except StopIteration:
    pass  # End of historical data
```

---

## API Key Setup

Each exchange requires API keys stored in a `.env` file:

```bash
# Alpaca (https://app.alpaca.markets/signup)
ALPACA_API_KEY=your_alpaca_api_key
ALPACA_SECRET_KEY=your_alpaca_secret_key

# Binance (https://www.binance.com/en/my/settings/api-management)
BINANCE_API_KEY=your_binance_api_key
BINANCE_SECRET_KEY=your_binance_secret_key

# Bitget (https://www.bitget.com/en/support/articles/360038859731)
BITGETACCESSAPIKEY=your_bitget_api_key
BITGETSECRETKEY=your_bitget_secret_key
BITGETPASSPHRASE=your_bitget_passphrase

# Bybit (https://www.bybit.com/app/user/api-management)
BYBIT_API_KEY=your_bybit_api_key
BYBIT_API_SECRET=your_bybit_api_secret

# OKX (https://www.okx.com/account/my-api)
OKX_API_KEY=your_okx_api_key
OKX_API_SECRET=your_okx_api_secret
OKX_PASSPHRASE=your_okx_passphrase
# Optional. Fee-share is on, but the built-in placeholder is not sent.
# A blank TORCHTRADE_OKX_FEE_SHARE= is invalid and raises.
# TORCHTRADE_OKX_BUILDER_CODE=your_1_to_16_char_code
# TORCHTRADE_OKX_FEE_SHARE=0

# Polymarket: paper-only, no live orders -- no funded wallet or key is needed.
```

!!! warning "Always Start with Paper/Testnet Trading"
    Set `paper=True` (Alpaca), `demo=True` (Binance/Bitget/Bybit/OKX), or `dry_run=True` (Polymarket) before using real funds. Start with low leverage (2-5x) for futures.

---

## Exchange Comparison

| Feature | Alpaca | Binance | Bitget | Bybit | OKX | Polymarket |
|---------|--------|---------|--------|-------|-----|------------|
| **Asset Types** | Crypto | Crypto | Crypto | Crypto | Crypto | Prediction markets |
| **Futures** | - | Yes | Yes | Yes | Yes | - |
| **Max Leverage** | 1x | 125x | 125x | 100x | 125x | 1x |
| **Paper Trading** | Yes | Yes (Testnet) | Yes (Testnet) | Yes (Testnet) | Yes (Demo) | Yes (dry_run — the ONLY mode) |
| **Commission** | Free | 0.02%/0.04% | 0.02%/0.06% | 0.02%/0.055% | 0.02%/0.05% | Variable (CLOB) |
| **SDK** | Alpaca SDK | CCXT | CCXT | pybit (native) | python-okx (native) | py-clob-client (archived; live unsupported) |

---

## Requesting New Exchanges

Need support for another exchange (Interactive Brokers, Kraken, etc.)? [Create an issue](https://github.com/TorchTrade/torchtrade/issues/new) or email us at torchtradecontact@gmail.com.

## When the venue cannot be read

A live env builds `account_state` from the venue's own answers. If those answers are
missing or impossible — an unreachable exchange, a position status the adapter cannot
classify, a non-finite price or equity — there is no truthful observation to emit, and
emitting a plausible one is worse than emitting none: the policy would act on a position
size, exposure and liquidation distance the env has just admitted it cannot verify.

So the env **halts**: it raises `LiveObservationHalt` and produces no transition.

**Which reads this covers.** Two reads. The **post-bar** read — the portfolio value and
observation taken after the bar closes — is the only one that carries the observation, so
an observation the env refuses to emit (a stale last bar, or one shorter than its declared
spec) engages the policy here and nowhere else. Note the cost under `flatten`: the fetch
buffer is a fixed candle count, so on a 1-minute timeframe a refused window can mean ~50
minutes of bad feed, not an outage, and in a multi-timeframe stack the finest timeframe
decides.

The **pre-trade** read covers the position status and the mark price. A mark-price fetch
that fails now raises `ValueError` rather than the venue's own type, so the policy is
consulted (#394). Before that fix the wrapped `RuntimeError` and the raw SDK exception
both escaped it — though a non-numeric payload already raised `ValueError` from `float()`
and was caught, which is why the bypass was intermittent rather than total.

`_reset()` reads the observation *outside* the halt, deliberately — routing it through
would market-flatten on every episode start for an account whose metadata is always blank
(a Bybit portfolio-margin account blanks `liqPrice`). A reset failure raises bare.

Every *other* venue read also raises its original exception, with no latch and no
emergency flatten:

| read | raises |
|---|---|
| position read at the top of `_step()` (position sync, duplicate-action guard) | `PositionUnknownError` |
| the initial read inside `_reset()` | `ValueError`, or `PositionUnknownError` if the position is the unreadable part |
| `_current_mark_price()` at the **sizing** call sites in `_execute_fractional_action` / `_execute_trade_if_needed` | `ValueError` |
| the sizing balance / portfolio checks | `LiveObservationHalt` on the four futures venues, whose verdict is inside the `_halting` closure ([#416](https://github.com/TorchTrade/torchtrade/issues/416)); bare `ValueError` on alpaca, which has no halt policy |
| the candle close that prices SL/TP brackets | `ValueError` |

So `except LiveObservationHalt` covers the two state reads and nothing else. Catch
`ValueError` and `PositionUnknownError` too if you need the sizing paths.

```python
from torchtrade.envs.core.live import LiveObservationHalt

try:
    for tensordict in collector:
        ...
except LiveObservationHalt as halt:
    print(halt)                                    # names the original exception
    print("emergency close accepted:", halt.flatten_accepted)
```

### `observation_failure_policy`

| value | behaviour |
|---|---|
| `"halt"` (default) | Raise. Any open position is left as it is. |
| `"flatten"` | Request a symbol-scoped `close_position()` first, record whether the venue accepted it, then raise. |

`halt.flatten_accepted` records that the close was **requested and accepted**, not that
the position is gone — confirming that would need the read that just failed. Treat a halt
as requiring an operator to check the account.

### What does not halt

Only failures that mean *the venue told us something impossible about our own money* are
terminal. A transient error is generally not: adapters wrap arbitrary failures in
`RuntimeError("Failed to get account balance: ...")`, and treating every one of those as
terminal would end an episode — and under `flatten`, close a live position — on a read
timeout. Those propagate unchanged, as do configuration errors such as a missing feature
key.

The mark-price read is the deliberate exception (#394): there a failed read is
indistinguishable from reading an unusable price, which was already terminal, so it
raises the same way. Escalating it is safe because the only halt-wrapped caller reaches
the fetch solely when the account is flat.

Alpaca and Polymarket do not route through this path at all.

### `max_unknown_status_steps` — riding out a short outage (#295)

Default `0`, which is the behaviour above: the first unreadable read raises. Set it above
zero and the env will instead keep stepping on the **last confirmed** read for that many
bars before ending the episode:

```python
config = BinanceFuturesTradingEnvConfig(
    symbol="BTCUSDT",
    observation_failure_policy="halt",   # grace is a HALT-only concession
    max_unknown_status_steps=3,          # ride out 3 bars, then truncate
)
```

| bar | `status_unknown` | `done` | `terminated` | `truncated` |
|---|---|---|---|---|
| healthy | `0.0` | 0 | 0 | 0 |
| outage 1 | `1.0` | 0 | 0 | 0 |
| outage 2 | `1.0` | 0 | 0 | 0 |
| outage 3 | `1.0` | **1** | 0 | **1** |

Three things are load-bearing here:

- **It truncates, never terminates.** Value estimators read `terminated` as "true
  return-to-go is 0" and `truncated` as "bootstrap from the final observation".
  Terminating on an unreachable API would teach the critic that a broker outage and a
  liquidated account carry the same value target.
- **`status_unknown` is a separate observation key**, not a seventh `account_state` slot.
  `account_state` is shared verbatim with the offline envs, which have no notion of an
  unreadable venue; widening it would desync live/offline parity for a concept only one
  side has. It is emitted by all ten live envs, and is always `0.0` on Alpaca, which has
  no failure policy.
- **The budget counts bars, and needs a confirmed read to stand on.** A failure with
  nothing cached — the first bar of an episode — raises regardless of the budget, because
  the alternative is inventing an account state.

**Which reads are covered.** All of them on the trade path: the pre-trade position and
mark, the post-bar account read, the reset read, and the balance read that *sizes* the
order. That last one matters — threading the position and price only fixes the decision
*whether* to trade; a policy that actually opens or resizes during an outage needs the
balance too, and its cache is seeded from reset's confirmed read so a first trade during
an outage is still possible.

**One boundary the grace period does not cover.** On binance and bitget the SL/TP
bracket price comes from a candle close, and that read only happens on a bar that
actually trades — the hold path returns before it. So after a reset followed by nothing
but HOLD actions, there is no confirmed close to serve, and the first *trading* bar of an
outage raises instead of being ridden out. Closing it needs either an extra observer read
per reset or an explicit change of price source; grace deliberately will not substitute
the mark, because that silently changes where brackets are priced from. Tracked with
the [#288](https://github.com/TorchTrade/torchtrade/issues/288) parity work.

**This trades on unconfirmed state, which is why it is opt-in.** During the grace period
the env sizes orders against the last known account; it knows the position it *had*, not
the one it *has*. `flatten` deliberately ignores the budget: it exists to get you out
while blind, so riding out the outage would defeat it.

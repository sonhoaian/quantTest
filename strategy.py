from quantvn import client

import pandas as pd
import numpy as np

from quantvn.vn.data import get_stock_hist

from dotenv import load_dotenv
import os

# Load các biến môi trường từ file .env
load_dotenv()

# Lấy giá trị biến APS
aps_value = os.getenv('MY_API_KEY')

client(apikey=aps_value)

# ==========================================================
# STRATEGY
# ==========================================================
#
# position:
#
#   1  = BUY
#   0  = HOLD
#  -1  = SELL
#
#
# holding:
#
#   1  = đang nắm giữ cổ phiếu
#   0  = không nắm giữ
#
#
# Triết lý:
#
# Trend Following + Breakout
#
# ==========================================================

def gen_position(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # ======================================================
    # EMA TREND FILTER
    # ======================================================

    df["EMA21"] = (
        df["Close"]
        .ewm(span=21, adjust=False)
        .mean()
    )

    df["EMA50"] = (
        df["Close"]
        .ewm(span=50, adjust=False)
        .mean()
    )

    # ------------------------------------------------------
    # Độ dốc EMA21
    #
    # Không chỉ cần EMA21 > EMA50
    # mà EMA21 còn phải đang đi lên.
    # ------------------------------------------------------

    df["EMA21_SLOPE"] = (
        (df["EMA21"] - df["EMA21"].shift(5))
        / df["EMA21"].shift(5)
    )

    trend_up = (
        (df["EMA21"] > df["EMA50"])
        &
        (df["EMA21_SLOPE"] > 0)
    )

    trend_down = (
        (df["EMA21"] < df["EMA50"])
        &
        (df["EMA21_SLOPE"] < 0)
    )

    # ======================================================
    # RSI
    # ======================================================

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()

    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    df["RSI"] = (
        100 -
        (100 / (1 + rs))
    )

    # ======================================================
    # VOLUME
    # ======================================================

    df["VOL_MA20"] = (
        df["volume"]
        .rolling(20)
        .mean()
    )

    # ------------------------------------------------------
    # Dòng tiền phải thực sự vào
    # ------------------------------------------------------

    volume_spike = (
        df["volume"]
        >
        1.5 * df["VOL_MA20"]
    )

    # ======================================================
    # BREAKOUT
    # ======================================================

    # ------------------------------------------------------
    # Đỉnh 20 phiên trước
    #
    # shift(1)
    # tránh nhìn tương lai.
    # ------------------------------------------------------

    df["HHV20"] = (
        df["High"]
        .rolling(20)
        .max()
        .shift(1)
    )

    breakout = (
        df["Close"]
        >
        df["HHV20"]
    )

    # ======================================================
    # ATR
    # ======================================================

    # ------------------------------------------------------
    # ATR dùng để đánh giá độ biến động.
    #
    # Sau này có thể dùng cho stoploss.
    # ------------------------------------------------------

    tr1 = df["High"] - df["Low"]

    tr2 = (
        df["High"]
        - df["Close"].shift(1)
    ).abs()

    tr3 = (
        df["Low"]
        - df["Close"].shift(1)
    ).abs()

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    df["ATR14"] = (
        tr
        .rolling(14)
        .mean()
    )

    # ======================================================
    # BUY SIGNAL
    # ======================================================

    buy_condition = (
        trend_up
        &
        breakout
        &
        volume_spike
        &
        (df["RSI"] > 50)
    )

    # ======================================================
    # SELL SIGNAL
    # ======================================================

    sell_condition = (

        trend_down

        |

        (
            (df["Close"] < df["EMA21"])
            &
            (df["RSI"] < 45)
        )

    )

    # ======================================================
    # POSITION
    # ======================================================

    df["position"] = 0

    df.loc[
        buy_condition,
        "position"
    ] = 1

    df.loc[
        sell_condition,
        "position"
    ] = -1

    # ======================================================
    # STATE MACHINE
    # ======================================================
    #
    # position:
    #   tín hiệu
    #
    # holding:
    #   trạng thái thực tế
    #
    # ======================================================

    holding = 0

    holdings = []

    for signal in df["position"]:

        if signal == 1:
            holding = 1

        elif signal == -1:
            holding = 0

        holdings.append(holding)

    df["holding"] = holdings

    return df


# ==========================================================
# BACKTEST
# ==========================================================

def backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000_000,
    fee_rate: float = 0.0015,
    tax_sell: float = 0.001
):

    df = df.copy()

    # ======================================================
    # RETURN
    # ======================================================

    df["ret"] = (
        df["Close"]
        .pct_change()
    )

    # ======================================================
    # CHI PHÍ GIAO DỊCH
    # ======================================================

    cost = np.zeros(len(df))

    buy_idx = (
        df["position"] == 1
    )

    sell_idx = (
        df["position"] == -1
    )

    cost[buy_idx] = fee_rate

    cost[sell_idx] = (
        fee_rate + tax_sell
    )

    df["cost"] = cost

    # ======================================================
    # STRATEGY RETURN
    # ======================================================

    df["strategy_ret"] = (

        df["holding"]
        .shift(1)
        .fillna(0)

        * df["ret"]

        - df["cost"]

    )

    # ======================================================
    # EQUITY CURVE
    # ======================================================

    df["equity"] = (

        initial_capital

        * (1 + df["strategy_ret"])
        .cumprod()

    )

    return df


# ==========================================================
# PERFORMANCE REPORT
# ==========================================================

def performance_report(df):

    total_return = (

        df["equity"].iloc[-1]

        / df["equity"].iloc[0]

        - 1

    )

    years = len(df) / 252

    cagr = (

        df["equity"].iloc[-1]

        / df["equity"].iloc[0]

    ) ** (1 / years) - 1

    rolling_max = (
        df["equity"]
        .cummax()
    )

    drawdown = (

        df["equity"]
        - rolling_max

    ) / rolling_max

    max_dd = drawdown.min()

    sharpe = (

        np.sqrt(252)

        * df["strategy_ret"].mean()

        / df["strategy_ret"].std()

    )

    trades = (
        df["position"] != 0
    ).sum()

    print("=" * 60)

    print(
        f"Total Return : {total_return:.2%}"
    )

    print(
        f"CAGR         : {cagr:.2%}"
    )

    print(
        f"Max DD       : {max_dd:.2%}"
    )

    print(
        f"Sharpe       : {sharpe:.2f}"
    )

    print(
        f"Trades       : {trades}"
    )

    print("=" * 60)


# ==========================================================
# EXAMPLE
# ==========================================================

df = get_stock_hist(
    "FPT",
    "1d"
)

df_signal = gen_position(df)

df_bt = backtest(df_signal)

performance_report(df_bt)

print(
    df_bt[
        [
            "Date",
            "Close",
            "EMA21",
            "EMA50",
            "RSI",
            "HHV20",
            "holding",
            "position",
            "equity"
        ]
    ].tail(20)
)

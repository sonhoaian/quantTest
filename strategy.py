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


def gen_position(df: pd.DataFrame) -> pd.DataFrame:
    """
    EMA + MACD + RSI + BB Width + Volume

    position:
        1  = BUY
        0  = HOLD
       -1  = SELL
    """

    df = df.copy()

    # =====================================================
    # EMA TREND
    # =====================================================
    #
    # EMA20 nằm trên EMA50
    # và EMA20 đang dốc lên
    #
    # => Uptrend
    #
    # =====================================================

    df["EMA20"] = (
        df["Close"]
        .ewm(span=20, adjust=False)
        .mean()
    )

    df["EMA50"] = (
        df["Close"]
        .ewm(span=50, adjust=False)
        .mean()
    )

    # Độ dốc EMA20 trong 5 phiên gần nhất

    df["EMA20_SLOPE"] = (
        (df["EMA20"] - df["EMA20"].shift(5))
        / df["EMA20"].shift(5)
    )

    ema_signal = np.where(
        (df["EMA20"] > df["EMA50"])
        &
        (df["EMA20_SLOPE"] > 0.001),

        1,

        np.where(
            (df["EMA20"] < df["EMA50"])
            &
            (df["EMA20_SLOPE"] < -0.001),

            -1,

            0
        )
    )

    # =====================================================
    # MACD
    # =====================================================

    ema12 = (
        df["Close"]
        .ewm(span=12, adjust=False)
        .mean()
    )

    ema26 = (
        df["Close"]
        .ewm(span=26, adjust=False)
        .mean()
    )

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = (
        df["MACD"]
        .ewm(span=9, adjust=False)
        .mean()
    )

    macd_signal = np.where(
        df["MACD"] > df["MACD_SIGNAL"],
        1,
        -1
    )

    # =====================================================
    # RSI
    # =====================================================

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

    # =====================================================
    # BOLLINGER BAND
    # =====================================================

    bb_mid = (
        df["Close"]
        .rolling(20)
        .mean()
    )

    bb_std = (
        df["Close"]
        .rolling(20)
        .std()
    )

    df["BB_UPPER"] = bb_mid + 2 * bb_std

    df["BB_LOWER"] = bb_mid - 2 * bb_std

    df["BB_WIDTH"] = (
        df["BB_UPPER"]
        - df["BB_LOWER"]
    ) / bb_mid

    # =====================================================
    # VOLUME
    # =====================================================

    df["VOL_MA20"] = (
        df["volume"]
        .rolling(20)
        .mean()
    )

    volume_signal = np.where(
        df["volume"] > 1.2 * df["VOL_MA20"],
        1,
        0
    )

    # =====================================================
    # BB FILTER
    # =====================================================
    #
    # BB quá hẹp
    # => sideway
    #
    # Không thích giao dịch.
    #
    # =====================================================

    bb_good = (
        df["BB_WIDTH"] > 0.08
    )

    # =====================================================
    # SIGNAL
    # =====================================================

    df["position"] = 0

    # -----------------------------------------------------
    # BUY
    # -----------------------------------------------------

    buy_condition = (
        (ema_signal == 1)
        &
        (macd_signal == 1)
        &
        (volume_signal == 1)
        &
        bb_good
    )

    # -----------------------------------------------------
    # SELL
    # -----------------------------------------------------

    sell_condition = (
        (ema_signal == -1)
        &
        (macd_signal == -1)
    )

    # -----------------------------------------------------
    # RSI TRỌNG TÀI
    # -----------------------------------------------------

    conflict = (
        ema_signal != macd_signal
    )

    arbitration_buy = (
        conflict
        &
        (df["RSI"] > 55)
        &
        (volume_signal == 1)
        &
        bb_good
    )

    arbitration_sell = (
        conflict
        &
        (df["RSI"] < 45)
    )

    df.loc[buy_condition, "position"] = 1

    df.loc[sell_condition, "position"] = -1

    df.loc[arbitration_buy, "position"] = 1

    df.loc[arbitration_sell, "position"] = -1

    return df


# =========================================================
# TEST
# =========================================================

df = get_stock_hist(
    "VIC",
    "15m"
)

df_pos = gen_position(df)

print(
    df_pos[
        [
            "Date",
            "Close",
            "EMA20",
            "EMA50",
            "MACD",
            "RSI",
            "BB_WIDTH",
            "position"
        ]
    ].tail(20)
)
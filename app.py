import inspect
import logging
import time
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from statsmodels.tsa.stattools import adfuller

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SUPPORTS_RESULT_OBJECT = (
    "result_object" in inspect.signature(adfuller).parameters
)

DEFAULT_PAIRS: list[tuple[str, str]] = [
    ("KO", "PEP"),
]


def run_adf(
    values: np.ndarray,
    autolag: str | None = "AIC",
    maxlag: int | None = 1,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    kwargs = {"autolag": autolag}
    if maxlag is not None:
        kwargs["maxlag"] = maxlag

    if _SUPPORTS_RESULT_OBJECT:
        res = adfuller(values, result_object=True, **kwargs)
        stat = getattr(res, "stat", None)
        if stat is None:
            stat = getattr(res, "teststat", None)
        if stat is not None and hasattr(res, "pvalue"):
            return float(stat), float(res.pvalue)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="adfuller currently returns a plain tuple",
            category=FutureWarning,
        )
        out = adfuller(values, **kwargs)

    return float(out[0]), float(out[1])


def rolling_adf(
    spread: pd.Series,
    window: int = 60,
    step: int = 5,
    autolag: str | None = "AIC",
    maxlag: int | None = 1,
    min_unique: int = 2,
) -> pd.DataFrame:
    n = len(spread)
    if n < window or window < 4:
        return pd.DataFrame(columns=["adf_stat", "pvalue"], index=spread.index[:0])

    values = spread.to_numpy(dtype=float)
    adf_stats = np.full(n, np.nan, dtype=float)
    pvalues = np.full(n, np.nan, dtype=float)

    for end in range(window, n + 1, step):
        win = values[end - window : end]
        if not np.isfinite(win).all():
            continue
        if np.unique(win).size < min_unique or np.isclose(np.var(win), 0.0):
            continue
        try:
            stat, pval = run_adf(win, autolag=autolag, maxlag=maxlag)
            adf_stats[end - 1] = stat
            pvalues[end - 1] = pval
        except Exception:
            continue

    return pd.DataFrame(
        {"adf_stat": adf_stats, "pvalue": pvalues},
        index=spread.index,
    )


def compute_rolling_hedge_spread(
    log_a: pd.Series,
    log_b: pd.Series,
    hedge_window: int = 120,
    min_beta: float = 0.0,
    lag_beta: bool = True,
) -> tuple[pd.Series, pd.Series]:
    n = len(log_a)
    betas = np.full(n, np.nan, dtype=float)
    intercepts = np.full(n, np.nan, dtype=float)

    x_vals = log_b.to_numpy(dtype=float)
    y_vals = log_a.to_numpy(dtype=float)

    for end in range(hedge_window, n + 1):
        xw = x_vals[end - hedge_window : end]
        yw = y_vals[end - hedge_window : end]
        var_x = np.var(xw)
        if not np.isfinite(var_x) or np.isclose(var_x, 0.0):
            continue

        beta, intercept = np.polyfit(xw, yw, 1)
        if beta < min_beta:
            beta = min_beta
            intercept = float(np.mean(yw - beta * xw))

        betas[end - 1] = beta
        intercepts[end - 1] = intercept

    beta_s = pd.Series(betas, index=log_a.index, name="beta")
    intercept_s = pd.Series(intercepts, index=log_a.index, name="intercept")

    if lag_beta:
        beta_s = beta_s.shift(1)
        intercept_s = intercept_s.shift(1)

    spread = log_a - (intercept_s + beta_s * log_b)
    valid_mask = spread.notna() & beta_s.notna()
    return spread[valid_mask], beta_s[valid_mask]


def estimate_half_life(spread: pd.Series) -> tuple[float, float]:
    s = spread.dropna().astype(float)
    lag_s = s.shift(1)
    delta_s = s.diff()
    aligned = pd.DataFrame({"x": lag_s, "y": delta_s}).dropna()
    if len(aligned) < 10:
        return 0.0, np.inf

    x = aligned["x"].to_numpy()
    y = aligned["y"].to_numpy()
    denom = np.sum((x - x.mean()) ** 2)
    if np.isclose(denom, 0.0):
        return 0.0, np.inf

    phi = float(np.sum((x - x.mean()) * (y - y.mean())) / denom)
    half_life = float(-np.log(2.0) / phi) if phi < 0 else np.inf
    return phi, half_life


@st.cache_data(ttl=900, show_spinner=False)
def download_closes(tickers: tuple[str, ...], period: str = "2y") -> pd.DataFrame:
    unique_tickers = sorted(set(tickers))
    data = yf.download(
        unique_tickers,
        period=period,
        auto_adjust=True,
        progress=False,
    )
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"]
    else:
        closes = data
    return closes.dropna(how="all")


def screen_pairs(
    closes: pd.DataFrame,
    pairs: list[tuple[str, str]] = DEFAULT_PAIRS,
    hedge_window: int = 120,
    adf_window: int = 60,
    step: int = 5,
    autolag: str | None = "AIC",
    maxlag: int | None = 1,
    alpha: float = 0.05,
    min_beta: float = 0.0,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    rows: list[dict] = []

    for idx, (a, b) in enumerate(pairs, start=1):
        pair_t0 = time.perf_counter()
        if a not in closes.columns or b not in closes.columns:
            logger.warning("Missing ticker data for pair %s/%s", a, b)
            continue

        pair_df = closes[[a, b]].dropna()
        if len(pair_df) < hedge_window + adf_window:
            logger.warning("Insufficient history for %s/%s (n=%d)", a, b, len(pair_df))
            continue

        log_a = np.log(pair_df[a].astype(float))
        log_b = np.log(pair_df[b].astype(float))

        spread, betas = compute_rolling_hedge_spread(
            log_a,
            log_b,
            hedge_window=hedge_window,
            min_beta=min_beta,
            lag_beta=True,
        )
        adf_df = rolling_adf(
            spread,
            window=adf_window,
            step=step,
            autolag=autolag,
            maxlag=maxlag,
        )
        valid_adf = adf_df.dropna(subset=["pvalue"])
        logger.info(
            "[%d/%d] %s/%s done in %.2fs (%d windows)",
            idx,
            len(pairs),
            a,
            b,
            time.perf_counter() - pair_t0,
            len(valid_adf),
        )
        if valid_adf.empty:
            continue

        is_stat = valid_adf["pvalue"] < alpha
        streak_id = (~is_stat).cumsum()
        longest_streak = int(is_stat.groupby(streak_id).sum().max())

        stationary_pct = float(is_stat.mean() * 100.0)
        clean_betas = betas.dropna()
        beta_std = float(clean_betas.std()) if len(clean_betas) > 1 else np.nan
        beta_min = float(clean_betas.min()) if len(clean_betas) else np.nan
        beta_max = float(clean_betas.max()) if len(clean_betas) else np.nan
        beta_sign_flips = int((np.sign(clean_betas).diff().abs() > 0).sum())
        phi, half_life = estimate_half_life(spread)
        last_pvalue = float(valid_adf["pvalue"].iloc[-1])

        hl_score = 1.0 / (1.0 + half_life / 20.0) if np.isfinite(half_life) else 0.0
        beta_stability_score = (
            1.0 / (1.0 + beta_std) if np.isfinite(beta_std) else 0.0
        )
        score = (
            (0.55 * stationary_pct)
            + (25.0 * hl_score)
            + (20.0 * beta_stability_score)
        )

        if (
            stationary_pct >= 35.0
            and half_life <= 30.0
            and np.isfinite(beta_std)
            and beta_std <= 0.35
        ):
            verdict = "CANDIDATE"
        elif stationary_pct >= 20.0 and half_life <= 45.0:
            verdict = "WATCHLIST"
        else:
            verdict = "PASS"

        rows.append(
            {
                "pair": f"{a}/{b}",
                "windows": int(len(valid_adf)),
                "stationary_pct": stationary_pct,
                "longest_streak": longest_streak,
                "beta_last": float(clean_betas.iloc[-1]) if len(clean_betas) else np.nan,
                "beta_std": beta_std,
                "beta_range": f"[{beta_min:.2f}, {beta_max:.2f}]",
                "beta_flips": beta_sign_flips,
                "phi": phi,
                "half_life": half_life,
                "last_pvalue": last_pvalue,
                "score": score,
                "verdict": verdict,
            }
        )

    screener = pd.DataFrame(rows)
    if not screener.empty:
        screener = screener.sort_values("score", ascending=False).reset_index(drop=True)
    logger.info("Total screening time: %.2fs", time.perf_counter() - t0)
    return screener


def backtest_pair_zscore(
    log_a: pd.Series,
    log_b: pd.Series,
    hedge_window: int = 120,
    z_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.5,
    min_beta: float = 0.0,
    cost_bps_per_leg: float = 5.0,
    periods_per_year: int = 252,
) -> tuple[dict, pd.DataFrame]:
    spread, betas = compute_rolling_hedge_spread(
        log_a,
        log_b,
        hedge_window=hedge_window,
        min_beta=min_beta,
        lag_beta=True,
    )
    aligned = pd.DataFrame(
        {
            "log_a": log_a.reindex(spread.index),
            "log_b": log_b.reindex(spread.index),
            "beta": betas.reindex(spread.index),
            "spread": spread,
        }
    ).dropna()

    if len(aligned) < z_window + 5:
        return {}, pd.DataFrame()

    roll_mean = aligned["spread"].rolling(z_window).mean()
    roll_std = aligned["spread"].rolling(z_window).std()
    zscore = (aligned["spread"] - roll_mean) / roll_std.replace(0.0, np.nan)

    ret_a = aligned["log_a"].diff().fillna(0.0)
    ret_b = aligned["log_b"].diff().fillna(0.0)

    n = len(aligned)
    pos_a = np.zeros(n, dtype=float)
    pos_b = np.zeros(n, dtype=float)
    state = 0

    z_vals = zscore.to_numpy(dtype=float)
    beta_vals = aligned["beta"].to_numpy(dtype=float)

    for i in range(n):
        z = z_vals[i]
        beta = beta_vals[i]
        if not np.isfinite(z) or not np.isfinite(beta):
            state = 0
        elif state == 0:
            if z >= entry_z:
                state = -1
            elif z <= -entry_z:
                state = 1
        elif state == 1:
            if z >= -exit_z or z <= -stop_z:
                state = 0
        elif state == -1:
            if z <= exit_z or z >= stop_z:
                state = 0

        gross = 1.0 + abs(beta)
        if state == 1:
            pos_a[i] = 1.0 / gross
            pos_b[i] = -beta / gross
        elif state == -1:
            pos_a[i] = -1.0 / gross
            pos_b[i] = beta / gross

    pos_a_s = pd.Series(pos_a, index=aligned.index)
    pos_b_s = pd.Series(pos_b, index=aligned.index)

    lag_a = pos_a_s.shift(1).fillna(0.0)
    lag_b = pos_b_s.shift(1).fillna(0.0)

    turnover = (pos_a_s - lag_a).abs() + (pos_b_s - lag_b).abs()
    costs = turnover * (cost_bps_per_leg / 10_000.0)

    gross_ret = lag_a * ret_a + lag_b * ret_b
    net_ret = gross_ret - costs
    equity = (1.0 + net_ret).cumprod()
    drawdown = (equity / equity.cummax()) - 1.0

    entries = int(((lag_a.abs() == 0) & (pos_a_s.abs() > 0)).sum())
    active_days = int((lag_a.abs() > 0).sum())
    active_rets = net_ret[lag_a.abs() > 0]
    win_rate = float((active_rets > 0).mean() * 100.0) if len(active_rets) else np.nan

    vol = float(net_ret.std(ddof=1))
    ann_ret = float((equity.iloc[-1] ** (periods_per_year / max(n, 1))) - 1.0)
    sharpe = (
        float((net_ret.mean() / vol) * np.sqrt(periods_per_year))
        if vol > 0 and np.isfinite(vol)
        else np.nan
    )

    summary = {
        "bars": n,
        "trades": entries,
        "exposure_pct": float(active_days / n * 100.0),
        "total_ret_pct": float((equity.iloc[-1] - 1.0) * 100.0),
        "ann_ret_pct": ann_ret * 100.0,
        "sharpe": sharpe,
        "max_dd_pct": float(drawdown.min() * 100.0),
        "win_rate_pct": win_rate,
        "cost_bps": cost_bps_per_leg,
    }
    curve = pd.DataFrame(
        {
            "zscore": zscore,
            "beta": aligned["beta"],
            "pos_a": lag_a,
            "pos_b": lag_b,
            "gross_ret": gross_ret,
            "costs": costs,
            "net_ret": net_ret,
            "equity": equity,
            "drawdown": drawdown,
        },
        index=aligned.index,
    )
    return summary, curve


def backtest_screened_pairs(
    screener_df: pd.DataFrame,
    closes: pd.DataFrame,
    target_verdicts: tuple[str, ...] = ("CANDIDATE",),
    fallback_pairs: list[tuple[str, str]] | None = None,
    hedge_window: int = 120,
    z_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.5,
    min_beta: float = 0.0,
    cost_bps_per_leg: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    selected = (
        screener_df[screener_df["verdict"].isin(target_verdicts)]
        if not screener_df.empty
        else pd.DataFrame(columns=["pair"])
    )
    pairs_to_test: list[tuple[str, str]] = [
        tuple(p.split("/")) for p in selected["pair"].tolist()
    ]
    if not pairs_to_test and fallback_pairs:
        logger.info("No pairs in %s; falling back to %s", target_verdicts, fallback_pairs)
        pairs_to_test = list(fallback_pairs)

    summaries, curves = [], {}
    for a, b in pairs_to_test:
        if a not in closes.columns or b not in closes.columns:
            continue
        pair_df = closes[[a, b]].dropna()
        summary, curve = backtest_pair_zscore(
            log_a=np.log(pair_df[a].astype(float)),
            log_b=np.log(pair_df[b].astype(float)),
            hedge_window=hedge_window,
            z_window=z_window,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            min_beta=min_beta,
            cost_bps_per_leg=cost_bps_per_leg,
        )
        if not summary:
            continue
        label = f"{a}/{b}"
        summary["pair"] = label
        summaries.append(summary)
        curves[label] = curve

    results = pd.DataFrame(summaries)
    if not results.empty:
        cols = ["pair"] + [c for c in results.columns if c != "pair"]
        results = results[cols].sort_values("sharpe", ascending=False).reset_index(drop=True)
    return results, curves


def render_how_it_works() -> None:
    with st.expander("How this app works", expanded=False):
        st.markdown(
            """
            This app screens a two-leg equity pair (defaulting to **KO/PEP**) for mean reversion and
            backtests a rolling z-score pairs strategy using adjusted closing prices from `yfinance`.

            1. **Rolling Hedge Ratio & Spread (`compute_rolling_hedge_spread`)**
               - Converts both legs to log prices and runs a rolling OLS regression over `hedge_window` days.
               - Shifts `beta` and `intercept` by 1 bar (`lag_beta=True`) to avoid look-ahead bias, then computes the spread: `log_a - (intercept + beta * log_b)`.

            2. **Stationarity & Scoring (`screen_pairs`, `rolling_adf`, `estimate_half_life`)**
               - Runs Augmented Dickey-Fuller (ADF) tests on rolling spread windows (`adf_window`, stepped by `step`) to measure what `%` of windows reject a unit root at `alpha`.
               - Fits an AR(1)-style delta regression to estimate mean-reversion speed (`phi`) and **half-life** (`-ln(2) / phi`).
               - Combines stationarity %, half-life, and hedge-beta stability into a `score` and assigns a verdict: **CANDIDATE**, **WATCHLIST**, or **PASS**.

            3. **Z-Score Backtest (`backtest_pair_zscore`)**
               - Computes a rolling z-score of the spread over `z_window` days.
               - Enters short-spread (`-1`) at `>= entry_z` or long-spread (`+1`) at `<= -entry_z`, sizes legs inversely by `1 + |beta|`, and exits on mean reversion (`exit_z`) or stop-loss (`stop_z`).
               - Applies a 1-bar position lag, deducts per-leg transaction costs (`cost_bps_per_leg`) on turnover, and reports total/annualized return, Sharpe ratio, max drawdown, win rate, and a CSV curve download.

            *Note: Nothing is fetched or shown until you click **Run Screener & Backtest**; results stay in `session_state` across tab switches and CSV downloads.*
            """
        )


def main() -> None:
    st.set_page_config(page_title="Pairs Screener & Backtest", layout="wide")
    st.title("Pairs Screener & Z-Score Backtest")
    render_how_it_works()

    with st.sidebar:
        st.header("Pair Selection")
        col_a, col_b = st.columns(2)
        ticker_a = col_a.text_input("Leg A", value="KO").strip().upper()
        ticker_b = col_b.text_input("Leg B", value="PEP").strip().upper()

        st.header("Data & Screening")
        period = st.selectbox("Lookback Period", ["1y", "2y", "3y", "5y", "10y"], index=1)
        hedge_window = st.slider("Hedge Window (days)", 30, 252, 120, step=5)
        adf_window = st.slider("ADF Window (days)", 20, 120, 60, step=5)
        step = st.slider("ADF Step", 1, 20, 5)
        autolag_opt = st.selectbox("ADF Autolag", ["AIC", "BIC", "t-stat", "None"], index=0)
        autolag = None if autolag_opt == "None" else autolag_opt
        maxlag = st.number_input("ADF Max Lag", min_value=0, max_value=10, value=1)
        alpha = st.slider("ADF Alpha", 0.01, 0.10, 0.05, step=0.01)
        min_beta = st.number_input("Min Hedge Beta", min_value=-2.0, max_value=2.0, value=0.0, step=0.05)

        st.header("Backtest Parameters")
        z_window = st.slider("Z-Score Window (days)", 20, 120, 60, step=5)
        entry_z = st.slider("Entry Z", 1.0, 3.5, 2.0, step=0.1)
        exit_z = st.slider("Exit Z", 0.0, 1.5, 0.5, step=0.1)
        stop_z = st.slider("Stop Z", 2.0, 6.0, 3.5, step=0.25)
        cost_bps_per_leg = st.slider("Cost (bps / leg)", 0.0, 25.0, 5.0, step=0.5)
        target_verdicts = st.multiselect(
            "Target Verdicts",
            ["CANDIDATE", "WATCHLIST", "PASS"],
            default=["CANDIDATE"],
        )

        run_btn = st.button("Run Screener & Backtest", type="primary", use_container_width=True)
        refresh_btn = st.button("Clear Cache & Reset", use_container_width=True)

    if refresh_btn:
        st.cache_data.clear()
        st.session_state.pop("analysis_run", None)
        st.rerun()

    if not ticker_a or not ticker_b:
        st.info("Enter both **Leg A** and **Leg B** tickers in the sidebar, then click **Run Screener & Backtest**.")
        return

    if ticker_a == ticker_b:
        st.warning("Leg A and Leg B must be two different tickers.")
        return

    if run_btn:
        pair = (ticker_a, ticker_b)
        pairs = [pair]
        tickers = (ticker_a, ticker_b)

        with st.spinner(f"Downloading price history for {ticker_a}/{ticker_b}..."):
            closes = download_closes(tickers, period=period)

        if closes.empty:
            st.session_state["analysis_run"] = {
                "error": "No price data returned from yfinance.",
                "pair_label": f"{ticker_a}/{ticker_b}",
            }
        else:
            missing = [t for t in tickers if t not in closes.columns]
            if missing:
                st.session_state["analysis_run"] = {
                    "error": f"Missing data for ticker(s): {', '.join(missing)}",
                    "pair_label": f"{ticker_a}/{ticker_b}",
                }
            else:
                screener = screen_pairs(
                    closes=closes,
                    pairs=pairs,
                    hedge_window=hedge_window,
                    adf_window=adf_window,
                    step=step,
                    autolag=autolag,
                    maxlag=int(maxlag),
                    alpha=alpha,
                    min_beta=float(min_beta),
                )
                bt_results, bt_curves = backtest_screened_pairs(
                    screener_df=screener,
                    closes=closes,
                    target_verdicts=tuple(target_verdicts),
                    fallback_pairs=[pair],
                    hedge_window=hedge_window,
                    z_window=z_window,
                    entry_z=entry_z,
                    exit_z=exit_z,
                    stop_z=stop_z,
                    min_beta=float(min_beta),
                    cost_bps_per_leg=cost_bps_per_leg,
                )
                st.session_state["analysis_run"] = {
                    "error": None,
                    "pair_label": f"{ticker_a}/{ticker_b}",
                    "screener": screener,
                    "bt_results": bt_results,
                    "bt_curves": bt_curves,
                }

    run_state = st.session_state.get("analysis_run")
    if not run_state:
        st.info(
            f"Configured pair: **{ticker_a}/{ticker_b}**. "
            "Adjust parameters in the sidebar and click **Run Screener & Backtest** to load data."
        )
        return

    st.caption(f"Last run pair: **{run_state['pair_label']}**")
    if run_state.get("error"):
        st.error(run_state["error"])
        return

    screener = run_state["screener"]
    bt_results = run_state["bt_results"]
    bt_curves = run_state["bt_curves"]

    st.subheader("Screener Summary")
    if screener.empty:
        st.warning("No pairs met the screening window requirements.")
    else:
        st.dataframe(screener, use_container_width=True, hide_index=True)

    st.subheader("Backtest Results")
    if bt_results.empty:
        st.warning("No pairs qualified for backtesting.")
        return

    st.dataframe(bt_results, use_container_width=True, hide_index=True)

    selected_pair = st.selectbox("Inspect Pair Curve", list(bt_curves.keys()))
    curve = bt_curves[selected_pair]
    summary = bt_results.loc[bt_results["pair"] == selected_pair].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Return", f"{summary['total_ret_pct']:.2f}%")
    c2.metric("Annualized Return", f"{summary['ann_ret_pct']:.2f}%")
    c3.metric("Sharpe", f"{summary['sharpe']:.2f}")
    c4.metric("Max Drawdown", f"{summary['max_dd_pct']:.2f}%")
    c5.metric("Win Rate", f"{summary['win_rate_pct']:.1f}%")

    tab_eq, tab_dd, tab_z, tab_beta = st.tabs(["Equity", "Drawdown", "Z-Score", "Hedge Beta"])
    with tab_eq:
        st.line_chart(curve[["equity"]])
    with tab_dd:
        st.line_chart(curve[["drawdown"]])
    with tab_z:
        st.line_chart(curve[["zscore"]])
    with tab_beta:
        st.line_chart(curve[["beta"]])

    st.download_button(
        label=f"Download {selected_pair.replace('/', '_')} Curve CSV",
        data=curve.to_csv().encode("utf-8"),
        file_name=f"{selected_pair.replace('/', '_')}_backtest.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()

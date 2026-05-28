"""
Financial data fetcher using yfinance.
Supports Korean (KS/KQ) and US stocks.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import pandas as pd
import yfinance as yf


# Sector → representative peer tickers (US market as reference)
SECTOR_PEERS: Dict[str, list[str]] = {
    "Technology": ["MSFT", "AAPL", "GOOGL", "META", "NVDA"],
    "Semiconductors": ["NVDA", "AMD", "INTC", "TSM", "AVGO"],
    "Consumer Electronics": ["AAPL", "SONY", "SSNLF", "LG", "MSFT"],
    "Financial Services": ["JPM", "BAC", "WFC", "GS", "MS"],
    "Healthcare": ["JNJ", "UNH", "PFE", "MRK", "ABBV"],
    "Energy": ["XOM", "CVX", "BP", "SHEL", "TTE"],
    "Consumer Cyclical": ["AMZN", "TSLA", "NKE", "MCD", "SBUX"],
    "Industrials": ["CAT", "BA", "HON", "MMM", "GE"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "VZ"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP"],
    "Real Estate": ["AMT", "PLD", "EQIX", "CCI", "SPG"],
    "Basic Materials": ["LIN", "APD", "ECL", "SHW", "NEM"],
    "Automotive": ["TSLA", "TM", "F", "GM", "STLA"],
}


class FinancialDataFetcher:
    """Fetch and compute financial metrics for a given ticker."""

    def __init__(self, raw_ticker: str) -> None:
        raw_norm = raw_ticker.strip().upper().replace(" ", "")
        # 6자리 한국 코드는 코스피/코스닥 자동 감지
        if "." not in raw_norm and raw_norm.isdigit() and len(raw_norm) == 6:
            self.ticker = self._detect_korean_exchange(raw_norm)
        else:
            self.ticker = self._resolve_ticker(raw_ticker)
        self._yf = yf.Ticker(self.ticker)
        self._info: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Ticker resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_ticker(raw: str) -> str:
        raw = raw.strip().upper().replace(" ", "")
        if "." in raw:
            return raw
        if raw.isdigit():
            if len(raw) == 6:
                return f"{raw}.KS"   # KOSPI default
            if len(raw) == 4:
                return f"{raw}.T"    # Tokyo
        return raw

    @staticmethod
    def _detect_korean_exchange(code: str) -> str:
        """거래소를 정확히 판별한다.

        yfinance info.exchange 기준:
          - 'KSC'  → 한국거래소(KOSPI)  → .KS 반환
          - 'KOE'  → 코스닥             → .KQ 반환
        .KS 조회 시 exchange=KSC 이면 KOSPI 확정.
        그 외(KOE/N/A 등)는 KOSDAQ로 간주해 .KQ 반환.
        """
        try:
            ks_info = yf.Ticker(f"{code}.KS").info
            if ks_info.get("exchange") == "KSC":
                return f"{code}.KS"
        except Exception:
            pass
        time.sleep(0.3)
        # KOSPI 아님 → KOSDAQ(.KQ) 시도
        try:
            hist = yf.Ticker(f"{code}.KQ").history(period="5d")
            if hist is not None and not hist.empty:
                return f"{code}.KQ"
        except Exception:
            pass
        return f"{code}.KS"  # 감지 실패 시 폴백

    # ------------------------------------------------------------------
    # Info cache
    # ------------------------------------------------------------------

    @property
    def info(self) -> Dict[str, Any]:
        if self._info is None:
            for attempt in range(3):
                try:
                    data = self._yf.info or {}
                    if data and len(data) > 5:
                        self._info = data
                        break
                except Exception:
                    pass
                time.sleep(1.5)
            if self._info is None:
                self._info = {}
        return self._info

    # ------------------------------------------------------------------
    # Company metadata
    # ------------------------------------------------------------------

    def get_company_name(self) -> str:
        return self.info.get("longName") or self.info.get("shortName") or self.ticker

    def get_sector(self) -> str:
        return self.info.get("sector", "Unknown")

    def get_industry(self) -> str:
        return self.info.get("industry", "Unknown")

    def get_currency(self) -> str:
        return self.info.get("currency", "USD")

    # ------------------------------------------------------------------
    # Income statement (3 years)
    # ------------------------------------------------------------------

    def get_financials_3yr(self) -> pd.DataFrame:
        """Annual income statement, most recent 3 columns."""
        try:
            df = self._yf.financials
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.iloc[:, :3]
            wanted = [
                "Total Revenue",
                "Operating Income",
                "Net Income",
                "Gross Profit",
                "EBIT",
                "EBITDA",
            ]
            rows = [r for r in wanted if r in df.index]
            return df.loc[rows] if rows else df.head(6)
        except Exception:
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Balance sheet
    # ------------------------------------------------------------------

    def get_balance_sheet_3yr(self) -> pd.DataFrame:
        try:
            df = self._yf.balance_sheet
            if df is None or df.empty:
                return pd.DataFrame()
            return df.iloc[:, :3]
        except Exception:
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Live price (history 기반 — KR 종목 info 불안정 대응)
    # ------------------------------------------------------------------

    def get_live_price(self) -> Optional[float]:
        """yfinance history 기반 현재가. info보다 신뢰도 높음."""
        try:
            hist = self._yf.history(period="2d")
            if hist is not None and not hist.empty:
                return float(hist["Close"].iloc[-1])
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Key valuation / financial metrics
    # ------------------------------------------------------------------

    def get_key_metrics(self) -> Dict[str, Any]:
        i = self.info
        # history 기반 현재가 우선 — KR 종목에서 info 가격이 지연되는 문제 방지
        current_price = self.get_live_price() or i.get("currentPrice") or i.get("regularMarketPrice")

        # PER — yfinance가 한국주 trailingPE를 누락할 때 수동 계산
        pe_ratio = i.get("trailingPE")
        if pe_ratio is None or pe_ratio <= 0:
            eps = i.get("trailingEps")
            if eps and eps > 0 and current_price and current_price > 0:
                pe_ratio = round(current_price / eps, 2)

        # PBR — bookValue(BPS) 기반 수동 계산 폴백
        pb_ratio = i.get("priceToBook")
        if pb_ratio is None or pb_ratio <= 0:
            bps = i.get("bookValue")
            if bps and bps > 0 and current_price and current_price > 0:
                pb_ratio = round(current_price / bps, 2)

        return {
            "pe_ratio": pe_ratio,
            "forward_pe": i.get("forwardPE"),
            "pb_ratio": pb_ratio,
            "ps_ratio": i.get("priceToSalesTrailingTwelveMonths"),
            "market_cap": i.get("marketCap"),
            "enterprise_value": i.get("enterpriseValue"),
            "dividend_yield": i.get("dividendYield"),
            "roe": i.get("returnOnEquity"),
            "roa": i.get("returnOnAssets"),
            "profit_margin": i.get("profitMargins"),
            "operating_margin": i.get("operatingMargins"),
            "revenue_growth": i.get("revenueGrowth"),
            "earnings_growth": i.get("earningsGrowth"),
            "debt_to_equity": i.get("debtToEquity"),
            "current_ratio": i.get("currentRatio"),
            "quick_ratio": i.get("quickRatio"),
            "beta": i.get("beta"),
            "fifty_two_week_high": i.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": i.get("fiftyTwoWeekLow"),
            "current_price": current_price,
            # 적정주가 산출용 추가 지표
            "book_value_per_share": i.get("bookValue"),          # BPS (주당순자산)
            "shares_outstanding": i.get("sharesOutstanding"),    # 발행 주식수
            "eps": i.get("trailingEps"),                          # 주당순이익 (EPS)
        }

    # ------------------------------------------------------------------
    # Price history
    # ------------------------------------------------------------------

    def get_price_history(self, period: str = "3y") -> pd.DataFrame:
        try:
            return self._yf.history(period=period)
        except Exception:
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Net profit margin trend
    # ------------------------------------------------------------------

    def calculate_net_profit_margin(self) -> pd.Series:
        fin = self.get_financials_3yr()
        if fin.empty:
            return pd.Series(dtype=float)
        try:
            revenue = fin.loc["Total Revenue"]
            net_income = fin.loc["Net Income"]
            margin = (net_income / revenue * 100).round(2)
            return margin
        except (KeyError, ZeroDivisionError):
            return pd.Series(dtype=float)

    # ------------------------------------------------------------------
    # Peer comparison
    # ------------------------------------------------------------------

    def get_peer_metrics(self) -> pd.DataFrame:
        """Fetch key metrics for sector peers."""
        sector = self.get_sector()
        peers = SECTOR_PEERS.get(sector, SECTOR_PEERS.get("Technology", []))

        rows = []
        for ticker in peers[:5]:
            try:
                p_info = yf.Ticker(ticker).info or {}
                rows.append(
                    {
                        "ticker": ticker,
                        "name": (p_info.get("shortName") or ticker)[:20],
                        "pe_ratio": p_info.get("trailingPE"),
                        "pb_ratio": p_info.get("priceToBook"),
                        "profit_margin": p_info.get("profitMargins"),
                        "roe": p_info.get("returnOnEquity"),
                    }
                )
            except Exception:
                continue

        return pd.DataFrame(rows) if rows else pd.DataFrame()

    # ------------------------------------------------------------------
    # DCA simulation
    # ------------------------------------------------------------------

    def calculate_dca_comparison(
        self,
        monthly_amount: float = 300_000,
        years: int = 3,
    ) -> Dict[str, Any]:
        """
        Simulate monthly DCA into this stock vs S&P 500 (SPY).
        Returns percentage returns (currency-agnostic comparison).
        """
        end = pd.Timestamp.now(tz="UTC")
        start = end - pd.DateOffset(years=years)
        results: Dict[str, Any] = {}

        def _simulate(hist: pd.DataFrame, label: str) -> None:
            if hist.empty:
                return
            prices = hist["Close"].resample("ME").last().dropna()
            if len(prices) < 2:
                return
            shares = (monthly_amount / prices).cumsum()
            total_invested = monthly_amount * len(prices)
            final_value_units = shares.iloc[-1] * prices.iloc[-1]
            ret_pct = (final_value_units - total_invested) / total_invested * 100
            results[label] = {
                "total_invested": total_invested,
                "final_value_units": final_value_units,
                "return_pct": round(float(ret_pct), 2),
                "prices": prices,
                "monthly_amounts": monthly_amount,
            }

        try:
            hist = self._yf.history(start=start, end=end)
            _simulate(hist, "stock")
        except Exception:
            pass

        try:
            spy_hist = yf.Ticker("SPY").history(start=start, end=end)
            _simulate(spy_hist, "sp500")
        except Exception:
            pass

        return results

    # ------------------------------------------------------------------
    # Supply / demand (수급) analysis
    # ------------------------------------------------------------------

    def get_supply_demand_data(self) -> Dict[str, Any]:
        """
        최근 3개월 가격·거래량 데이터를 기반으로 수급 기술지표를 계산한다.

        Returns dict with:
          history        — full 3-month DataFrame with indicators
          recent_5d      — last 5 days slice
          recent_20d     — last 20 days slice
          latest_mfi     — current Money Flow Index (0-100)
          latest_cmf     — current Chaikin Money Flow (-1 ~ +1)
          latest_rsi     — current RSI
          obv_trend      — "증가" | "감소"
          obv_trend_detail — short description
          price_change_5d  — 5-day price change %
          price_change_20d — 20-day price change %
          vol_ratio        — 5d avg vol / 20d avg vol
          accumulation_signals  — count 0-4
          distribution_signals  — count 0-4
          overall_signal        — "매집 의심" | "분산/흔들기 의심" | "혼조세 (관망)"
          signal_color          — "green" | "red" | "orange"
          signal_emoji          — 🟢 | 🔴 | 🟡
          patterns              — list of detected pattern strings
        """
        try:
            hist = self._yf.history(period="3mo")
            if hist is None or hist.empty or len(hist) < 10:
                return {}
        except Exception:
            return {}

        df = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
        df = df.dropna(subset=["Close", "Volume"])
        if len(df) < 10:
            return {}

        # ── OBV (On-Balance Volume) ──────────────────────────────────
        obv_vals: list[float] = [0.0]
        for idx in range(1, len(df)):
            prev_close = df["Close"].iloc[idx - 1]
            curr_close = df["Close"].iloc[idx]
            vol = float(df["Volume"].iloc[idx])
            if curr_close > prev_close:
                obv_vals.append(obv_vals[-1] + vol)
            elif curr_close < prev_close:
                obv_vals.append(obv_vals[-1] - vol)
            else:
                obv_vals.append(obv_vals[-1])
        df["OBV"] = obv_vals

        # ── Money Flow Index (MFI, period=14) ───────────────────────
        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        money_flow = typical * df["Volume"]

        pos_mf: list[float] = []
        neg_mf: list[float] = []
        for idx in range(len(df)):
            if idx == 0:
                pos_mf.append(0.0)
                neg_mf.append(0.0)
            elif typical.iloc[idx] > typical.iloc[idx - 1]:
                pos_mf.append(float(money_flow.iloc[idx]))
                neg_mf.append(0.0)
            else:
                pos_mf.append(0.0)
                neg_mf.append(float(money_flow.iloc[idx]))

        pos_s = pd.Series(pos_mf, index=df.index).rolling(14).sum()
        neg_s = pd.Series(neg_mf, index=df.index).rolling(14).sum()
        mfr = pos_s / (neg_s + 1e-10)
        df["MFI"] = (100 - 100 / (1 + mfr)).values

        # ── Chaikin Money Flow (CMF, period=20) ──────────────────────
        hl_range = df["High"] - df["Low"]
        clv = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / hl_range.replace(0, 1e-10)
        mfv = clv * df["Volume"]
        df["CMF"] = mfv.rolling(20).sum() / df["Volume"].rolling(20).sum()

        # ── RSI (period=14) ──────────────────────────────────────────
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        df["RSI"] = (100 - 100 / (1 + gain / (loss + 1e-10))).values

        # ── Volume moving averages ────────────────────────────────────
        df["Vol_MA5"]  = df["Volume"].rolling(5).mean()
        df["Vol_MA20"] = df["Volume"].rolling(20).mean()

        # ── Price moving averages ─────────────────────────────────────
        df["MA5"]  = df["Close"].rolling(5).mean()
        df["MA20"] = df["Close"].rolling(20).mean()

        # ── Bollinger Bands (period=20) ───────────────────────────────
        df["BB_Mid"]   = df["Close"].rolling(20).mean()
        bb_std         = df["Close"].rolling(20).std()
        df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
        df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std

        # ── Summary statistics ────────────────────────────────────────
        n = len(df)
        recent_5d  = df.tail(5)
        recent_20d = df.tail(20)

        def _safe_val(series: "pd.Series", default: float = 0.0) -> float:
            val = series.iloc[-1]
            return float(val) if not pd.isna(val) else default

        latest_mfi = _safe_val(df["MFI"], 50.0)
        latest_cmf = _safe_val(df["CMF"], 0.0)
        latest_rsi = _safe_val(df["RSI"], 50.0)
        latest_obv = float(df["OBV"].iloc[-1])
        prev_obv   = float(df["OBV"].iloc[max(0, n - 6)])
        obv_trend  = "증가" if latest_obv > prev_obv else "감소"

        price_now   = float(df["Close"].iloc[-1])
        price_5d    = float(df["Close"].iloc[max(0, n - 6)])
        price_20d   = float(df["Close"].iloc[max(0, n - 21)])
        price_change_5d  = (price_now - price_5d)  / price_5d  * 100 if price_5d  > 0 else 0.0
        price_change_20d = (price_now - price_20d) / price_20d * 100 if price_20d > 0 else 0.0

        vol_5d_avg  = float(recent_5d["Volume"].mean())
        vol_20d_avg = float(recent_20d["Volume"].mean())
        vol_ratio   = vol_5d_avg / vol_20d_avg if vol_20d_avg > 0 else 1.0

        # ── Signal scoring ────────────────────────────────────────────
        accumulation_signals = 0
        distribution_signals = 0
        patterns: list[str] = []

        # OBV
        if obv_trend == "증가":
            accumulation_signals += 1
            patterns.append("✅ OBV 상승 — 순매수 자금 유입 중")
        else:
            distribution_signals += 1
            patterns.append("❌ OBV 하락 — 순매도 압력 우위")

        # MFI
        if latest_mfi >= 60:
            accumulation_signals += 1
            patterns.append(f"✅ MFI {latest_mfi:.0f} — 강한 자금 유입 (매집 신호)")
        elif latest_mfi >= 50:
            accumulation_signals += 1
            patterns.append(f"🟡 MFI {latest_mfi:.0f} — 약한 자금 유입")
        elif latest_mfi <= 30:
            distribution_signals += 1
            patterns.append(f"❌ MFI {latest_mfi:.0f} — 과매도 구간 (세력 매도 또는 저가 매집 기회)")
        else:
            distribution_signals += 1
            patterns.append(f"🟡 MFI {latest_mfi:.0f} — 자금 유출 우위")

        # CMF
        if latest_cmf >= 0.1:
            accumulation_signals += 1
            patterns.append(f"✅ CMF +{latest_cmf:.2f} — 세력 자금 순유입")
        elif latest_cmf > 0:
            accumulation_signals += 1
            patterns.append(f"🟡 CMF +{latest_cmf:.2f} — 소폭 자금 유입")
        elif latest_cmf <= -0.1:
            distribution_signals += 1
            patterns.append(f"❌ CMF {latest_cmf:.2f} — 세력 자금 순유출 (분산 의심)")
        else:
            distribution_signals += 1
            patterns.append(f"🟡 CMF {latest_cmf:.2f} — 소폭 자금 유출")

        # Price-volume pattern
        if price_change_5d > 1.0 and vol_ratio > 1.2:
            accumulation_signals += 1
            patterns.append(f"✅ 주가 상승({price_change_5d:+.1f}%) + 거래량 급증({vol_ratio:.1f}x) — 강한 매집 패턴")
        elif price_change_5d > 1.0 and vol_ratio < 0.8:
            patterns.append(f"⚠️ 주가 상승({price_change_5d:+.1f}%) + 거래량 감소 — 신뢰도 낮음 (흔들기 의심)")
        elif price_change_5d < -1.0 and vol_ratio > 1.2:
            distribution_signals += 1
            patterns.append(f"❌ 주가 하락({price_change_5d:+.1f}%) + 거래량 급증({vol_ratio:.1f}x) — 매도/분산 패턴")
        elif price_change_5d < -1.0 and vol_ratio < 0.8:
            patterns.append(f"🟡 주가 하락({price_change_5d:+.1f}%) + 거래량 감소 — 자연스러운 조정 (관망)")
        else:
            patterns.append(f"🟡 주가 변동({price_change_5d:+.1f}%) 거래량 비율({vol_ratio:.1f}x) — 뚜렷한 신호 없음")

        # RSI context
        if latest_rsi >= 70:
            patterns.append(f"⚠️ RSI {latest_rsi:.0f} — 과매수 구간 (단기 조정 가능성)")
        elif latest_rsi <= 30:
            patterns.append(f"💡 RSI {latest_rsi:.0f} — 과매도 구간 (저가 매수 기회 탐색)")
        else:
            patterns.append(f"📊 RSI {latest_rsi:.0f} — 중립 구간")

        # ── Overall assessment ────────────────────────────────────────
        if accumulation_signals >= 3:
            overall_signal = "매집 의심"
            signal_color   = "green"
            signal_emoji   = "🟢"
            obv_trend_detail = "OBV 상승 추세 — 저점 매집 가능성"
        elif distribution_signals >= 3:
            overall_signal = "분산/흔들기 의심"
            signal_color   = "red"
            signal_emoji   = "🔴"
            obv_trend_detail = "OBV 하락 추세 — 세력 물량 소화 가능성"
        else:
            overall_signal = "혼조세 (관망)"
            signal_color   = "orange"
            signal_emoji   = "🟡"
            obv_trend_detail = "OBV 방향 불명확 — 추세 확인 대기"

        return {
            "history":               df,
            "recent_5d":             recent_5d,
            "recent_20d":            recent_20d,
            "latest_mfi":            latest_mfi,
            "latest_cmf":            latest_cmf,
            "latest_rsi":            latest_rsi,
            "obv_trend":             obv_trend,
            "obv_trend_detail":      obv_trend_detail,
            "price_change_5d":       price_change_5d,
            "price_change_20d":      price_change_20d,
            "vol_ratio":             vol_ratio,
            "vol_5d_avg":            vol_5d_avg,
            "vol_20d_avg":           vol_20d_avg,
            "accumulation_signals":  accumulation_signals,
            "distribution_signals":  distribution_signals,
            "overall_signal":        overall_signal,
            "signal_color":          signal_color,
            "signal_emoji":          signal_emoji,
            "patterns":              patterns,
        }

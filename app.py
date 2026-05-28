"""
퀀트 투자 분석 에이전트 — Streamlit 대시보드
데이터 수집 → AI 해석 → 저평가 분석 → 투자 점수 & DCA 전략
"""

from __future__ import annotations

import io
import os

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from agents.analyst_agent import AnalystAgent
from agents.quant_scorer import QuantScorer
from agents.sector_analyzer import get_analyzer, get_kosdaq_analyzer
from data.fetcher import FinancialDataFetcher
from data.sector_db import get_all_results, get_queue_stats, get_sectors, init_db
from utils.formatters import fmt_number, fmt_pct, fmt_ratio, fmt_usd, score_color
from utils import cache_manager

load_dotenv()

def _get_default_token() -> str:
    """로컬 .env 또는 Streamlit Cloud secrets에서 토큰 읽기."""
    try:
        return st.secrets.get("GITHUB_TOKEN", "") or os.getenv("GITHUB_TOKEN", "")
    except Exception:
        return os.getenv("GITHUB_TOKEN", "")

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="퀀트 투자 분석 에이전트",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(135deg, #0d2137 0%, #1e4d7b 100%);
        padding: 1.8rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.8rem;
        color: white;
    }
    .hero h1 { margin: 0 0 0.3rem 0; font-size: 2rem; }
    .hero p  { margin: 0; opacity: 0.85; font-size: 1rem; }
    .card {
        background: #f4f7fb;
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        border-left: 4px solid #1e4d7b;
        margin-bottom: 0.8rem;
    }
    .score-big {
        font-size: 3.4rem;
        font-weight: 800;
        text-align: center;
        line-height: 1.1;
    }
    .step-badge {
        display: inline-block;
        background: #1e4d7b;
        color: white;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .recommend-banner {
        background: linear-gradient(135deg, #1b5e20 0%, #388e3c 100%);
        padding: 2rem 2.2rem;
        border-radius: 12px;
        margin-bottom: 1.4rem;
        color: white;
        text-align: center;
    }
    .recommend-banner h2 { margin: 0.4rem 0 0.6rem 0; font-size: 1.9rem; }
    .recommend-banner p  { margin: 0.2rem 0; opacity: 0.92; font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _years_from_df(df: pd.DataFrame) -> list[str]:
    return [
        str(c.year) if hasattr(c, "year") else str(c)
        for c in df.columns
    ]


def _safe_divide(a: float, b: float) -> float | None:
    return a / b if b and b != 0 else None


def _score_in_range(score: float, range_str: str) -> bool:
    """'4.5–5.0점' 형식의 문자열과 score를 비교한다."""
    try:
        nums = range_str.replace("점", "").split("–")
        lo, hi = float(nums[0]), float(nums[1])
        return lo <= score <= hi
    except Exception:
        return False


# ──────────────────────────────────────────────
# Fair Value Calculation
# ──────────────────────────────────────────────

def _calculate_fair_value(
    bps: float | None,
    roe: float | None,
    eps: float | None,
    peer_per: float | None,
    current_price: float | None,
    required_return: float = 0.08,
) -> dict:
    """
    3가지 방법으로 적정주가를 산출한다.

    1. PBR-ROE법: 적정주가 = BPS × (ROE / 요구수익률)
    2. 그레이엄 공식: √(22.5 × EPS × BPS)
    3. EPS × 업종 평균 PER법: EPS × peer_per
    """
    import math
    results: dict = {}

    # ── Method 1: PBR-ROE (적정 PBR 기반) ──
    if bps and bps > 0 and roe and roe > 0:
        fair_pbr = roe / required_return
        fair_price = bps * fair_pbr
        mos = (fair_price - current_price) / current_price * 100 if current_price and current_price > 0 else None
        results["pbr_roe"] = {
            "method": "PBR-ROE법",
            "fair_price": fair_price,
            "fair_pbr": fair_pbr,
            "formula": f"BPS {bps:,.0f}원 × 적정 PBR {fair_pbr:.2f}배",
            "description": f"ROE({roe*100:.1f}%) ÷ 요구수익률({required_return*100:.0f}%) = 적정 PBR {fair_pbr:.2f}배",
            "margin_of_safety": mos,
        }

    # ── Method 2: Graham Number ──
    if bps and bps > 0 and eps and eps > 0:
        graham = math.sqrt(22.5 * abs(eps) * abs(bps))
        mos = (graham - current_price) / current_price * 100 if current_price and current_price > 0 else None
        results["graham"] = {
            "method": "그레이엄 공식",
            "fair_price": graham,
            "formula": f"√(22.5 × EPS {eps:,.0f}원 × BPS {bps:,.0f}원)",
            "description": "벤저민 그레이엄의 보수적 안전마진 공식 (PER 15 × PBR 1.5 기준)",
            "margin_of_safety": mos,
        }

    # ── Method 3: EPS × Peer PER ──
    if eps and eps > 0 and peer_per and peer_per > 0:
        fair_price = eps * peer_per
        mos = (fair_price - current_price) / current_price * 100 if current_price and current_price > 0 else None
        results["eps_per"] = {
            "method": "EPS × 업종 평균 PER법",
            "fair_price": fair_price,
            "formula": f"EPS {eps:,.0f}원 × 업종 평균 PER {peer_per:.1f}배",
            "description": f"동종업계 중앙값 PER {peer_per:.1f}배를 EPS에 적용",
            "margin_of_safety": mos,
        }

    return results


def _render_fair_value_section(
    metrics: dict,
    peer_df: pd.DataFrame | None,
    company_name: str,
) -> None:
    """적정주가 산출 섹션을 렌더링한다."""
    st.markdown("---")
    st.subheader("📐 적정주가 산출")
    st.caption(
        "ROE·BPS 기반 3가지 가치평가 모델로 적정주가를 추정합니다. "
        "yfinance 데이터를 자동으로 활용하며, BPS를 직접 입력해 정밀도를 높일 수 있습니다."
    )

    current_price = metrics.get("current_price")
    bps_auto      = metrics.get("book_value_per_share")
    roe           = metrics.get("roe")
    eps_auto      = metrics.get("eps")
    shares        = metrics.get("shares_outstanding")
    market_cap    = metrics.get("market_cap")

    # ── 기초 데이터 표시 ──
    with st.expander("📋 적정주가 산출 기초 데이터", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("현재 주가", f"{current_price:,.0f}원" if current_price else "N/A",
                      help="yfinance 실시간 종가 기준")
        with c2:
            st.metric("BPS (주당순자산)", f"{bps_auto:,.0f}원" if bps_auto else "N/A",
                      help="Book Value Per Share — yfinance 제공")
        with c3:
            st.metric("EPS (주당순이익)", f"{eps_auto:,.0f}원" if eps_auto else "N/A",
                      help="Trailing EPS (최근 12개월)")
        with c4:
            if shares:
                shares_str = f"{shares/1e6:.0f}만주" if shares < 1e8 else f"{shares/1e8:.1f}억주"
            else:
                shares_str = "N/A"
            st.metric("발행 주식수", shares_str, help="Shares Outstanding")

        # 시가총액 검증 (BPS × 주식수 ↔ 시가총액)
        if bps_auto and shares:
            book_total = bps_auto * shares
            if market_cap:
                implied_pbr = market_cap / book_total
                st.caption(
                    f"📌 자본총계 추정: **{book_total/1e8:,.0f}억원** "
                    f"| 시가총액 기준 내재 PBR: **{implied_pbr:.2f}배**"
                )

    # ── BPS 수동 입력 (고급) ──
    with st.expander("✏️ BPS 직접 입력 (선택 — 재무제표 확인 후 정밀 입력)"):
        st.caption(
            "yfinance BPS가 부정확한 경우, 최신 재무제표의 "
            "**자본총계 ÷ 발행주식수** 값을 입력하면 더 정확한 적정주가를 산출합니다."
        )
        col_bps, col_eps, col_r = st.columns(3)
        with col_bps:
            bps_manual = st.number_input(
                "BPS 직접 입력 (원)",
                min_value=0.0,
                value=float(bps_auto) if bps_auto else 0.0,
                step=100.0,
                format="%.0f",
                key=f"bps_input_{company_name}",
                help="주당순자산 = 자본총계 ÷ 발행주식수",
            )
        with col_eps:
            eps_manual = st.number_input(
                "EPS 직접 입력 (원)",
                min_value=0.0,
                value=float(eps_auto) if eps_auto and eps_auto > 0 else 0.0,
                step=10.0,
                format="%.0f",
                key=f"eps_input_{company_name}",
                help="주당순이익 = 당기순이익 ÷ 발행주식수",
            )
        with col_r:
            req_return_pct = st.number_input(
                "요구수익률 (%)",
                min_value=1.0,
                max_value=30.0,
                value=8.0,
                step=0.5,
                format="%.1f",
                key=f"req_return_{company_name}",
                help="PBR-ROE법에서 사용. 국내 장기 기대수익률 기준 8% 권장",
            )

        bps_used = bps_manual if bps_manual > 0 else bps_auto
        eps_used = eps_manual if eps_manual > 0 else (eps_auto if eps_auto and eps_auto > 0 else None)
        req_return = req_return_pct / 100

    # 업종 평균 PER 계산
    peer_per = None
    if peer_df is not None and not peer_df.empty and "pe_ratio" in peer_df.columns:
        valid_per = peer_df["pe_ratio"].dropna()
        valid_per = valid_per[valid_per > 0]
        if not valid_per.empty:
            peer_per = float(valid_per.median())

    # ── 적정주가 계산 ──
    fair_values = _calculate_fair_value(
        bps=bps_used,
        roe=roe,
        eps=eps_used,
        peer_per=peer_per,
        current_price=current_price,
        required_return=req_return,
    )

    if not fair_values:
        st.warning(
            "⚠️ 적정주가 산출에 필요한 데이터(BPS, ROE, EPS)가 부족합니다. "
            "위 입력란에 직접 BPS/EPS를 입력해보세요."
        )
        return

    # ── 결과 카드 ──
    method_icons = {"pbr_roe": "📊", "graham": "📖", "eps_per": "💡"}
    method_colors = {"pbr_roe": "#1565c0", "graham": "#4a148c", "eps_per": "#1b5e20"}

    st.markdown("#### 모델별 적정주가")
    cols = st.columns(len(fair_values))
    for col, (key, fv) in zip(cols, fair_values.items()):
        fp = fv["fair_price"]
        mos = fv.get("margin_of_safety")
        icon = method_icons.get(key, "📐")
        color = method_colors.get(key, "#333")
        mos_str = ""
        if mos is not None:
            mos_color = "#2e7d32" if mos >= 0 else "#c62828"
            arrow = "▲" if mos >= 0 else "▼"
            mos_str = (
                f"<span style='color:{mos_color}; font-weight:700'>"
                f"{arrow} 현재가 대비 {abs(mos):.1f}%"
                f"{'(저평가)' if mos > 0 else '(고평가)'}</span>"
            )
        with col:
            st.markdown(
                f"""
                <div style="
                    background:#f8f9fc;
                    border-left: 4px solid {color};
                    border-radius: 8px;
                    padding: 1rem 1.2rem;
                    margin-bottom: 0.6rem;
                ">
                  <div style="font-size:0.78rem; color:#555; margin-bottom:0.3rem">
                    {icon} {fv['method']}
                  </div>
                  <div style="font-size:2rem; font-weight:800; color:{color}">
                    {fp:,.0f}원
                  </div>
                  <div style="font-size:0.82rem; margin-top:0.3rem">{mos_str}</div>
                  <div style="font-size:0.75rem; color:#777; margin-top:0.5rem">
                    {fv['formula']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(fv["description"])

    # ── 적정주가 범위 시각화 ──
    fair_prices = [fv["fair_price"] for fv in fair_values.values()]
    method_names = [fv["method"] for fv in fair_values.values()]

    fig_fv = go.Figure()

    # 적정주가 막대
    bar_colors_fv = [method_colors.get(k, "#1e4d7b") for k in fair_values]
    fig_fv.add_trace(go.Bar(
        x=method_names,
        y=fair_prices,
        marker_color=bar_colors_fv,
        text=[f"{p:,.0f}원" for p in fair_prices],
        textposition="outside",
        name="적정주가",
    ))

    # 현재가 기준선
    if current_price and current_price > 0:
        fig_fv.add_hline(
            y=current_price,
            line_dash="dash",
            line_color="#e53935",
            line_width=2,
            annotation_text=f"현재가 {current_price:,.0f}원",
            annotation_position="right",
        )

    # 평균 적정주가
    avg_fair = sum(fair_prices) / len(fair_prices)
    fig_fv.add_hline(
        y=avg_fair,
        line_dash="dot",
        line_color="#ff8f00",
        annotation_text=f"평균 적정주가 {avg_fair:,.0f}원",
        annotation_position="left",
    )

    fig_fv.update_layout(
        title="모델별 적정주가 비교",
        yaxis_title="주가 (원)",
        height=340,
        showlegend=False,
        yaxis=dict(rangemode="tozero"),
    )
    st.plotly_chart(fig_fv, use_container_width=True, key=f"chart_fair_value_{company_name}")

    # ── 종합 판단 요약 ──
    if current_price and current_price > 0:
        all_mos = [fv["margin_of_safety"] for fv in fair_values.values() if fv.get("margin_of_safety") is not None]
        if all_mos:
            avg_mos = sum(all_mos) / len(all_mos)
            if avg_mos >= 30:
                verdict = "🟢 **강한 저평가** — 평균 모델 대비 현재가가 크게 낮습니다."
            elif avg_mos >= 10:
                verdict = "🟡 **저평가 구간** — 안전마진이 존재합니다."
            elif avg_mos >= -10:
                verdict = "⚪ **적정가치 근처** — 과도한 고평가나 저평가 신호는 없습니다."
            elif avg_mos >= -30:
                verdict = "🟠 **약간 고평가** — 현재가가 추정 적정주가보다 높습니다."
            else:
                verdict = "🔴 **고평가 주의** — 현재가가 추정 적정주가를 크게 상회합니다."

            st.markdown(
                f"""
                <div class="card">
                  <b>📊 적정주가 종합</b><br>
                  모델 평균 적정주가: <b>{avg_fair:,.0f}원</b> | 현재가: <b>{current_price:,.0f}원</b>
                  | 평균 안전마진: <b style="color:{'#2e7d32' if avg_mos >= 0 else '#c62828'}">{avg_mos:+.1f}%</b><br>
                  {verdict}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "⚠️ 적정주가는 투자 참고 지표이며, 실제 주가는 시장 심리·거시경제·업황 등 다양한 요인에 의해 결정됩니다. "
        "단일 모델보다 복수 모델의 범위를 종합적으로 판단하세요."
    )


def _sanitize_json(obj):
    """Recursively convert Timestamp keys/values to str for json.dumps compatibility."""
    if isinstance(obj, dict):
        return {str(k) if hasattr(k, "year") else k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if hasattr(obj, "year"):  # Timestamp, date, datetime
        return str(obj)
    return obj


def _make_fallback_summary(metrics: dict, profit_margins, company_name: str, sector: str) -> str:
    """API 호출 없이 수집된 재무 지표로 규칙 기반 한국어 요약을 생성."""
    lines: list[str] = [f"### 📊 {company_name} 재무 요약 _(AI 요약 불가 — 규칙 기반 자동 생성)_\n"]

    # 질문 1: 수익성 추세
    pm = metrics.get("profit_margin")
    roe = metrics.get("roe")
    pm_trend: list[float] = []
    if profit_margins is not None and hasattr(profit_margins, "__iter__") and len(profit_margins) > 0:
        try:
            pm_trend = [v for v in profit_margins.values() if v is not None]
        except Exception:
            pm_trend = []

    q1_parts: list[str] = []
    if pm is not None:
        pct = pm * 100
        q1_parts.append(f"현재 순이익률은 **{pct:.1f}%** 입니다.")
        if pct >= 10:
            q1_parts.append("비교적 높은 수익성을 유지하고 있습니다.")
        elif pct >= 0:
            q1_parts.append("수익은 내고 있으나 마진이 얇습니다.")
        else:
            q1_parts.append("현재 순손실 상태입니다.")
    if len(pm_trend) >= 2:
        diff = pm_trend[-1] - pm_trend[0]
        if diff > 0.01:
            q1_parts.append("최근 수익성이 개선되는 추세입니다.")
        elif diff < -0.01:
            q1_parts.append("최근 수익성이 악화되는 추세입니다.")
    if roe is not None:
        q1_parts.append(f"ROE는 **{roe*100:.1f}%** 로 자기자본 활용 효율을 나타냅니다.")
    lines.append("**질문 1. 돈을 예전보다 잘 벌고 있는가?**")
    lines.append(" ".join(q1_parts) if q1_parts else "수익성 데이터가 부족합니다.")

    # 질문 2: 부채·유동성
    de = metrics.get("debt_to_equity")
    cr = metrics.get("current_ratio")
    q2_parts: list[str] = []
    if de is not None:
        if de < 1.0:
            q2_parts.append(f"부채비율(D/E) **{de:.2f}**로 재무 안정성이 양호합니다.")
        elif de < 2.0:
            q2_parts.append(f"부채비율(D/E) **{de:.2f}**로 보통 수준입니다.")
        else:
            q2_parts.append(f"부채비율(D/E) **{de:.2f}**로 부채 부담이 높습니다.")
    if cr is not None:
        if cr >= 2.0:
            q2_parts.append(f"유동비율 **{cr:.2f}**로 단기 상환 능력이 충분합니다.")
        elif cr >= 1.0:
            q2_parts.append(f"유동비율 **{cr:.2f}**로 단기 유동성은 적정 수준입니다.")
        else:
            q2_parts.append(f"유동비율 **{cr:.2f}**로 단기 유동성에 주의가 필요합니다.")
    lines.append("\n**질문 2. 빚은 적절하게 관리되고 있는가?**")
    lines.append(" ".join(q2_parts) if q2_parts else "부채 관련 데이터가 부족합니다.")

    # 질문 3: 밸류에이션 & 성장
    per = metrics.get("pe_ratio")
    pbr = metrics.get("pb_ratio")
    rg = metrics.get("revenue_growth")
    q3_parts: list[str] = []
    if per is not None and per > 0:
        if per < 10:
            q3_parts.append(f"PER **{per:.1f}배**로 저평가 가능성이 있습니다.")
        elif per < 25:
            q3_parts.append(f"PER **{per:.1f}배**로 적정 밸류에이션 구간입니다.")
        else:
            q3_parts.append(f"PER **{per:.1f}배**로 고평가 가능성이 있습니다.")
    if pbr is not None:
        q3_parts.append(f"PBR **{pbr:.2f}배** 수준입니다.")
    if rg is not None:
        q3_parts.append(f"최근 매출 성장률은 **{rg*100:.1f}%** 입니다.")
    q3_parts.append(f"섹터: {sector}")
    lines.append("\n**질문 3. 최근 실적 성장의 핵심 원인은 무엇인가?**")
    lines.append(" ".join(q3_parts) if q3_parts else "성장 관련 데이터가 부족합니다.")

    lines.append("\n> ⚠️ _API 속도 제한으로 AI 요약을 생성할 수 없어 수집된 수치 기반으로 자동 생성되었습니다._")
    return "\n\n".join(lines)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

def build_sidebar() -> dict:
    with st.sidebar:
        st.markdown("## ⚙️ 설정")

        # ── 페이지 모드 선택 ───────────────────
        page = st.radio(
            "📌 모드",
            ["📊 개별 종목 분석", "🔭 코스피 전수 분석", "🔭 코스닥 전수 분석"],
            horizontal=True,
        )
        st.markdown("---")

        api_key = st.text_input(
            "GitHub Personal Access Token (PAT)",
            type="password",
            value=_get_default_token(),
            help="Fine-grained PAT 필요 — Permissions → Models: Read-only 이상 설정",
        )
        st.caption("👉 [PAT 발급하기](https://github.com/settings/tokens/new) — **Fine-grained token** → Account permissions → **Models: Read-only** 선택 필수")

        st.markdown("---")
        st.markdown("## 🔍 분석 대상")

        mode = st.radio("입력 방식", ["종목 코드 입력", "재무제표 이미지 업로드"])

        ticker_input = None
        uploaded_image = None

        if mode == "종목 코드 입력":
            ticker_input = st.text_input(
                "종목 코드",
                placeholder="예: 005930  389500  AAPL  TSLA  (공백/쉼표로 최대 5개)",
                help="단일 종목: 상세 분석 | 여러 종목(공백·쉼표 구분): 비교 분석 후 AI 추천\n한국 6자리 코드 → 코스피/코스닥 자동 감지 | 미국 영문 티커",
            )
        else:
            uploaded_image = st.file_uploader(
                "재무제표 이미지",
                type=["png", "jpg", "jpeg"],
                help="AI Vision이 표에서 수치를 자동 추출합니다.",
            )
            if uploaded_image:
                st.image(uploaded_image, use_column_width=True)

        st.markdown("---")
        st.markdown("## 💰 DCA 시뮬레이션")

        monthly_amount = st.number_input(
            "월 적립금 (원)",
            min_value=10_000,
            max_value=10_000_000,
            value=300_000,
            step=50_000,
            format="%d",
        )
        dca_years = st.selectbox("시뮬레이션 기간", [1, 3, 5], index=1)

        st.markdown("---")
        force_refresh = st.checkbox(
            "🔄 새 데이터로 재분석",
            value=False,
            help="저장된 캐시를 무시하고 최신 데이터로 다시 분석합니다",
        )
        analyze = st.button("🚀 분석 시작", use_container_width=True, type="primary")

    return {
        "api_key": api_key,
        "provider": "github",
        "page": page,
        "mode": mode,
        "ticker_input": ticker_input,
        "uploaded_image": uploaded_image,
        "monthly_amount": monthly_amount,
        "dca_years": dca_years,
        "force_refresh": force_refresh,
        "analyze": analyze,
    }


# ──────────────────────────────────────────────
# Welcome screen
# ──────────────────────────────────────────────

def show_welcome() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>📊 퀀트 투자 분석 에이전트</h1>
          <p>세계 퀀트 대회 우승자의 투자 철학 · 데이터 기반 저평가 우량주 발굴 시스템</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    steps = [
        ("📡", "1단계", "데이터 수집", "재무제표 3개년 자동 수집 또는 이미지 OCR"),
        ("💬", "2단계", "AI 해석", "복잡한 수치를 쉬운 말로 번역"),
        ("🔍", "3단계", "저평가 분석", "PER·PBR 비교 & 체계적/비체계적 위험 판별"),
        ("🏆", "4단계", "투자 점수", "1~10점 매력도 & DCA 전략 제안"),
    ]
    for col, (icon, badge, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="card">
                  <span class="step-badge">{badge}</span><br>
                  <b>{icon} {title}</b><br>
                  <small>{desc}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        ---
        **지원 종목**
        - 🇰🇷 코스피: `005930` (삼성전자)  `000660` (SK하이닉스)  `005380` (현대차)
        - 🇰🇷 코스닥: `389500` (에스비비테크)  `247540` (에코프로비엠)  `263750` (펄어비스)
        - 🇺🇸 미국: `AAPL`  `TSLA`  `NVDA`  `MSFT`
        - 🌏 기타: `0700.HK` (텐센트)  `7203.T` (도요타)
        > 💡 한국 6자리 코드 입력 시 **코스피/코스닥 자동 감지**됩니다.

        > ⚠️ 투자 결과에 대한 책임은 투자자 본인에게 있습니다. 본 시스템은 참고 자료입니다.
        """,
    )


# ──────────────────────────────────────────────
# Tab 1 – Financial data charts
# ──────────────────────────────────────────────

def render_tab_financials(
    fetcher: FinancialDataFetcher | None,
    financials: pd.DataFrame,
    metrics: dict,
    profit_margins: pd.Series,
    price_history: pd.DataFrame,
    company_name: str,
    image_data: dict | None,
) -> None:
    st.markdown('<span class="step-badge">1단계 · 데이터 수집</span>', unsafe_allow_html=True)
    st.subheader("📊 3개년 재무 추이")

    if not financials.empty:
        years = _years_from_df(financials)

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("매출액", "영업이익", "순이익률 (%)", "밸류에이션 지표"),
            vertical_spacing=0.18,
            horizontal_spacing=0.12,
        )

        def _bar(row_name: str, row: int, col: int, color: str, unit_label: str) -> None:
            if row_name not in financials.index:
                return
            vals = financials.loc[row_name].values / 1e8
            fig.add_trace(
                go.Bar(x=years, y=vals, marker_color=color, showlegend=False,
                       text=[f"{v:,.0f}억" for v in vals], textposition="outside"),
                row=row, col=col,
            )

        _bar("Total Revenue",    1, 1, "#1e4d7b", "억원")
        _bar("Operating Income", 1, 2, "#2e7d32", "억원")

        if not profit_margins.empty:
            m_years = _years_from_df(profit_margins.to_frame().T)
            fig.add_trace(
                go.Scatter(
                    x=m_years, y=profit_margins.values,
                    mode="lines+markers",
                    line=dict(color="#6a1b9a", width=3),
                    marker=dict(size=10),
                    showlegend=False,
                ),
                row=2, col=1,
            )
            fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=1)

        val_labels, val_vals, val_colors = [], [], []
        for label, key, color in [
            ("PER", "pe_ratio", "#1565c0"),
            ("PBR", "pb_ratio", "#00695c"),
            ("ROE(%)", "roe",   "#6a1b9a"),
        ]:
            v = metrics.get(key)
            if v and v > 0:
                val_labels.append(label)
                val_vals.append(v * 100 if key == "roe" else v)
                val_colors.append(color)

        if val_labels:
            fig.add_trace(
                go.Bar(x=val_labels, y=val_vals, marker_color=val_colors,
                       showlegend=False,
                       text=[f"{v:.2f}" for v in val_vals], textposition="outside"),
                row=2, col=2,
            )

        fig.update_yaxes(title_text="억원", row=1, col=1)
        fig.update_yaxes(title_text="억원", row=1, col=2)
        fig.update_yaxes(title_text="%",    row=2, col=1)
        fig.update_layout(height=560, showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key=f"chart_financials_{company_name}")

        with st.expander("📋 원본 재무 수치 (억원 단위)"):
            disp = financials.copy()
            disp.columns = years
            disp = (disp / 1e8).round(1)
            label_map = {
                "Total Revenue":    "매출액",
                "Operating Income": "영업이익",
                "Net Income":       "당기순이익",
                "Gross Profit":     "매출총이익",
            }
            disp.index = [label_map.get(r, r) for r in disp.index]
            st.dataframe(disp, use_container_width=True)

    elif image_data:
        st.subheader("📸 이미지 추출 데이터")
        years = image_data.get("years", [])
        unit = image_data.get("unit", "")
        data_map = {
            "매출액": image_data.get("revenue", []),
            "영업이익": image_data.get("operating_income", []),
            "당기순이익": image_data.get("net_income", []),
        }
        chart_data = {k: v for k, v in data_map.items() if v}
        if chart_data and years:
            df_img = pd.DataFrame(chart_data, index=years).T
            fig2 = go.Figure()
            for i, col in enumerate(df_img.columns):
                fig2.add_trace(
                    go.Bar(name=col, x=df_img.index, y=df_img[col],
                           marker_color=["#1e4d7b", "#2e7d32", "#c62828"][i % 3])
                )
            fig2.update_layout(barmode="group", title=f"재무 추이 ({unit})", height=380)
            st.plotly_chart(fig2, use_container_width=True, key=f"chart_financials2_{company_name}")
        st.json(image_data)
    else:
        st.info("재무 데이터를 불러올 수 없습니다.")

    # Price history
    if not price_history.empty:
        st.subheader("📈 주가 추이 (3년)")
        fig_p = go.Figure()
        fig_p.add_trace(
            go.Scatter(
                x=price_history.index, y=price_history["Close"],
                mode="lines", name="주가",
                line=dict(color="#1e4d7b", width=2),
                fill="tozeroy", fillcolor="rgba(30,77,123,0.08)",
            )
        )
        h52 = metrics.get("fifty_two_week_high")
        l52 = metrics.get("fifty_two_week_low")
        if h52:
            fig_p.add_hline(y=h52, line_dash="dash", line_color="#2e7d32",
                            annotation_text=f"52주 최고 {h52:,.1f}")
        if l52:
            fig_p.add_hline(y=l52, line_dash="dash", line_color="#c62828",
                            annotation_text=f"52주 최저 {l52:,.1f}")
        fig_p.update_layout(height=360, hovermode="x unified", xaxis_title="날짜")
        st.plotly_chart(fig_p, use_container_width=True, key=f"chart_price_{company_name}")


# ──────────────────────────────────────────────
# Tab 2 – AI plain-language summary
# ──────────────────────────────────────────────

def render_tab_ai_summary(
    plain_summary: str,
    metrics: dict,
    has_api_key: bool,
    business_sector_info: dict | None = None,
) -> None:
    st.markdown('<span class="step-badge">2단계 · AI 해석</span>', unsafe_allow_html=True)

    # ── 사업 개요 & 섹터 트렌드 ──────────────────
    if business_sector_info:
        st.subheader("🏢 사업 개요 & 섹터 트렌드")

        biz_summary   = business_sector_info.get("business_summary", "")
        main_products = business_sector_info.get("main_products", [])
        revenue_model = business_sector_info.get("revenue_model", "")
        dom_trend     = business_sector_info.get("domestic_trend", "보통")
        dom_reason    = business_sector_info.get("domestic_reason", "")
        glo_trend     = business_sector_info.get("global_trend", "보통")
        glo_reason    = business_sector_info.get("global_reason", "")
        catalysts     = business_sector_info.get("trend_catalysts", [])
        trend_score   = business_sector_info.get("trend_score", 5)

        # 트렌드 배지 색상
        _trend_color = {"부각": "#2e7d32", "보통": "#f57c00", "소외": "#b71c1c"}
        _trend_emoji = {"부각": "🔥", "보통": "📊", "소외": "❄️"}

        # 사업 설명 카드
        if biz_summary:
            st.markdown(
                f'<div class="card">{biz_summary}</div>',
                unsafe_allow_html=True,
            )

        col_prod, col_rev = st.columns([3, 2])
        with col_prod:
            if main_products:
                st.markdown("**주요 제품 · 서비스**")
                for p in main_products:
                    st.markdown(f"• {p}")
        with col_rev:
            if revenue_model:
                st.markdown("**매출 구조**")
                st.markdown(f"_{revenue_model}_")

        st.markdown("---")

        # 국내 / 글로벌 섹터 트렌드 나란히 표시
        col_dom, col_glo, col_score = st.columns([2, 2, 1])
        with col_dom:
            dom_color = _trend_color.get(dom_trend, "#555")
            dom_emoji = _trend_emoji.get(dom_trend, "📊")
            st.markdown(
                f"**🇰🇷 국내 섹터 동향**  "
                f"<span style='color:{dom_color}; font-weight:700; font-size:1rem'>"
                f"{dom_emoji} {dom_trend}</span>",
                unsafe_allow_html=True,
            )
            if dom_reason:
                st.caption(dom_reason)

        with col_glo:
            glo_color = _trend_color.get(glo_trend, "#555")
            glo_emoji = _trend_emoji.get(glo_trend, "📊")
            st.markdown(
                f"**🌐 글로벌 섹터 동향**  "
                f"<span style='color:{glo_color}; font-weight:700; font-size:1rem'>"
                f"{glo_emoji} {glo_trend}</span>",
                unsafe_allow_html=True,
            )
            if glo_reason:
                st.caption(glo_reason)

        with col_score:
            score_clr = "#2e7d32" if trend_score >= 7 else ("#f57c00" if trend_score >= 4 else "#b71c1c")
            st.markdown(
                f"<div style='text-align:center; padding:0.6rem 0'>"
                f"<div style='font-size:0.78rem; color:#555; margin-bottom:0.2rem'>섹터 열기</div>"
                f"<div style='font-size:2.4rem; font-weight:800; color:{score_clr}'>{trend_score}</div>"
                f"<div style='font-size:0.72rem; color:#777'>/10</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if catalysts:
            st.markdown("**⚡ 핵심 촉매**")
            for c in catalysts:
                st.markdown(f"• {c}")

        st.markdown("---")

    # ── 재무 분석 요약 ───────────────────────
    st.subheader("💬 재무 분석 요약")
    st.caption("퀀트 챔피언의 시각으로 쉽게 풀어드립니다")

    if plain_summary:
        st.markdown(plain_summary)
    elif not has_api_key:
        st.info("💡 사이드바에 GitHub PAT를 입력하면 AI 분석 요약을 받을 수 있습니다.")

    if metrics:
        st.subheader("📊 핵심 지표")
        cols = st.columns(4)
        items = [
            ("PER",   fmt_ratio(metrics.get("pe_ratio")),      "주가수익비율"),
            ("PBR",   fmt_ratio(metrics.get("pb_ratio")),      "주가순자산비율"),
            ("ROE",   fmt_pct(metrics.get("roe")),             "자기자본이익률"),
            ("순이익률", fmt_pct(metrics.get("profit_margin")), "Net Profit Margin"),
        ]
        for col, (label, val, desc) in zip(cols, items):
            with col:
                st.metric(f"{label}", val, help=desc)

        cols2 = st.columns(4)
        items2 = [
            ("부채비율",   fmt_ratio(metrics.get("debt_to_equity")), "D/E Ratio"),
            ("유동비율",   fmt_ratio(metrics.get("current_ratio")),  "Current Ratio"),
            ("베타",      fmt_ratio(metrics.get("beta"), 2),        "시장 민감도"),
            ("배당수익률", fmt_pct(metrics.get("dividend_yield")),   "Dividend Yield"),
        ]
        for col, (label, val, desc) in zip(cols2, items2):
            with col:
                st.metric(f"{label}", val, help=desc)


# ──────────────────────────────────────────────
# Tab 3 – Undervaluation
# ──────────────────────────────────────────────

def render_tab_undervaluation(
    quant_result: dict,
    undervaluation: dict,
    peer_df: pd.DataFrame,
    metrics: dict,
    company_name: str,
    has_api_key: bool,
) -> None:
    st.markdown('<span class="step-badge">3단계 · 저평가 분석</span>', unsafe_allow_html=True)
    st.subheader("🔍 저평가 여부 & 위험 유형 판별")

    col_l, col_r = st.columns([1, 1])

    # Left: quant score breakdown
    with col_l:
        st.markdown("#### 퀀트 점수 세부 내역 (0–5점)")
        max_map = {"per": 1.5, "pbr": 1.5, "profitability": 1.0, "financial_health": 1.0}
        label_map = {
            "per": "PER 밸류에이션",
            "pbr": "PBR 밸류에이션",
            "profitability": "수익성",
            "financial_health": "재무건전성",
        }
        for cat, score in quant_result.get("breakdown", {}).items():
            max_s = max_map.get(cat, 1.0)
            st.markdown(f"**{label_map.get(cat, cat)}** — `{score:.2f} / {max_s:.1f}`")
            st.progress(score / max_s)
            exp = quant_result.get("explanations", {}).get(cat, "")
            if exp:
                st.caption(f"↪ {exp}")
            st.markdown("")

        grade = quant_result.get("grade", "")
        total = quant_result.get("total_score", 0)
        color = score_color(total, 5.0)
        st.markdown(
            f"**퀀트 등급:** <span style='color:{color}; font-size:1.1rem'>{grade}</span>",
            unsafe_allow_html=True,
        )

        # ── 점수 활용 가이드 ──
        score_guide = QuantScorer.get_score_guide()
        total_ranges = score_guide["total"]["ranges"]
        matched = next(
            (r for r in total_ranges if _score_in_range(total, r["range"])), None
        )
        if matched:
            st.markdown(
                f"""
                <div style="
                    background: {matched['color']}18;
                    border-left: 4px solid {matched['color']};
                    border-radius: 8px;
                    padding: 0.9rem 1.1rem;
                    margin-top: 0.8rem;
                ">
                  <div style="font-size:0.78rem; color:#555; margin-bottom:0.2rem">
                    📌 점수 구간: {matched['range']} ({matched['grade']} — {matched['label']})
                  </div>
                  <div style="font-size:0.9rem; font-weight:700; color:{matched['color']}; margin-bottom:0.4rem">
                    투자 행동: {matched['action']}
                  </div>
                  <div style="font-size:0.82rem; color:#333; line-height:1.5">
                    {matched['description']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📖 점수 구간별 상세 가이드 보기"):
            st.markdown(f"**{score_guide['total']['title']}**")
            st.caption(score_guide['total']['description'])
            for r in total_ranges:
                st.markdown(
                    f"<span style='color:{r['color']}; font-weight:700'>{r['range']} ({r['grade']} / {r['label']})</span>"
                    f" — {r['action']}<br><small>{r['description']}</small>",
                    unsafe_allow_html=True,
                )
                st.markdown("")

            st.markdown("---")
            cat_guide = score_guide["categories"]
            for key, info in cat_guide.items():
                with st.container():
                    st.markdown(f"**{info['name']}**")
                    st.caption(f"{info['description']}  |  💡 {info['tip']}")
                    for threshold, desc in info["thresholds"]:
                        st.markdown(f"&nbsp;&nbsp;• `{threshold}` {desc}", unsafe_allow_html=True)
                    st.markdown("")

    # Right: peer comparison
    with col_r:
        if peer_df is not None and not peer_df.empty:
            st.markdown("#### 동종 업계 PER / PBR 비교")

            def _peer_chart(metric_col: str, title: str, ref_line: float | None = None) -> None:
                comp = [{"Company": f"▶ {company_name}", metric_col: metrics.get(metric_col), "is_target": True}]
                for _, row in peer_df.iterrows():
                    comp.append({"Company": row["name"], metric_col: row.get(metric_col), "is_target": False})
                df_c = pd.DataFrame(comp).dropna(subset=[metric_col])
                df_c = df_c[df_c[metric_col] > 0]
                if df_c.empty:
                    return
                colors = ["#c62828" if r["is_target"] else "#78909c" for _, r in df_c.iterrows()]
                fig = go.Figure(
                    go.Bar(
                        x=df_c["Company"], y=df_c[metric_col],
                        marker_color=colors,
                        text=[f"{v:.2f}배" for v in df_c[metric_col]],
                        textposition="outside",
                    )
                )
                peers_only = df_c[~df_c["is_target"]][metric_col]
                if not peers_only.empty:
                    med = peers_only.median()
                    fig.add_hline(y=med, line_dash="dash", line_color="orange",
                                  annotation_text=f"중앙값 {med:.2f}")
                if ref_line is not None:
                    fig.add_hline(y=ref_line, line_dash="dot", line_color="red",
                                  annotation_text=f"기준 {ref_line}")
                fig.update_layout(title=title, height=280, showlegend=False)
                st.plotly_chart(fig, use_container_width=True, key=f"chart_peer_{metric_col}_{company_name}")

            _peer_chart("pe_ratio", "PER 비교")
            _peer_chart("pb_ratio", "PBR 비교", ref_line=1.0)

    # AI undervaluation
    if undervaluation and has_api_key:
        st.markdown("---")
        st.subheader("🤖 AI 저평가 종합 판단")

        is_under = undervaluation.get("is_undervalued", False)
        level = undervaluation.get("undervaluation_level", "")
        risk_type = undervaluation.get("risk_type", "")

        col_a, col_b = st.columns(2)
        with col_a:
            if is_under:
                st.success(f"✅ {level}")
            else:
                st.warning(f"⚠️ {level}")
            st.info(f"📊 위험 유형: **{risk_type}**")
            exp = undervaluation.get("risk_explanation", "")
            if exp:
                st.caption(exp)

        with col_b:
            st.markdown("**PER 분석**")
            st.write(undervaluation.get("per_assessment", ""))
            st.markdown("**PBR 분석**")
            st.write(undervaluation.get("pbr_assessment", ""))

        st.markdown(
            f'<div class="card">{undervaluation.get("summary", "")}</div>',
            unsafe_allow_html=True,
        )

    # ── 적정주가 산출 섹션 ──
    _render_fair_value_section(metrics, peer_df, company_name)


# ──────────────────────────────────────────────
# Tab 4 – Investment score + DCA
# ──────────────────────────────────────────────

def render_tab_investment_score(
    quant_result: dict,
    investment_data: dict,
    dca_results: dict,
    monthly_amount: float,
    dca_years: int,
    company_name: str,
    currency: str,
    has_api_key: bool,
) -> None:
    st.markdown('<span class="step-badge">4단계 · 투자 점수 & 전략</span>', unsafe_allow_html=True)
    st.subheader("🏆 투자 매력도 점수")

    quant_total = quant_result.get("total_score", 0.0)
    ai_total = float(investment_data.get("ai_score", 0)) if investment_data else 0.0
    total_score = round(quant_total + ai_total, 1)
    color = score_color(total_score, 10.0)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 퀀트 점수")
        st.markdown(
            f'<div class="score-big" style="color:#1e4d7b">{quant_total:.1f}'
            f'<span style="font-size:1.4rem; color:#666"> / 5</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("데이터 정량 분석")
    with c2:
        st.markdown("#### AI 점수")
        ai_disp = f"{ai_total:.1f}" if investment_data else "N/A"
        st.markdown(
            f'<div class="score-big" style="color:#2e7d32">{ai_disp}'
            f'<span style="font-size:1.4rem; color:#666"> / 5</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("AI 정성 분석")
    with c3:
        st.markdown("#### 종합 투자 매력도")
        st.markdown(
            f'<div class="score-big" style="color:{color}">{total_score}'
            f'<span style="font-size:1.4rem; color:#666"> / 10</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(quant_result.get("grade", ""))

    # Gauge chart
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=total_score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "투자 매력도 (10점 만점)", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 10]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 3],  "color": "#ffcdd2"},
                    {"range": [3, 5],  "color": "#fff9c4"},
                    {"range": [5, 7],  "color": "#c8e6c9"},
                    {"range": [7, 10], "color": "#a5d6a7"},
                ],
                "threshold": {
                    "line": {"color": "#333", "width": 3},
                    "thickness": 0.75,
                    "value": total_score,
                },
            },
        )
    )
    fig_gauge.update_layout(height=300)
    st.plotly_chart(fig_gauge, use_container_width=True, key=f"chart_gauge_{company_name}")

    # Investment thesis & DCA recommendation
    if investment_data and has_api_key:
        st.markdown("---")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### 💡 투자 논거")
            thesis = investment_data.get("investment_thesis", "")
            if thesis:
                st.markdown(f'<div class="card">{thesis}</div>', unsafe_allow_html=True)

            st.markdown("#### ⚠️ 주요 위험 요인")
            for r in investment_data.get("key_risks", []):
                st.markdown(f"• {r}")

            st.markdown("#### 🎯 매수 신호")
            for t in investment_data.get("buy_triggers", []):
                st.markdown(f"✅ {t}")

            horizon = investment_data.get("investment_horizon", "")
            if horizon:
                st.info(f"⏱ 추천 투자 기간: **{horizon}**")

        with col_right:
            dca_rec = investment_data.get("dca_recommendation", {})
            if dca_rec:
                st.markdown("#### 💰 적립식 투자 비중 추천")
                stock_pct = dca_rec.get("individual_stock_pct", 30)
                index_pct = dca_rec.get("index_fund_pct", 70)

                fig_pie = go.Figure(
                    go.Pie(
                        labels=[f"{company_name} ({stock_pct}%)", f"S&P 500 지수 ({index_pct}%)"],
                        values=[stock_pct, index_pct],
                        marker_colors=["#1e4d7b", "#90a4ae"],
                        hole=0.45,
                        textinfo="label+percent",
                    )
                )
                fig_pie.update_layout(height=280, showlegend=False)
                st.plotly_chart(fig_pie, use_container_width=True, key=f"chart_pie_{company_name}")

                rationale = dca_rec.get("rationale", "")
                strategy = dca_rec.get("dca_strategy", "")
                if rationale:
                    st.caption(f"**이유:** {rationale}")
                if strategy:
                    st.caption(f"**전략:** {strategy}")

    # DCA simulation
    st.markdown("---")
    st.subheader("📈 DCA 시뮬레이션 비교")
    st.caption(
        f"월 {monthly_amount:,.0f}원 적립 · {dca_years}년 · 수익률 기준 비교 (통화 무관)"
    )

    if dca_results:
        total_months = dca_years * 12
        total_invested = monthly_amount * total_months

        st.markdown(f"**총 납입 원금:** {total_invested:,.0f}원 ({monthly_amount:,.0f}원 × {total_months}개월)")
        st.markdown("---")

        col_d1, col_d2 = st.columns(2)

        def _dca_metric(col, label: str, result: dict, currency_label: str = "") -> None:
            with col:
                ret = result["return_pct"]
                invested = result["total_invested"]
                final = result["final_value_units"]
                profit = final - invested

                color_d = "normal" if ret >= 0 else "inverse"
                st.metric(
                    label,
                    f"{ret:+.2f}%",
                    f"{'▲' if ret >= 0 else '▼'} {abs(profit):,.0f}{currency_label} 수익",
                    delta_color=color_d,
                )
                st.caption(f"납입 원금: {invested:,.0f}{currency_label}  →  최종 평가액: {final:,.0f}{currency_label}")

        if "stock" in dca_results:
            _dca_metric(col_d1, f"📊 {company_name}", dca_results["stock"], currency_label=f" {currency}")
        if "sp500" in dca_results:
            _dca_metric(col_d2, "📊 S&P 500 (SPY)", dca_results["sp500"], currency_label=" USD")

        # Normalised price chart
        if "stock" in dca_results and "sp500" in dca_results:
            s_prices = dca_results["stock"]["prices"]
            i_prices = dca_results["sp500"]["prices"]
            s_norm = s_prices / s_prices.iloc[0] * 100
            i_norm = i_prices / i_prices.iloc[0] * 100

            fig_dca = go.Figure()
            fig_dca.add_trace(
                go.Scatter(x=s_norm.index, y=s_norm.values,
                           name=company_name, line=dict(color="#1e4d7b", width=2))
            )
            fig_dca.add_trace(
                go.Scatter(x=i_norm.index, y=i_norm.values,
                           name="S&P 500", line=dict(color="#c62828", width=2, dash="dash"))
            )
            fig_dca.add_hline(y=100, line_dash="dot", line_color="gray",
                              annotation_text="기준 (100)")
            fig_dca.update_layout(
                title=f"주가 성과 비교 (기준: {dca_years}년 전 = 100)",
                xaxis_title="날짜", yaxis_title="성과 지수",
                height=380, hovermode="x unified",
            )
            st.plotly_chart(fig_dca, use_container_width=True, key=f"chart_dca_{company_name}")
    else:
        st.info("종목 코드 입력 시 DCA 시뮬레이션이 계산됩니다.")


# ──────────────────────────────────────────────
# Tab 5 – Supply / Demand (수급 분석)
# ──────────────────────────────────────────────

def render_tab_supply_demand(
    sd_data: dict,
    company_name: str,
) -> None:
    st.markdown('<span class="step-badge">5단계 · 수급 분석</span>', unsafe_allow_html=True)
    st.subheader("💰 수급 분석 — 세력의 움직임을 추적")
    st.caption(
        "가격·거래량 기반 기술지표(OBV·MFI·CMF)로 기관/세력의 매집 또는 분산 여부를 추정합니다. "
        "yfinance 데이터 한계로 직접 기관/개인 순매수 데이터는 제공되지 않으며, "
        "지표 해석은 참고 목적으로만 활용하세요."
    )

    if not sd_data or "history" not in sd_data:
        st.warning("⚠️ 수급 분석 데이터를 불러올 수 없습니다. 종목 코드와 인터넷 연결을 확인하세요.")
        return

    df                    = sd_data["history"]
    overall_signal        = sd_data.get("overall_signal", "분석 불가")
    signal_emoji          = sd_data.get("signal_emoji", "⚪")
    signal_color          = sd_data.get("signal_color", "gray")
    acc_signals           = sd_data.get("accumulation_signals", 0)
    dist_signals          = sd_data.get("distribution_signals", 0)
    patterns              = sd_data.get("patterns", [])
    latest_mfi            = sd_data.get("latest_mfi", 50.0)
    latest_cmf            = sd_data.get("latest_cmf", 0.0)
    latest_rsi            = sd_data.get("latest_rsi", 50.0)
    price_change_5d       = sd_data.get("price_change_5d", 0.0)
    price_change_20d      = sd_data.get("price_change_20d", 0.0)
    vol_ratio             = sd_data.get("vol_ratio", 1.0)
    obv_trend             = sd_data.get("obv_trend", "—")
    obv_trend_detail      = sd_data.get("obv_trend_detail", "")

    # ── 종합 신호 배너 ────────────────────────────────────────────────
    banner_bg = {
        "green":  "linear-gradient(135deg, #1b5e20 0%, #388e3c 100%)",
        "red":    "linear-gradient(135deg, #b71c1c 0%, #e53935 100%)",
        "orange": "linear-gradient(135deg, #e65100 0%, #ff9800 100%)",
    }.get(signal_color, "linear-gradient(135deg, #37474f 0%, #607d8b 100%)")

    st.markdown(
        f"""
        <div style="
            background:{banner_bg};
            padding:1.5rem 2rem;
            border-radius:12px;
            color:white;
            text-align:center;
            margin-bottom:1.4rem;
        ">
          <div style="font-size:2.8rem">{signal_emoji}</div>
          <div style="font-size:1.6rem; font-weight:800; margin:0.2rem 0">{overall_signal}</div>
          <div style="opacity:0.9; font-size:0.9rem">
            매집 신호 {acc_signals}개 / 분산 신호 {dist_signals}개 (총 4개 지표 기준)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 핵심 지표 요약 카드 ──────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    def _mfi_color(v: float) -> str:
        if v >= 70: return "#b71c1c"
        if v >= 55: return "#2e7d32"
        if v <= 30: return "#e65100"
        return "#555"

    def _cmf_color(v: float) -> str:
        return "#2e7d32" if v >= 0.05 else ("#b71c1c" if v <= -0.05 else "#555")

    def _rsi_color(v: float) -> str:
        if v >= 70: return "#b71c1c"
        if v <= 30: return "#1565c0"
        return "#555"

    with c1:
        st.metric("OBV 추세", obv_trend,
                  help="On-Balance Volume — 거래량 기반 누적 매수/매도 추이")
    with c2:
        mfi_lbl = "과매수" if latest_mfi >= 70 else ("과매도" if latest_mfi <= 30 else "중립")
        st.metric(f"MFI ({mfi_lbl})", f"{latest_mfi:.0f}",
                  help="Money Flow Index — 자금 유입/유출 강도 (0-100, 70이상=과매수, 30이하=과매도)")
    with c3:
        cmf_lbl = "유입" if latest_cmf > 0.05 else ("유출" if latest_cmf < -0.05 else "중립")
        st.metric(f"CMF ({cmf_lbl})", f"{latest_cmf:+.2f}",
                  help="Chaikin Money Flow — 세력 자금 흐름 (-1~+1, 양수=매집, 음수=분산)")
    with c4:
        rsi_lbl = "과매수" if latest_rsi >= 70 else ("과매도" if latest_rsi <= 30 else "중립")
        st.metric(f"RSI ({rsi_lbl})", f"{latest_rsi:.0f}",
                  help="Relative Strength Index — 상대강도지수 (70이상=과매수, 30이하=과매도)")
    with c5:
        st.metric("5일 거래량비율", f"{vol_ratio:.1f}x",
                  delta=f"5d가격 {price_change_5d:+.1f}%",
                  delta_color="normal" if price_change_5d >= 0 else "inverse",
                  help="최근 5일 평균거래량 / 최근 20일 평균거래량. 1.0 이상이면 거래량 증가")

    st.markdown("---")

    # ── 감지된 패턴 목록 ─────────────────────────────────────────────
    st.markdown("#### 📋 감지된 수급 패턴")
    for p in patterns:
        st.markdown(p)

    st.markdown("---")

    # ── 차트 1: 가격 + 거래량 (1개월) ───────────────────────────────
    st.markdown("#### 📈 최근 1개월 가격·거래량 흐름")
    recent = df.tail(22)
    fig_pv = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.05,
        subplot_titles=(f"{company_name} 가격 (1개월)", "거래량"),
    )
    fig_pv.add_trace(
        go.Candlestick(
            x=recent.index,
            open=recent["Open"], high=recent["High"],
            low=recent["Low"],   close=recent["Close"],
            name="캔들",
            increasing_line_color="#2e7d32",
            decreasing_line_color="#c62828",
        ),
        row=1, col=1,
    )
    if "MA5" in recent.columns:
        fig_pv.add_trace(
            go.Scatter(x=recent.index, y=recent["MA5"],
                       name="MA5", line=dict(color="#1565c0", width=1.2, dash="dot")),
            row=1, col=1,
        )
    if "MA20" in recent.columns:
        fig_pv.add_trace(
            go.Scatter(x=recent.index, y=recent["MA20"],
                       name="MA20", line=dict(color="#ff8f00", width=1.5)),
            row=1, col=1,
        )
    # 볼린저 밴드
    if "BB_Upper" in recent.columns and "BB_Lower" in recent.columns:
        fig_pv.add_trace(
            go.Scatter(x=recent.index, y=recent["BB_Upper"],
                       name="BB 상단", line=dict(color="rgba(150,150,150,0.5)", width=1)),
            row=1, col=1,
        )
        fig_pv.add_trace(
            go.Scatter(x=recent.index, y=recent["BB_Lower"],
                       name="BB 하단", line=dict(color="rgba(150,150,150,0.5)", width=1),
                       fill="tonexty", fillcolor="rgba(200,200,200,0.10)"),
            row=1, col=1,
        )

    # 거래량 바 (MA20 대비 색 구분)
    vol_colors_list = []
    for idx_r in range(len(recent)):
        c_now  = float(recent["Close"].iloc[idx_r])
        c_prev = float(recent["Close"].iloc[idx_r - 1]) if idx_r > 0 else c_now
        vol_colors_list.append("#2e7d32" if c_now >= c_prev else "#c62828")

    fig_pv.add_trace(
        go.Bar(x=recent.index, y=recent["Volume"],
               name="거래량", marker_color=vol_colors_list, showlegend=False),
        row=2, col=1,
    )
    if "Vol_MA20" in recent.columns:
        fig_pv.add_trace(
            go.Scatter(x=recent.index, y=recent["Vol_MA20"],
                       name="거래량 MA20", line=dict(color="#ff8f00", width=1.5)),
            row=2, col=1,
        )
    fig_pv.update_layout(
        height=520, hovermode="x unified", showlegend=True,
        xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(fig_pv, use_container_width=True, key=f"chart_sd_price_{company_name}")

    # ── 차트 2: OBV + CMF ────────────────────────────────────────────
    st.markdown("#### 📊 OBV (누적 순매수량) & CMF (세력 자금 흐름)")
    fig_obv = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.08,
        subplot_titles=("OBV (On-Balance Volume)", "CMF (Chaikin Money Flow)"),
    )
    if "OBV" in df.columns:
        obv_series = df["OBV"].tail(60)
        obv_is_rising = float(obv_series.iloc[-1]) >= float(obv_series.iloc[0])
        obv_color = "#2e7d32" if obv_is_rising else "#c62828"
        obv_fill  = "rgba(46,125,50,0.09)" if obv_is_rising else "rgba(198,40,40,0.09)"
        fig_obv.add_trace(
            go.Scatter(x=obv_series.index, y=obv_series.values,
                       name="OBV", line=dict(color=obv_color, width=2),
                       fill="tozeroy", fillcolor=obv_fill),
            row=1, col=1,
        )
    if "CMF" in df.columns:
        cmf_series = df["CMF"].tail(60)
        cmf_vals = cmf_series.values
        cmf_colors = ["#2e7d32" if v >= 0 else "#c62828" for v in cmf_vals]
        fig_obv.add_trace(
            go.Bar(x=cmf_series.index, y=cmf_vals,
                   name="CMF", marker_color=cmf_colors),
            row=2, col=1,
        )
        fig_obv.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
        fig_obv.add_hline(y=0.1, line_dash="dot", line_color="#2e7d32",
                          annotation_text="+0.10 매집선", annotation_position="right",
                          row=2, col=1)
        fig_obv.add_hline(y=-0.1, line_dash="dot", line_color="#c62828",
                          annotation_text="-0.10 분산선", annotation_position="right",
                          row=2, col=1)
    fig_obv.update_layout(height=440, hovermode="x unified", showlegend=False)
    st.plotly_chart(fig_obv, use_container_width=True, key=f"chart_sd_obv_{company_name}")

    # ── 차트 3: MFI + RSI ────────────────────────────────────────────
    st.markdown("#### 🔢 MFI (자금 유입 강도) & RSI (상대강도)")
    fig_mfi = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.5],
        vertical_spacing=0.08,
        subplot_titles=("MFI (Money Flow Index)", "RSI"),
    )
    if "MFI" in df.columns:
        mfi_series = df["MFI"].tail(60)
        fig_mfi.add_trace(
            go.Scatter(x=mfi_series.index, y=mfi_series.values,
                       name="MFI", line=dict(color="#6a1b9a", width=2)),
            row=1, col=1,
        )
        for y_val, color, label in [(80, "#c62828", "과매수"), (50, "gray", "중립"), (20, "#1565c0", "과매도")]:
            fig_mfi.add_hline(y=y_val, line_dash="dash", line_color=color,
                              annotation_text=f"{y_val} {label}", annotation_position="right",
                              row=1, col=1)
    if "RSI" in df.columns:
        rsi_series = df["RSI"].tail(60)
        fig_mfi.add_trace(
            go.Scatter(x=rsi_series.index, y=rsi_series.values,
                       name="RSI", line=dict(color="#1565c0", width=2)),
            row=2, col=1,
        )
        for y_val, color, label in [(70, "#c62828", "과매수"), (50, "gray", "중립"), (30, "#1565c0", "과매도")]:
            fig_mfi.add_hline(y=y_val, line_dash="dash", line_color=color,
                              annotation_text=f"{y_val} {label}", annotation_position="right",
                              row=2, col=1)
    fig_mfi.update_layout(height=420, hovermode="x unified", showlegend=False,
                          yaxis=dict(range=[0, 100]), yaxis2=dict(range=[0, 100]))
    st.plotly_chart(fig_mfi, use_container_width=True, key=f"chart_sd_mfi_{company_name}")

    # ── 해석 가이드 ──────────────────────────────────────────────────
    with st.expander("📖 수급 지표 해석 가이드"):
        st.markdown("""
**OBV (On-Balance Volume)**
- 주가가 전일보다 상승하면 거래량 더하고, 하락하면 빼는 누적 지표
- **OBV 상승 + 주가 상승** → 진짜 상승 (세력 매집 확인)
- **OBV 하락 + 주가 상승** → 가짜 상승 (흔들기 의심, 세력 분산 중)
- **OBV 상승 + 주가 횡보** → 조용한 매집 신호

**CMF (Chaikin Money Flow, -1~+1)**
- 0.1 이상 → 세력 자금 순유입 (매집 신호)
- -0.1 이하 → 세력 자금 순유출 (분산/매도 신호)
- -0.1~+0.1 → 중립 (추세 불명확)

**MFI (Money Flow Index, 0~100)**
- 거래량 가중 RSI로 자금 유입 강도를 측정
- 80 이상 → 과매수 구간 (단기 고점 주의)
- 20 이하 → 과매도 구간 (저가 매수 기회 탐색)
- 50~60 → 완만한 자금 유입 (매집 진행 가능)

**매집 vs 흔들기 구분법**
| 패턴 | 설명 |
|------|------|
| 주가↑ + 거래량↑ + OBV↑ | 세력 매집 확인 (강한 매수 신호) |
| 주가↓ + 거래량↑ + OBV↓ | 세력 분산/투매 (매도 주의) |
| 주가↑ + 거래량↓ + OBV↓ | 흔들기 의심 (세력이 고가에 팔며 개인 유인) |
| 주가↓ + 거래량↓ | 자연스러운 조정 (관망 권장) |

> ⚠️ 단기 지표는 노이즈가 많습니다. 최소 2~3개 지표가 동시에 신호를 낼 때만 의미 있는 신호로 해석하세요.
        """)


# ──────────────────────────────────────────────
# Single-ticker data collection (캐시 포함, UI 없음)
# ──────────────────────────────────────────────

def _collect_ticker_data(
    ticker_input: str,
    api_key: str,
    monthly_amount: float,
    dca_years: int,
    force_refresh: bool,
    agent,
    scorer,
    on_status=None,
) -> dict | None:
    """단일 종목 데이터 수집 + AI 분석. Streamlit UI 없는 순수 함수.

    Returns:
        data dict (company_name, metrics, ... 포함)
        _cache_meta 키가 있으면 캐시 히트, None이면 신규 분석
    """

    def _s(msg: str) -> None:
        if on_status:
            on_status(msg)

    # ── 캐시 확인 ─────────────────────────────
    if not force_refresh:
        try:
            raw_norm = ticker_input.strip().upper().replace(" ", "")
            # 6자리 한국 코드: 감지된 거래소 캐시를 우선 조회, 반대쪽도 폴백으로 확인
            if "." not in raw_norm and raw_norm.isdigit() and len(raw_norm) == 6:
                detected = FinancialDataFetcher._detect_korean_exchange(raw_norm)
                other = f"{raw_norm}.KQ" if detected.endswith(".KS") else f"{raw_norm}.KS"
                cache_candidates = [detected, other]
            else:
                cache_candidates = [FinancialDataFetcher._resolve_ticker(ticker_input)]

            for candidate in cache_candidates:
                if cache_manager.is_valid(candidate):
                    cached = cache_manager.load(candidate)
                    if cached:
                        d = dict(cached["data"])
                        # 현재가는 캐시와 무관하게 항상 실시간 조회
                        try:
                            live_fetcher = FinancialDataFetcher(candidate)
                            live_price = live_fetcher.get_live_price()
                            if live_price:
                                d["metrics"] = {**d["metrics"], "current_price": live_price}
                        except Exception:
                            pass
                        d["_cache_meta"] = {
                            "cached_at":    cached["cached_at"],
                            "quarter":      cached["quarter"],
                            "next_refresh": cached["next_refresh"],
                        }
                        return d
        except Exception:
            pass

    # ── 데이터 수집 ───────────────────────────
    _s(f"📡 {ticker_input} 데이터 수집 중…")
    try:
        fetcher = FinancialDataFetcher(ticker_input)
        company_name = fetcher.get_company_name()
    except Exception:
        return None

    _s(f"📊 {company_name} 재무제표 로딩…")
    financials     = fetcher.get_financials_3yr()
    metrics        = fetcher.get_key_metrics()
    price_history  = fetcher.get_price_history()
    profit_margins = fetcher.calculate_net_profit_margin()
    sector         = fetcher.get_sector()
    industry       = fetcher.get_industry()
    currency       = fetcher.get_currency()

    _s(f"🏭 {company_name} 동종 업계 비교…")
    peer_df       = fetcher.get_peer_metrics()
    peer_averages = scorer.calculate_peer_averages(peer_df)

    _s(f"💰 DCA 시뮬레이션…")
    dca_results  = fetcher.calculate_dca_comparison(monthly_amount, dca_years)
    quant_result = scorer.calculate_score(metrics, peer_averages)

    plain_summary       = ""
    undervaluation      = {}
    investment_data     = {}
    business_sector_info: dict = {}

    if agent:
        _s(f"🤖 {company_name} AI 분석 중…")
        fin_summary = _sanitize_json({
            "company":  company_name,
            "sector":   sector,
            "industry": industry,
            "metrics":  {k: v for k, v in metrics.items() if v is not None},
            "profit_margin_trend": profit_margins.to_dict() if not profit_margins.empty else {},
        })
        try:
            plain_summary = agent.summarize_financials(fin_summary)
        except Exception as e:
            plain_summary = _make_fallback_summary(metrics, profit_margins, company_name, sector)
            _s(f"⚠️ AI 요약 실패 ({e}) — 자동 요약으로 대체")

        try:
            business_sector_info = agent.analyze_business_and_sector_trend(
                company_name, fetcher.ticker, sector, industry
            )
        except Exception as e:
            business_sector_info = {}
            _s(f"⚠️ 사업/섹터 분석 실패 ({e})")

        try:
            undervaluation = agent.analyze_undervaluation(
                metrics,
                _sanitize_json({
                    "peer_averages": peer_averages,
                    "peers": peer_df.to_dict() if not peer_df.empty else {},
                }),
            )
        except Exception as e:
            undervaluation = {"summary": f"분석 실패: {e}", "is_undervalued": False}

        try:
            investment_data = agent.generate_investment_score(
                {
                    "company":    company_name,
                    "sector":     sector,
                    "metrics":    {k: v for k, v in metrics.items() if v is not None},
                    "quant_score": quant_result["total_score"],
                    "undervaluation": undervaluation,
                },
                quant_result["total_score"],
            )
        except Exception as e:
            investment_data = {"ai_score": 0, "score_reasoning": f"실패: {e}"}

    data: dict = {
        "company_name":        company_name,
        "sector":              sector,
        "industry":            industry,
        "currency":            currency,
        "metrics":             metrics,
        "financials":          financials,
        "price_history":       price_history,
        "profit_margins":      profit_margins,
        "peer_df":             peer_df,
        "dca_results":         dca_results,
        "plain_summary":       plain_summary,
        "undervaluation":      undervaluation,
        "investment_data":     investment_data,
        "business_sector_info": business_sector_info,
        "quant_result":        quant_result,
        "image_data":          None,
    }

    # ── 수급 분석 (캐시 제외 — 매번 신선한 데이터로) ──────────────
    _s(f"📊 {company_name} 수급 분석 중…")
    try:
        sd_data = fetcher.get_supply_demand_data()
    except Exception:
        sd_data = {}
    data["supply_demand"] = sd_data

    # 캐시 저장 (직렬화 가능한 키만 저장)
    try:
        cache_manager.save(fetcher.ticker, data)
    except Exception:
        pass

    data["_cache_meta"] = None  # 신규 분석 표시
    return data


# ──────────────────────────────────────────────
# Results renderer  (live 분석 & 캐시 로드 공용)
# ──────────────────────────────────────────────

def _render_results(
    data: dict,
    api_key: str,
    monthly_amount: float,
    dca_years: int,
    cache_info: dict | None = None,
) -> None:
    company_name        = data["company_name"]
    sector              = data["sector"]
    industry            = data["industry"]
    currency            = data["currency"]
    metrics             = data.get("metrics", {})
    financials          = data.get("financials", pd.DataFrame())
    price_history       = data.get("price_history", pd.DataFrame())
    profit_margins      = data.get("profit_margins", pd.Series(dtype=float))
    peer_df             = data.get("peer_df", pd.DataFrame())
    dca_results         = data.get("dca_results", {})
    plain_summary       = data.get("plain_summary", "")
    undervaluation      = data.get("undervaluation", {})
    investment_data     = data.get("investment_data", {})
    business_sector_info = data.get("business_sector_info", {})
    quant_result        = data.get("quant_result", {})
    image_data          = data.get("image_data")
    supply_demand        = data.get("supply_demand", {})

    if cache_info:
        next_r = cache_info["next_refresh"]
        quarter = cache_info["quarter"]
        cached_at = cache_info["cached_at"]
        st.info(
            f"📦 캐시된 분석 결과 · **{cached_at}** 저장 · "
            f"다음 분기 갱신 예정: **{next_r}** ({quarter})  "
            f"　*(사이드바 🔄 체크 후 재분석하면 최신 데이터로 업데이트됩니다)*"
        )

    st.markdown(
        f"""
        <div class="hero">
          <h1>📋 {company_name} 분석 결과</h1>
          <p>{sector} · {industry} · 통화: {currency}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        price = metrics.get("current_price")
        mc    = metrics.get("market_cap")
        per   = metrics.get("pe_ratio")
        pbr   = metrics.get("pb_ratio")
        with c1:
            st.metric("현재 주가", f"{price:,.2f} {currency}" if price else "N/A")
        with c2:
            st.metric("시가총액", fmt_usd(mc) if currency == "USD" else fmt_number(mc, currency))
        with c3:
            st.metric("PER", fmt_ratio(per))
        with c4:
            st.metric("PBR", fmt_ratio(pbr))

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 재무 데이터", "💬 AI 해석", "🔍 저평가 분석", "🏆 투자 점수 & 전략", "💰 수급 분석"]
    )
    with tab1:
        render_tab_financials(
            None, financials, metrics, profit_margins, price_history,
            company_name, image_data,
        )
    with tab2:
        render_tab_ai_summary(plain_summary, metrics, bool(api_key), business_sector_info)
    with tab3:
        render_tab_undervaluation(
            quant_result, undervaluation, peer_df, metrics, company_name, bool(api_key)
        )
    with tab4:
        render_tab_investment_score(
            quant_result, investment_data, dca_results,
            monthly_amount, dca_years, company_name, currency, bool(api_key),
        )
    with tab5:
        # 수급 데이터가 캐시에서 없으면 실시간 재조회
        sd = supply_demand
        if not sd:
            try:
                from data.fetcher import FinancialDataFetcher as _FDF
                _tmp = _FDF(company_name)
                sd = _tmp.get_supply_demand_data()
            except Exception:
                sd = {}
        render_tab_supply_demand(sd, company_name)


# ──────────────────────────────────────────────
# Multi-ticker comparison & AI recommendation
# ──────────────────────────────────────────────

def run_compare_analysis(cfg: dict, tickers: list[str]) -> None:
    """2개 이상 종목을 비교 분석하고 AI 추천 종목을 선정."""
    api_key        = cfg["api_key"]
    monthly_amount = cfg["monthly_amount"]
    dca_years      = cfg["dca_years"]
    force_refresh  = cfg.get("force_refresh", False)

    # 최대 5개로 제한
    if len(tickers) > 5:
        st.warning(f"⚠️ 최대 5개 종목까지 비교 가능합니다. 처음 5개만 분석합니다.")
        tickers = tickers[:5]

    agent  = AnalystAgent(api_key, provider=cfg.get("provider", "openai")) if api_key else None
    scorer = QuantScorer()

    st.markdown(
        f"""
        <div class="hero">
          <h1>⚖️ 종목 비교 분석</h1>
          <p>{" vs ".join(tickers)} · {len(tickers)}개 종목 퀀트 비교 & AI 추천</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 각 종목 데이터 수집 ────────────────────
    prog_ph   = st.progress(0)
    status_ph = st.empty()
    all_data: dict[str, dict] = {}
    failed: list[str] = []

    for i, ticker in enumerate(tickers):
        prog_ph.progress(int(i / len(tickers) * 85))

        data = _collect_ticker_data(
            ticker, api_key, monthly_amount, dca_years, force_refresh,
            agent, scorer,
            on_status=lambda msg, t=ticker: status_ph.text(f"[{t}] {msg}"),
        )
        if data:
            all_data[ticker] = data
        else:
            failed.append(ticker)
            st.warning(f"⚠️ {ticker} 데이터 수집 실패 — 분석에서 제외됩니다.")

    prog_ph.progress(88)
    status_ph.empty()

    if len(all_data) < 1:
        st.error("분석 가능한 종목이 없습니다. 종목 코드를 확인해주세요.")
        prog_ph.empty()
        return

    # 1개만 남은 경우 단일 분석으로 렌더링
    if len(all_data) == 1:
        prog_ph.empty()
        ticker = list(all_data.keys())[0]
        d = all_data[ticker]
        cm = d.get("_cache_meta")
        _render_results(d, api_key, monthly_amount, dca_years, cache_info=cm)
        return

    # ── 요약 목록 생성 (AI 비교용) ─────────────
    summaries: list[dict] = []
    for ticker, d in all_data.items():
        qr  = d.get("quant_result", {})
        inv = d.get("investment_data", {})
        ai_score = float(inv.get("ai_score", 0)) if inv else 0.0
        m = d.get("metrics", {})
        summaries.append({
            "ticker":             ticker,
            "company_name":       d["company_name"],
            "sector":             d["sector"],
            "quant_score":        round(qr.get("total_score", 0), 2),
            "ai_score":           round(ai_score, 1),
            "total_score":        round(qr.get("total_score", 0) + ai_score, 2),
            "per":                m.get("pe_ratio"),
            "pbr":                m.get("pb_ratio"),
            "profit_margin":      m.get("profit_margin"),
            "undervaluation_level": d.get("undervaluation", {}).get("undervaluation_level", ""),
            "grade":              qr.get("grade", ""),
        })

    summaries.sort(key=lambda x: x["total_score"], reverse=True)

    # ── AI 비교 추천 ─────────────────────────
    recommendation: dict = {}
    if agent:
        status_ph.text("🤖 AI 종목 비교 및 최적 추천 분석 중…")
        try:
            recommendation = agent.compare_and_recommend(summaries)
        except Exception as e:
            recommendation = {
                "recommended_ticker":  summaries[0]["ticker"],
                "recommended_company": summaries[0]["company_name"],
                "reasoning": f"AI 추천 분석 실패: {e}",
                "market_context": "",
                "rank_list": [],
                "caution": "",
            }
        status_ph.empty()

    prog_ph.progress(100)
    prog_ph.empty()

    # ── 추천 배너 ─────────────────────────────
    rec_ticker  = recommendation.get("recommended_ticker", "")
    rec_company = recommendation.get("recommended_company", "")

    if rec_company:
        st.markdown(
            f"""
            <div class="recommend-banner">
              <div style="font-size:2.5rem; margin-bottom:0.3rem">🏆</div>
              <h2>AI 추천 종목: {rec_company}</h2>
              <p>{recommendation.get("market_context", "")}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="card">{recommendation.get("reasoning", "")}</div>',
            unsafe_allow_html=True,
        )
        if recommendation.get("caution"):
            st.warning(f"⚠️ {recommendation['caution']}")

    st.markdown("---")

    # ── 비교 테이블 ───────────────────────────
    st.subheader("📊 종목별 퀀트 점수 비교")
    medals = ["🥇", "🥈", "🥉", "④", "⑤"]
    rows = []
    for idx, s in enumerate(summaries):
        rows.append({
            "순위":          medals[idx] if idx < len(medals) else str(idx + 1),
            "종목코드":       s["ticker"],
            "회사명":         s["company_name"],
            "섹터":           s["sector"],
            "퀀트점수(5점)":  f"{s['quant_score']:.2f}",
            "AI점수(5점)":    f"{s['ai_score']:.1f}" if s["ai_score"] > 0 else "-",
            "종합점수(10점)": f"{s['total_score']:.1f}",
            "PER":           f"{s['per']:.1f}" if s["per"] else "-",
            "PBR":           f"{s['pbr']:.2f}" if s["pbr"] else "-",
            "저평가":         s["undervaluation_level"] or "-",
            "등급":           s["grade"],
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # ── 점수 비교 차트 ────────────────────────
    companies    = [s["company_name"] for s in summaries]
    quant_scores = [s["quant_score"] for s in summaries]
    ai_scores    = [s["ai_score"] for s in summaries]
    bar_colors   = [
        "#2e7d32" if (s["ticker"] == rec_ticker or s["company_name"] == rec_company)
        else "#1e4d7b"
        for s in summaries
    ]

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        name="퀀트점수", x=companies, y=quant_scores,
        marker_color=bar_colors, text=[f"{v:.2f}" for v in quant_scores],
        textposition="inside",
    ))
    if any(s["ai_score"] > 0 for s in summaries):
        fig_bar.add_trace(go.Bar(
            name="AI점수", x=companies, y=ai_scores,
            marker_color="#66bb6a",
            text=[f"{v:.1f}" if v > 0 else "" for v in ai_scores],
            textposition="inside",
        ))
    fig_bar.add_hline(y=5, line_dash="dot", line_color="orange",
                      annotation_text="5점 기준선")
    fig_bar.update_layout(
        title="종목별 종합 점수 비교 (초록=AI 추천)",
        barmode="stack",
        height=380,
        yaxis=dict(range=[0, 10], title="점수"),
        showlegend=True,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── AI 순위 근거 ──────────────────────────
    if recommendation.get("rank_list"):
        st.markdown("#### 🤖 AI 종합 순위 근거")
        for item in recommendation["rank_list"]:
            medal = medals[item["rank"] - 1] if 1 <= item["rank"] <= len(medals) else f"{item['rank']}위"
            st.markdown(f"**{medal} {item['rank']}위 — {item['company']}** (`{item['ticker']}`)")
            st.caption(f"↪ {item.get('reason', '')}")

    st.markdown("---")

    # ── 종목별 상세 분석 (expanders) ──────────
    st.subheader("🔎 종목별 상세 분석")
    for s in summaries:
        ticker = s["ticker"]
        d      = all_data[ticker]
        is_rec = ticker == rec_ticker or s["company_name"] == rec_company
        label  = f"{'⭐ ' if is_rec else ''}{ticker} — {s['company_name']}"
        if is_rec:
            label += " (AI 추천)"

        with st.expander(label, expanded=is_rec):
            cm = d.get("_cache_meta")
            _render_results(d, api_key, monthly_amount, dca_years, cache_info=cm)


# ──────────────────────────────────────────────
# Main orchestration
# ──────────────────────────────────────────────

def run_analysis(cfg: dict) -> None:
    api_key = cfg["api_key"]
    ticker_input = cfg["ticker_input"]
    uploaded_image = cfg["uploaded_image"]
    monthly_amount = cfg["monthly_amount"]
    dca_years = cfg["dca_years"]

    agent = AnalystAgent(api_key, provider=cfg.get("provider", "openai")) if api_key else None
    scorer = QuantScorer()

    # ── 캐시 확인 ─────────────────────────────
    force_refresh = cfg.get("force_refresh", False)
    if ticker_input and not force_refresh:
        raw_norm = ticker_input.strip().upper().replace(" ", "")
        if "." not in raw_norm and raw_norm.isdigit() and len(raw_norm) == 6:
            detected = FinancialDataFetcher._detect_korean_exchange(raw_norm)
            other = f"{raw_norm}.KQ" if detected.endswith(".KS") else f"{raw_norm}.KS"
            cache_candidates = [detected, other]
        else:
            cache_candidates = [FinancialDataFetcher._resolve_ticker(ticker_input)]
        for candidate in cache_candidates:
            if cache_manager.is_valid(candidate):
                cached = cache_manager.load(candidate)
                if cached:
                    render_data = dict(cached["data"])
                    # 현재가는 항상 실시간 조회
                    try:
                        live_price = FinancialDataFetcher(candidate).get_live_price()
                        if live_price:
                            render_data["metrics"] = {**render_data["metrics"], "current_price": live_price}
                    except Exception:
                        pass
                    _render_results(
                        data=render_data,
                        api_key=api_key,
                        monthly_amount=monthly_amount,
                        dca_years=dca_years,
                        cache_info={
                            "cached_at":    cached["cached_at"],
                            "quarter":      cached["quarter"],
                            "next_refresh": cached["next_refresh"],
                        },
                    )
                    return

    status = st.empty()
    progress = st.progress(0)

    # ── Collect data ──────────────────────────
    status.text("📡 데이터 수집 중…")
    progress.progress(10)

    fetcher: FinancialDataFetcher | None = None
    image_data: dict | None = None
    company_name = "분석 대상"

    if uploaded_image and agent:
        status.text("🔍 이미지에서 재무 데이터 추출 중 (AI Vision)…")
        img_bytes = uploaded_image.read()
        try:
            image_data = agent.analyze_financial_image(img_bytes)
            company_name = image_data.get("company_name", "알 수 없음")
            st.success(f"✅ 이미지 분석 완료 — {company_name}")
        except Exception as e:
            st.error(f"이미지 분석 실패: {e}")
            return

    elif ticker_input:
        try:
            fetcher = FinancialDataFetcher(ticker_input)
            company_name = fetcher.get_company_name()
            if company_name == fetcher.ticker:
                st.warning(f"⚠️ '{fetcher.ticker}' 데이터가 제한적입니다. Yahoo Finance 요청 한도일 수 있으니 잠시 후 재시도해주세요.")
            status.text(f"📊 {company_name} 데이터 수집 중…")
        except Exception as e:
            st.error(f"티커 조회 실패 ({ticker_input}): {e}\n\n💡 **해결 방법:** `pip install --upgrade yfinance` 실행 후 재시도")
            return
    else:
        st.warning("API 키가 필요합니다 (이미지 모드).")
        return

    # ── Fetch all financial data ───────────────
    progress.progress(30)
    financials = fetcher.get_financials_3yr() if fetcher else pd.DataFrame()
    metrics = fetcher.get_key_metrics() if fetcher else {}
    price_history = fetcher.get_price_history() if fetcher else pd.DataFrame()
    profit_margins = fetcher.calculate_net_profit_margin() if fetcher else pd.Series(dtype=float)
    sector = fetcher.get_sector() if fetcher else ""
    industry = fetcher.get_industry() if fetcher else ""
    currency = fetcher.get_currency() if fetcher else "KRW"

    progress.progress(45)
    status.text("🏭 동종 업계 데이터 수집 중…")
    peer_df = fetcher.get_peer_metrics() if fetcher else pd.DataFrame()
    peer_averages = scorer.calculate_peer_averages(peer_df)

    progress.progress(55)
    status.text("💰 DCA 시뮬레이션 계산 중…")
    dca_results = fetcher.calculate_dca_comparison(monthly_amount, dca_years) if fetcher else {}

    # ── AI analysis ───────────────────────────
    plain_summary           = ""
    undervaluation: dict    = {}
    investment_data: dict   = {}
    business_sector_info: dict = {}

    if agent:
        progress.progress(65)
        status.text("🤖 AI 재무 해석 중…")
        fin_summary = {
            "company": company_name,
            "sector": sector,
            "industry": industry,
            "metrics": {k: v for k, v in metrics.items() if v is not None},
            "profit_margin_trend": profit_margins.to_dict() if not profit_margins.empty else {},
        } if fetcher else (image_data or {})
        fin_summary = _sanitize_json(fin_summary)

        try:
            plain_summary = agent.summarize_financials(fin_summary)
        except Exception as e:
            plain_summary = _make_fallback_summary(
                metrics, profit_margins if fetcher else None, company_name, sector
            )
            status.text(f"⚠️ AI 요약 실패 — 자동 요약으로 대체 ({e})")

        if fetcher:
            progress.progress(70)
            status.text("🏢 사업 개요 & 섹터 트렌드 분석 중…")
            try:
                business_sector_info = agent.analyze_business_and_sector_trend(
                    company_name, fetcher.ticker, sector, industry
                )
            except Exception as e:
                business_sector_info = {}
                status.text(f"⚠️ 사업/섹터 분석 실패 ({e})")

            progress.progress(77)
            status.text("📈 저평가 분석 중…")
            try:
                undervaluation = agent.analyze_undervaluation(
                    metrics,
                    _sanitize_json({
                        "peer_averages": peer_averages,
                        "peers": peer_df.to_dict() if not peer_df.empty else {},
                    }),
                )
            except Exception as e:
                undervaluation = {"summary": f"분석 실패: {e}", "is_undervalued": False}

            progress.progress(87)
            status.text("🏆 투자 점수 산정 중…")
            quant_result = scorer.calculate_score(metrics, peer_averages)
            try:
                investment_data = agent.generate_investment_score(
                    {
                        "company": company_name,
                        "sector": sector,
                        "metrics": {k: v for k, v in metrics.items() if v is not None},
                        "quant_score": quant_result["total_score"],
                        "undervaluation": undervaluation,
                    },
                    quant_result["total_score"],
                )
            except Exception as e:
                investment_data = {"ai_score": 0, "score_reasoning": f"실패: {e}"}
        else:
            quant_result = scorer.calculate_score({}, {})
    else:
        quant_result = scorer.calculate_score(metrics, peer_averages) if fetcher else scorer.calculate_score({}, {})

    progress.progress(100)
    status.empty()
    progress.empty()

    # ── 수급 분석 (캐시 제외) ────────────────────
    _sd: dict = {}
    if fetcher:
        try:
            _sd = fetcher.get_supply_demand_data()
        except Exception:
            _sd = {}

    # ── 캐시 저장 ─────────────────────────────
    if fetcher:
        try:
            cache_manager.save(fetcher.ticker, {
                "company_name":        company_name,
                "sector":              sector,
                "industry":            industry,
                "currency":            currency,
                "metrics":             metrics,
                "financials":          financials,
                "price_history":       price_history,
                "profit_margins":      profit_margins,
                "peer_df":             peer_df,
                "dca_results":         dca_results,
                "plain_summary":       plain_summary,
                "undervaluation":      undervaluation,
                "investment_data":     investment_data,
                "business_sector_info": business_sector_info,
                "quant_result":        quant_result,
                "image_data":          None,
            })
        except Exception:
            pass  # 캐시 저장 실패는 비치명적

    # ── 결과 렌더링 ───────────────────────────
    _render_results(
        data={
            "company_name":        company_name,
            "sector":              sector,
            "industry":            industry,
            "currency":            currency,
            "metrics":             metrics,
            "financials":          financials,
            "price_history":       price_history,
            "profit_margins":      profit_margins,
            "peer_df":             peer_df,
            "dca_results":         dca_results,
            "plain_summary":       plain_summary,
            "undervaluation":      undervaluation,
            "investment_data":     investment_data,
            "business_sector_info": business_sector_info,
            "quant_result":        quant_result,
            "image_data":          image_data,
            "supply_demand":       _sd,
        },
        api_key=api_key,
        monthly_amount=monthly_amount,
        dca_years=dca_years,
    )


# ──────────────────────────────────────────────
# 섹터 전수 분석 — 선택 종목 상세 조회
# ──────────────────────────────────────────────

def _render_sector_detail(r: dict, cfg: dict, api_key: str) -> None:
    """선택된 종목의 섹터 분석 데이터를 표시하고, 필요 시 전체 재무 분석을 실행."""
    ticker_code = r["ticker"]
    company_name_sel = r["company_name"]

    # 종목이 바뀌면 이전 전체 분석 결과 초기화
    if st.session_state.get("sector_detail_ticker") != ticker_code:
        st.session_state.pop("sector_detail_data", None)

    # ── 헤더 ─────────────────────────────────
    col_h, col_sig = st.columns([4, 1])
    with col_h:
        st.markdown(
            f"### {company_name_sel} &nbsp;<code style='font-size:0.9rem'>{ticker_code}</code> "
            f"— {r.get('sector_kr') or r.get('sector') or '-'}",
            unsafe_allow_html=True,
        )
    with col_sig:
        if r.get("buy_signal"):
            st.success("✅ 매수 신호")
        else:
            st.info("⚪ 비신호")

    # ── 핵심 지표 ────────────────────────────
    score = r.get("appeal_score")
    score_display = f"{score:.1f}" if score is not None else "-"
    color = (
        "#2e7d32" if score and score >= 7
        else "#f57f17" if score and score >= 5
        else "#c62828"
    )
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        st.markdown(
            f"<div style='text-align:center'>"
            f"<span style='font-size:2.4rem;font-weight:bold;color:{color}'>"
            f"{score_display}</span><br>"
            f"<span style='font-size:0.8rem;color:#888'>매수 매력도</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with d2:
        st.metric("PER", f"{r['per']:.1f}" if r.get("per") else "-")
    with d3:
        st.metric("PBR", f"{r['pbr']:.2f}" if r.get("pbr") else "-")
    with d4:
        m = r.get("profit_margin")
        st.metric("순이익마진", f"{m*100:.1f}%" if m else "-")
    with d5:
        rg = r.get("revenue_growth")
        st.metric("매출성장률", f"{rg*100:.1f}%" if rg else "-")

    if r.get("investment_horizon"):
        st.info(f"⏱ 추천 투자기간: **{r['investment_horizon']}**")

    # ── 강점 / 위험 ──────────────────────────
    cs, cr = st.columns(2)
    with cs:
        if r.get("key_strength"):
            st.success(f"💪 **핵심 강점:** {r['key_strength']}")
    with cr:
        if r.get("key_risk"):
            st.error(f"⚠️ **핵심 위험:** {r['key_risk']}")

    # ── AI 종합 판단 ──────────────────────────
    if r.get("ai_summary"):
        with st.expander("🤖 AI 종합 판단 (섹터 분석 결과)", expanded=True):
            st.markdown(r["ai_summary"])
    else:
        st.caption("AI 요약이 아직 생성되지 않았습니다. 백그라운드 분석이 완료되면 표시됩니다.")

    if r.get("analyzed_at"):
        st.caption(f"섹터 분석 시각: {str(r['analyzed_at'])[:19]}")

    # ── 전체 재무 분석 버튼 ───────────────────
    st.markdown("---")
    if st.button(
        f"🔍 {company_name_sel} 전체 재무 분석 실행",
        key="sector_detail_run_btn",
        type="primary",
        use_container_width=True,
        help="재무 차트·AI 전체 리포트를 개별 분석과 동일하게 표시합니다. API 호출이 발생합니다.",
    ):
        agent  = AnalystAgent(api_key, provider="github") if api_key else None
        scorer = QuantScorer()
        monthly_amount = cfg.get("monthly_amount", 300_000)
        dca_years      = cfg.get("dca_years", 3)
        force_refresh  = cfg.get("force_refresh", False)

        status_ph = st.empty()
        with st.spinner(f"{company_name_sel} 전체 분석 중…"):
            data = _collect_ticker_data(
                ticker_code,
                api_key,
                monthly_amount,
                dca_years,
                force_refresh,
                agent,
                scorer,
                on_status=lambda msg: status_ph.text(msg),
            )
        status_ph.empty()

        if data:
            st.session_state["sector_detail_ticker"] = ticker_code
            st.session_state["sector_detail_data"] = data
        else:
            st.error(
                f"❌ {company_name_sel}({ticker_code}) 데이터 수집 실패. "
                "종목 코드를 확인하거나 잠시 후 다시 시도해주세요."
            )

    # ── 전체 분석 결과 렌더링 ─────────────────
    detail_data = st.session_state.get("sector_detail_data")
    if detail_data and st.session_state.get("sector_detail_ticker") == ticker_code:
        cm = detail_data.get("_cache_meta")
        _render_results(
            detail_data,
            api_key,
            cfg.get("monthly_amount", 300_000),
            cfg.get("dca_years", 3),
            cache_info=cm,
        )
    else:
        st.caption(
            "↑ 위 버튼을 클릭하면 재무 차트·AI 전체 리포트를 개별 분석과 동일하게 표시합니다."
        )


# ──────────────────────────────────────────────
# 섹터 전수 분석 탭 (KOSPI / KOSDAQ 공용)
# ──────────────────────────────────────────────

def render_sector_tab(cfg: dict, market: str = "KOSPI") -> None:  # noqa: C901
    """KOSPI / KOSDAQ 전 종목 백그라운드 AI 분석 결과 UI."""
    is_kosdaq = market == "KOSDAQ"
    api_key = cfg.get("api_key", "")
    init_db()
    analyzer = get_kosdaq_analyzer() if is_kosdaq else get_analyzer()

    market_label = "코스닥" if is_kosdaq else "코스피"
    market_emoji = "🔭" if is_kosdaq else "🔭"
    key_pfx = "kq_" if is_kosdaq else "ks_"  # 세션스테이트 키 충돌 방지

    st.markdown(f"## 🔭 {market_label} 섹터별 전수 분석")
    st.caption(
        f"{market_label} 전 종목을 백그라운드에서 순차 AI 분석합니다. "
        "분석 중에도 완료된 결과를 실시간으로 확인할 수 있습니다."
    )

    # ── 1. 제어 패널 ──────────────────────────
    col_start, col_reload, col_reset, col_refresh = st.columns([1, 1, 1, 1])

    with col_start:
        if not analyzer.is_running():
            if st.button("▶ 분석 시작", type="primary", use_container_width=True, key=f"{key_pfx}start"):
                if not api_key:
                    st.error("사이드바에서 GitHub PAT를 먼저 입력하세요.")
                else:
                    loaded = analyzer.load_queue()
                    started = analyzer.start(api_key, provider="github")
                    if started:
                        st.toast(f"분석 시작! 신규 종목 {loaded}개 큐 추가 ✅")
                    else:
                        st.warning("이미 실행 중입니다.")
                    st.rerun()
        else:
            if st.button("⏹ 분석 중지", use_container_width=True, key=f"{key_pfx}stop"):
                analyzer.stop()
                st.rerun()

    with col_reload:
        if st.button("🔃 종목 재적재", use_container_width=True,
                     help=f"{market_label} 종목 목록을 다시 불러와 새 종목만 추가합니다",
                     key=f"{key_pfx}reload"):
            n = analyzer.load_queue()
            st.toast(f"신규 {n}개 추가됨")
            st.rerun()

    with col_reset:
        if st.button("🗑 전체 초기화", use_container_width=True,
                     help="큐와 분석 결과를 모두 삭제합니다 (주의)",
                     key=f"{key_pfx}reset_btn"):
            st.session_state[f"{key_pfx}confirm_reset"] = True
        if st.session_state.get(f"{key_pfx}confirm_reset"):
            st.warning("⚠️ **정말 삭제하시겠습니까?** 모든 분석 결과와 큐가 영구 삭제됩니다.")
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("✅ 예, 삭제합니다", use_container_width=True, type="primary", key=f"{key_pfx}confirm_yes"):
                    from data.sector_db import reset_all
                    reset_all()
                    if analyzer.is_running():
                        analyzer.stop()
                    st.session_state.pop(f"{key_pfx}confirm_reset", None)
                    st.toast("초기화 완료")
                    st.rerun()
            with rc2:
                if st.button("❌ 취소", use_container_width=True, key=f"{key_pfx}confirm_no"):
                    st.session_state.pop(f"{key_pfx}confirm_reset", None)
                    st.rerun()

    with col_refresh:
        if st.button("🔄 새로고침", use_container_width=True,
                     help="최신 분석 결과를 다시 불러옵니다", key=f"{key_pfx}refresh"):
            st.rerun()

    # ── 2. 진행 현황 ──────────────────────────
    st.markdown("---")
    stats = get_queue_stats(market_filter=market)
    total = max(stats["total"], 1)
    analyzed = stats["analyzed"]

    c1, c2, c3, c4, c5 = st.columns(5)
    running = analyzer.is_running()
    c1.metric("상태", "🟢 분석중" if running else "⚫ 중지")
    c2.metric("전체 큐", f"{stats['total']:,}개")
    c3.metric("분석 완료", f"{analyzed:,}개")
    c4.metric("매수 신호", f"🎯 {stats['buy_signals']:,}개")
    c5.metric("진행률", f"{analyzed / total * 100:.1f}%")

    if running:
        # 속도제한 상태 배너
        if analyzer.rate_limited:
            import time as _t
            remain = int(analyzer.rate_limit_resume_at - _t.time())
            h, m = divmod(remain // 60, 60)
            st.warning(
                f"⏳ **GitHub Models 일일 한도(50회) 도달** — "
                f"AI 분석은 **{h}시간 {m}분 후** 재개됩니다. "
                f"그 동안 재무 데이터 수집은 계속됩니다."
            )
        st.progress(min(analyzed / total, 1.0))
        status_cols = st.columns([3, 1])
        with status_cols[0]:
            if analyzer.current_ticker:
                st.info(f"⚙️ 현재 처리 중: `{analyzer.current_ticker}`")
            else:
                st.info("⏳ 다음 종목 대기 중... **🔄 새로고침** 버튼으로 최신 결과를 확인하세요.")
        if analyzer.last_error:
            st.error(f"⚠️ 마지막 오류: `{analyzer.last_error}`")

    # ── 디버그 정보 ──────────────────────────
    with st.expander("🔧 디버그 / 실시간 로그", expanded=(analyzed == 0 and running)):
        from data.sector_db import DB_PATH, _USE_PG
        import os
        if _USE_PG:
            db_info = "PostgreSQL (Supabase) — 영구 저장"
        else:
            db_info = f"SQLite: {DB_PATH} (존재: {os.path.exists(DB_PATH)})"
        st.code(
            f"DB 백엔드: {db_info}\n"
            f"워커 실행 중: {running}\n"
            f"큐 통계: {stats}\n"
            f"마지막 오류: {analyzer.last_error or '없음'}"
        )
        log_text = analyzer.get_log()
        if log_text:
            st.text(log_text)

    if analyzed == 0:
        st.markdown("---")
        st.info(f"▲ **분석 시작** 버튼을 눌러 {market_label} 종목 분석을 시작하세요.")
        return

    # ── 3. 필터 & 결과 테이블 ─────────────────
    st.markdown("---")
    st.subheader("📊 분석 결과")

    sectors = ["전체"] + get_sectors(market_filter=market)
    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        selected_sector = st.selectbox("섹터 필터", sectors, key=f"{key_pfx}sector_filter")
    with f2:
        signal_filter = st.selectbox(
            "매수 신호", ["전체", "✅ 매수 신호만", "⚪ 비신호만"], key=f"{key_pfx}signal_filter"
        )
    with f3:
        show_top = st.number_input("최대 표시", 10, 300, 100, 10, key=f"{key_pfx}show_top")

    results = get_all_results(
        sector_filter=selected_sector if selected_sector != "전체" else None,
        market_filter=market,
    )
    if signal_filter == "✅ 매수 신호만":
        results = [r for r in results if r.get("buy_signal")]
    elif signal_filter == "⚪ 비신호만":
        results = [r for r in results if not r.get("buy_signal")]
    results = results[: int(show_top)]

    if not results:
        st.info("조건에 맞는 분석 결과가 없습니다.")
        return

    # ── 종목 검색 입력 ────────────────────────
    lookup_input = st.text_input(
        "🔎 종목 검색",
        placeholder="종목명 또는 코드 입력 (예: 삼성전자, 005930.KS) — 테이블 행 클릭으로도 선택 가능",
        key=f"{key_pfx}lookup_input",
    )

    # 검색어로 결과 필터링 (테이블 표시용)
    filtered_results = results
    if lookup_input:
        q = lookup_input.strip().lower()
        filtered_results = [
            r for r in results
            if q in (r.get("company_name") or "").lower()
            or q in (r.get("ticker") or "").lower()
        ]

    df = pd.DataFrame(filtered_results)
    keep_cols = [
        "company_name", "ticker", "sector_kr",
        "per", "pbr", "profit_margin", "revenue_growth",
        "appeal_score", "buy_signal", "investment_horizon", "analyzed_at",
    ]
    df_disp = df[[c for c in keep_cols if c in df.columns]].copy()

    # 숫자형 보장 (정렬이 숫자 기준으로 동작하게)
    for num_col in ("per", "pbr", "profit_margin", "revenue_growth", "appeal_score"):
        if num_col in df_disp.columns:
            df_disp[num_col] = pd.to_numeric(df_disp[num_col], errors="coerce")

    # 순이익마진 · 매출성장률: 0~1 비율 → 퍼센트 실수로 변환 (정렬·표시 모두 %)
    for pct_col in ("profit_margin", "revenue_growth"):
        if pct_col in df_disp.columns:
            df_disp[pct_col] = df_disp[pct_col] * 100

    # 분석일 앞 10자리만
    if "analyzed_at" in df_disp.columns:
        df_disp["analyzed_at"] = df_disp["analyzed_at"].apply(
            lambda x: str(x)[:10] if x else None
        )

    # 컬럼 표시명
    df_disp.rename(columns={
        "company_name":       "종목명",
        "ticker":             "코드",
        "sector_kr":          "섹터",
        "per":                "PER",
        "pbr":                "PBR",
        "profit_margin":      "순이익마진(%)",
        "revenue_growth":     "매출성장률(%)",
        "appeal_score":       "매력도",
        "buy_signal":         "매수신호",
        "investment_horizon": "투자기간",
        "analyzed_at":        "분석일",
    }, inplace=True)

    # column_config: 숫자형 포맷은 여기서만 지정 → 원본 float 유지로 정렬 정확
    col_cfg = {
        "PER":          st.column_config.NumberColumn("PER",        format="%.1f"),
        "PBR":          st.column_config.NumberColumn("PBR",        format="%.2f"),
        "순이익마진(%)": st.column_config.NumberColumn("순이익마진(%)", format="%.1f%%"),
        "매출성장률(%)": st.column_config.NumberColumn("매출성장률(%)", format="%.1f%%"),
        "매력도":        st.column_config.NumberColumn("매력도(0-10)", format="%.1f"),
        "매수신호":      st.column_config.CheckboxColumn("매수신호"),
        "분석일":        st.column_config.TextColumn("분석일"),
    }

    st.caption("💡 행을 클릭하면 해당 종목의 분석 결과를 아래에 바로 표시합니다. 컬럼 헤더 클릭으로 정렬 가능.")
    table_event = st.dataframe(
        df_disp,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config=col_cfg,
        key=f"{key_pfx}results_table",
    )

    # ── 4. 선택 종목 분석 조회 ────────────────
    st.markdown("---")
    st.subheader("📋 선택 종목 분석 조회")

    # 선택 방법 우선순위: ① 테이블 클릭 → ② 검색 단일 매치 → ③ 드롭다운 → ④ 세션 상태
    selected_result: dict | None = None

    if table_event and table_event.selection and table_event.selection.rows:
        sel_idx = table_event.selection.rows[0]
        if sel_idx < len(filtered_results):
            selected_result = filtered_results[sel_idx]
            st.session_state[f"{key_pfx}selected_ticker"] = selected_result["ticker"]

    if selected_result is None and lookup_input and len(filtered_results) == 1:
        selected_result = filtered_results[0]
        st.session_state[f"{key_pfx}selected_ticker"] = selected_result["ticker"]

    # 드롭다운: 현재 선택 종목 기준으로 기본값 설정
    options = [f"{r['company_name']}  ({r['ticker']})" for r in results]
    current_idx = 0
    prev_ticker = st.session_state.get(f"{key_pfx}selected_ticker")
    if selected_result:
        prev_ticker = selected_result["ticker"]
    if prev_ticker:
        for i, r in enumerate(results):
            if r["ticker"] == prev_ticker:
                current_idx = i
                break

    selected_str = st.selectbox(
        "또는 드롭다운에서 종목 선택",
        options,
        index=current_idx,
        key=f"{key_pfx}detail_select",
    )
    if selected_str:
        idx = options.index(selected_str)
        selected_result = results[idx]
        st.session_state[f"{key_pfx}selected_ticker"] = selected_result["ticker"]

    if selected_result:
        _render_sector_detail(selected_result, cfg, api_key)
    else:
        st.info("위 테이블에서 행을 클릭하거나, 검색창에 종목명을 입력하거나, 드롭다운에서 종목을 선택하세요.")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main() -> None:
    cfg = build_sidebar()

    if cfg["page"] == "🔭 코스피 전수 분석":
        render_sector_tab(cfg, market="KOSPI")
        return

    if cfg["page"] == "🔭 코스닥 전수 분석":
        render_sector_tab(cfg, market="KOSDAQ")
        return

    if cfg["analyze"]:
        ticker_raw = (cfg.get("ticker_input") or "").strip()
        tickers = [t for t in ticker_raw.replace(",", " ").split() if t]

        if len(tickers) > 1:
            run_compare_analysis(cfg, tickers)
        else:
            run_analysis(cfg)
    else:
        show_welcome()


if __name__ == "__main__":
    main()

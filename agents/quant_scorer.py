"""
Rule-based quantitative scoring engine.
Scores a stock 0–5 across four dimensions:
  PER valuation (0–1.5), PBR valuation (0–1.5),
  Profitability (0–1.0), Financial health (0–1.0)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd


class QuantScorer:
    """Deterministic quant scoring — no external API calls."""

    _MAX = {"per": 1.5, "pbr": 1.5, "profitability": 1.0, "financial_health": 1.0}

    # ------------------------------------------------------------------
    # Peer averages
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_peer_averages(peer_df: Optional[pd.DataFrame]) -> Dict[str, float]:
        """Compute median metrics from peer DataFrame."""
        if peer_df is None or peer_df.empty:
            return {}
        result: Dict[str, float] = {}
        mapping = {
            "pe_ratio": "avg_pe",
            "pb_ratio": "avg_pb",
            "profit_margin": "avg_margin",
            "roe": "avg_roe",
        }
        for col, key in mapping.items():
            if col in peer_df.columns:
                valid = peer_df[col].dropna()
                valid = valid[valid > 0]
                if not valid.empty:
                    result[key] = float(valid.median())
        return result

    # ------------------------------------------------------------------
    # Main scoring
    # ------------------------------------------------------------------

    def calculate_score(
        self,
        metrics: Dict[str, Any],
        peer_averages: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        Returns:
          total_score   float  0–5
          breakdown     dict   category → score
          explanations  dict   category → human-readable reason
          grade         str    letter grade with label
        """
        breakdown: Dict[str, float] = {}
        explanations: Dict[str, str] = {}

        # --- PER ---
        per_score, per_exp = self._score_per(
            metrics.get("pe_ratio"), peer_averages.get("avg_pe")
        )
        breakdown["per"] = per_score
        explanations["per"] = per_exp

        # --- PBR ---
        pbr_score, pbr_exp = self._score_pbr(
            metrics.get("pb_ratio"), peer_averages.get("avg_pb")
        )
        breakdown["pbr"] = pbr_score
        explanations["pbr"] = pbr_exp

        # --- Profitability ---
        prof_score, prof_exp = self._score_profitability(metrics.get("profit_margin"))
        breakdown["profitability"] = prof_score
        explanations["profitability"] = prof_exp

        # --- Financial health ---
        health_score, health_exp = self._score_health(
            metrics.get("debt_to_equity"), metrics.get("current_ratio")
        )
        breakdown["financial_health"] = health_score
        explanations["financial_health"] = health_exp

        total = round(sum(breakdown.values()), 2)
        return {
            "total_score": total,
            "max_score": 5.0,
            "breakdown": breakdown,
            "explanations": explanations,
            "grade": self._grade(total),
        }

    # ------------------------------------------------------------------
    # Sub-scorers
    # ------------------------------------------------------------------

    def _score_per(
        self,
        per: Optional[float],
        peer_avg: Optional[float],
    ) -> tuple[float, str]:
        if per is None or per <= 0:
            return 0.0, "PER 데이터 없음 또는 음수 (적자 기업)"

        if peer_avg and peer_avg > 0:
            ratio = per / peer_avg
            if ratio < 0.50:
                return 1.5, f"PER {per:.1f} — 업계 평균 {peer_avg:.1f}의 절반 이하 (강한 저평가)"
            if ratio < 0.75:
                return 1.0, f"PER {per:.1f} — 업계 평균 {peer_avg:.1f}보다 낮음 (저평가)"
            if ratio < 1.00:
                return 0.5, f"PER {per:.1f} — 업계 평균 {peer_avg:.1f}에 근접 (약간 저평가)"
            if ratio < 1.25:
                return 0.25, f"PER {per:.1f} — 업계 평균 {peer_avg:.1f} 수준 (적정)"
            return 0.0, f"PER {per:.1f} — 업계 평균 {peer_avg:.1f}보다 높음 (고평가)"

        # Absolute thresholds when no peer data
        if per < 10:
            return 1.5, f"PER {per:.1f} — 매우 낮음 (저평가 가능성 높음)"
        if per < 15:
            return 1.0, f"PER {per:.1f} — 낮음 (저평가)"
        if per < 20:
            return 0.5, f"PER {per:.1f} — 보통 수준"
        if per < 25:
            return 0.25, f"PER {per:.1f} — 약간 높음"
        return 0.0, f"PER {per:.1f} — 높음 (고평가 주의)"

    def _score_pbr(
        self,
        pbr: Optional[float],
        peer_avg: Optional[float],
    ) -> tuple[float, str]:
        if pbr is None or pbr <= 0:
            return 0.0, "PBR 데이터 없음"

        if peer_avg and peer_avg > 0:
            ratio = pbr / peer_avg
            if ratio < 0.50:
                return 1.5, f"PBR {pbr:.2f} — 업계 평균 {peer_avg:.2f}의 절반 이하 (강한 저평가)"
            if ratio < 0.75:
                return 1.0, f"PBR {pbr:.2f} — 업계 평균 {peer_avg:.2f}보다 낮음 (저평가)"
            if ratio < 1.00:
                return 0.5, f"PBR {pbr:.2f} — 업계 평균 {peer_avg:.2f}에 근접"
            return 0.0, f"PBR {pbr:.2f} — 업계 평균 {peer_avg:.2f} 이상 (고평가)"

        if pbr < 1.0:
            return 1.5, f"PBR {pbr:.2f} — 장부가치 이하 (강한 저평가 신호)"
        if pbr < 1.5:
            return 1.0, f"PBR {pbr:.2f} — 낮은 수준 (저평가)"
        if pbr < 2.0:
            return 0.5, f"PBR {pbr:.2f} — 보통 수준"
        return 0.0, f"PBR {pbr:.2f} — 높음"

    def _score_profitability(
        self, profit_margin: Optional[float]
    ) -> tuple[float, str]:
        if profit_margin is None:
            return 0.0, "수익성 데이터 없음"
        pct = profit_margin * 100
        if pct >= 15:
            return 1.0, f"순이익률 {pct:.1f}% — 우수"
        if pct >= 10:
            return 0.75, f"순이익률 {pct:.1f}% — 양호"
        if pct >= 5:
            return 0.5, f"순이익률 {pct:.1f}% — 보통"
        if pct > 0:
            return 0.25, f"순이익률 {pct:.1f}% — 낮음"
        return 0.0, f"순이익률 {pct:.1f}% — 적자"

    def _score_health(
        self,
        debt_to_equity: Optional[float],
        current_ratio: Optional[float],
    ) -> tuple[float, str]:
        score = 0.0
        notes: list[str] = []

        if debt_to_equity is not None:
            if debt_to_equity < 0.5:
                score += 0.5
                notes.append(f"부채비율 {debt_to_equity:.2f} (매우 건전)")
            elif debt_to_equity < 1.0:
                score += 0.35
                notes.append(f"부채비율 {debt_to_equity:.2f} (건전)")
            elif debt_to_equity < 2.0:
                score += 0.15
                notes.append(f"부채비율 {debt_to_equity:.2f} (보통)")
            else:
                notes.append(f"부채비율 {debt_to_equity:.2f} (높음, 주의)")

        if current_ratio is not None:
            if current_ratio >= 2.0:
                score += 0.5
                notes.append(f"유동비율 {current_ratio:.2f} (매우 양호)")
            elif current_ratio >= 1.5:
                score += 0.35
                notes.append(f"유동비율 {current_ratio:.2f} (양호)")
            elif current_ratio >= 1.0:
                score += 0.15
                notes.append(f"유동비율 {current_ratio:.2f} (보통)")
            else:
                notes.append(f"유동비율 {current_ratio:.2f} (낮음, 주의)")

        exp = " | ".join(notes) if notes else "재무건전성 데이터 없음"
        return round(min(score, 1.0), 2), exp

    # ------------------------------------------------------------------
    # Grade
    # ------------------------------------------------------------------

    @staticmethod
    def _grade(score: float) -> str:
        if score >= 4.5:
            return "A+ (강한 매수)"
        if score >= 4.0:
            return "A (매수)"
        if score >= 3.0:
            return "B (매수 고려)"
        if score >= 2.0:
            return "C (관망)"
        if score >= 1.0:
            return "D (신중)"
        return "F (매수 불가)"

    # ------------------------------------------------------------------
    # Score guide for investors
    # ------------------------------------------------------------------

    @staticmethod
    def get_score_guide() -> dict:
        """
        0–5점 퀀트 점수를 투자자가 어떻게 활용해야 하는지 상세 가이드를 반환한다.
        """
        return {
            "total": {
                "title": "퀀트 점수 (0–5점) 투자 활용 가이드",
                "description": (
                    "퀀트 점수는 PER 밸류에이션(1.5점) + PBR 밸류에이션(1.5점) + "
                    "수익성(1.0점) + 재무건전성(1.0점)으로 구성됩니다. "
                    "순수 데이터 기반 정량 평가이며, AI 점수(0-5점)와 합산해 "
                    "최종 10점 만점 투자 매력도로 환산됩니다."
                ),
                "ranges": [
                    {
                        "range": "4.5–5.0점",
                        "grade": "A+",
                        "label": "강한 매수",
                        "color": "#1b5e20",
                        "action": "적극적 매수 검토",
                        "description": (
                            "PER·PBR 모두 업계 평균 이하이며 수익성·재무건전성이 우수합니다. "
                            "벤저민 그레이엄이 말하는 '안전마진'이 충분한 구간입니다. "
                            "DCA 비중을 최대한 높이거나 분할 매수를 시작하세요."
                        ),
                    },
                    {
                        "range": "4.0–4.4점",
                        "grade": "A",
                        "label": "매수",
                        "color": "#2e7d32",
                        "action": "분할 매수 시작",
                        "description": (
                            "밸류에이션·수익성·재무 모두 양호합니다. "
                            "거시경제 변수나 수급 상황을 병행 확인한 뒤 "
                            "2~3회 분할 매수를 고려하세요."
                        ),
                    },
                    {
                        "range": "3.0–3.9점",
                        "grade": "B",
                        "label": "매수 고려",
                        "color": "#558b2f",
                        "action": "소폭 비중 확대",
                        "description": (
                            "일부 지표에서 저평가 신호가 있으나 약점도 존재합니다. "
                            "재무제표를 직접 검토하고, 실적 발표 이후 진입을 고려하세요. "
                            "전체 포트폴리오의 10% 미만으로 제한하는 것을 권장합니다."
                        ),
                    },
                    {
                        "range": "2.0–2.9점",
                        "grade": "C",
                        "label": "관망",
                        "color": "#f57c00",
                        "action": "현 시점 매수 보류",
                        "description": (
                            "밸류에이션이 업계 평균 이상이거나 수익성/재무건전성에 문제가 있습니다. "
                            "Watch List에 올려두고 가격 하락 또는 실적 개선을 기다리세요. "
                            "이미 보유 중이라면 추가 매수보다는 현금 비중을 유지하세요."
                        ),
                    },
                    {
                        "range": "1.0–1.9점",
                        "grade": "D",
                        "label": "신중",
                        "color": "#e65100",
                        "action": "매수 자제 / 보유 재검토",
                        "description": (
                            "고평가이거나 적자 상태, 재무 구조가 취약합니다. "
                            "이미 보유 중이라면 손절 라인을 점검하고, "
                            "신규 매수는 강한 펀더멘털 개선 신호 확인 후에만 고려하세요."
                        ),
                    },
                    {
                        "range": "0.0–0.9점",
                        "grade": "F",
                        "label": "매수 불가",
                        "color": "#b71c1c",
                        "action": "매수 금지 / 보유 시 즉시 검토",
                        "description": (
                            "적자 지속, 과도한 부채, 극단적 고평가 중 복수 요인이 해당됩니다. "
                            "장기 투자 관점에서 매수하지 않는 것을 강력히 권고합니다. "
                            "보유 중이라면 분할 매도나 손절을 검토하세요."
                        ),
                    },
                ],
            },
            "categories": {
                "per": {
                    "name": "PER 밸류에이션 (0–1.5점)",
                    "description": "주가수익비율 — 현재 주가가 수익 대비 얼마나 비싼지 측정",
                    "tip": (
                        "업종 평균 PER 대비 낮을수록 저평가. "
                        "단, 성장주는 PER이 높아도 정당화될 수 있으므로 "
                        "동종업계 비교가 중요합니다."
                    ),
                    "thresholds": [
                        ("1.5점", "업계 평균의 50% 미만 (강한 저평가)"),
                        ("1.0점", "업계 평균의 75% 미만 (저평가)"),
                        ("0.5점", "업계 평균의 100% 미만 (약간 저평가)"),
                        ("0.25점", "업계 평균 수준 (적정)"),
                        ("0.0점", "업계 평균 초과 (고평가)"),
                    ],
                },
                "pbr": {
                    "name": "PBR 밸류에이션 (0–1.5점)",
                    "description": "주가순자산비율 — 장부가치 대비 현재 주가 수준",
                    "tip": (
                        "PBR 1.0 미만은 이론적으로 청산 가치보다 싸다는 의미. "
                        "금융·제조업에서 특히 중요한 지표입니다."
                    ),
                    "thresholds": [
                        ("1.5점", "1.0 미만 또는 업계 평균의 50% 미만"),
                        ("1.0점", "1.5 미만 또는 업계 평균의 75% 미만"),
                        ("0.5점", "2.0 미만 또는 업계 평균에 근접"),
                        ("0.0점", "2.0 초과 또는 업계 평균 이상"),
                    ],
                },
                "profitability": {
                    "name": "수익성 (0–1.0점)",
                    "description": "순이익률 — 매출 중 실제 이익으로 남는 비율",
                    "tip": (
                        "15% 이상이면 훌륭, 10% 이상이면 양호. "
                        "적자 기업은 0점. 업종별 차이가 크므로 동종업 비교 권장."
                    ),
                    "thresholds": [
                        ("1.0점", "순이익률 15% 이상 (우수)"),
                        ("0.75점", "순이익률 10% 이상 (양호)"),
                        ("0.5점", "순이익률 5% 이상 (보통)"),
                        ("0.25점", "순이익률 0% 초과 (낮음)"),
                        ("0.0점", "적자 (매수 시 주의)"),
                    ],
                },
                "financial_health": {
                    "name": "재무건전성 (0–1.0점)",
                    "description": "부채비율(D/E) + 유동비율 — 재무 안정성 종합 평가",
                    "tip": (
                        "D/E 1.0 이하, 유동비율 2.0 이상이면 이상적. "
                        "부채가 높아도 현금 흐름이 좋으면 괜찮을 수 있으니 "
                        "재무제표 현금흐름표도 함께 확인하세요."
                    ),
                    "thresholds": [
                        ("1.0점", "D/E < 0.5 + 유동비율 ≥ 2.0 (최상)"),
                        ("0.7점", "D/E < 1.0 + 유동비율 ≥ 1.5 (양호)"),
                        ("0.3점", "D/E < 2.0 + 유동비율 ≥ 1.0 (보통)"),
                        ("0.0점", "D/E ≥ 2.0 또는 유동비율 < 1.0 (위험)"),
                    ],
                },
            },
        }

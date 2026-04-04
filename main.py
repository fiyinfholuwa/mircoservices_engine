from __future__ import annotations

import io
import json
import os
import logging
import math
from datetime import datetime
from typing import Optional, AsyncGenerator, Dict, List, Tuple
from collections import defaultdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel, Field, validator

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_RIGHT

try:
    import anthropic
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("medikia.engine")

app = FastAPI(title="Medikia Credit Engine", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


class BusinessMetrics(BaseModel):
    business_id: str
    business_name: Optional[str] = "Unknown Business"
    business_type: Optional[str] = "healthcare"  # pharmacy, clinic, hospital, lab
    registration_date: Optional[str] = None
    
    # Cash flow metrics
    weekly_inflow_total: float = Field(0, ge=0)
    monthly_inflow_total: float = Field(0, ge=0)
    quarterly_inflow_total: Optional[float] = None
    weekly_outflow_total: float = Field(0, ge=0)
    monthly_outflow_total: float = Field(0, ge=0)
    
    # Balance metrics
    average_daily_balance: float = Field(0, ge=0)
    minimum_daily_balance_30d: Optional[float] = None
    maximum_daily_balance_30d: Optional[float] = None
    balance_volatility: Optional[float] = None  # Standard deviation / mean
    
    # Buffer metrics
    liquidity_buffer_days: int = Field(0, ge=0)
    credit_buffer_amount: float = Field(0, ge=0)
    emergency_fund_ratio: Optional[float] = None  # Buffer / monthly expenses
    
    # Transaction metrics
    monthly_pos_volume: float = Field(0, ge=0)
    daily_avg_transactions: int = Field(0, ge=0)
    transaction_diversity_score: Optional[float] = None  # 0-1, variety of transaction types
    
    # Repayment history
    credit_repayment_cycles: int = Field(0, ge=0)
    credit_repayment_timeliness: Optional[float] = None  # 0-1, on-time rate
    credit_repayment_amounts: Optional[List[float]] = None
    credit_defaults: int = Field(0, ge=0)
    credit_late_payments: int = Field(0, ge=0)
    
    invoice_repayment_cycles: int = Field(0, ge=0)
    invoice_repayment_timeliness: Optional[float] = None
    invoice_repayment_amounts: Optional[List[float]] = None
    invoice_defaults: int = Field(0, ge=0)
    
    # Payroll metrics
    monthly_payroll_via_medikia: float = Field(0, ge=0)
    payroll_consistency_score: Optional[float] = None  # 0-1, regular payroll timing
    employees_on_platform: int = Field(0, ge=0)
    
    # Risk metrics
    fraud_signal_score: float = Field(0, ge=0, le=1)
    fraud_flags: int = Field(0, ge=0)
    chargeback_rate: Optional[float] = None  # % of transactions
    dispute_rate: Optional[float] = None
    
    # Account metrics
    account_age_days: int = Field(0, ge=0)
    account_activity_rate: float = Field(0, ge=0, le=1)  # % of days with activity
    customer_support_tickets: int = Field(0, ge=0)
    
    # Industry benchmarks
    industry_avg_inflow: Optional[float] = None
    industry_avg_score: Optional[int] = None
    
    # Growth metrics
    inflow_growth_rate_3m: Optional[float] = None  # percentage
    pos_growth_rate_3m: Optional[float] = None
    customer_retention_rate: Optional[float] = None
    
    exposure_phase: int = Field(1, ge=1, le=3)
    
    @validator('business_type')
    def validate_business_type(cls, v):
        valid_types = ['pharmacy', 'clinic', 'hospital', 'lab', 'healthcare', 'other']
        return v if v in valid_types else 'healthcare'


class ScoreComponent(BaseModel):
    name: str
    category: str
    weight: float
    performance: str
    score: float
    max: int
    percentile: Optional[float] = None
    trend: Optional[str] = None  # improving, stable, declining


class ScoreResponse(BaseModel):
    total_score: int
    risk_tier: str
    dynamic_exposure_ceiling: int
    components: list[ScoreComponent]
    ai_powered: bool = True
    risk_adjustment: float = 1.0
    confidence_interval: Optional[Tuple[int, int]] = None
    percentile_rank: Optional[int] = None
    next_tier_score_needed: int
    recommendations: List[str] = []


class ReportPayload(BaseModel):
    business_name: str
    business_id: str
    total_score: int
    risk_tier: str
    dynamic_exposure_ceiling: int
    ai_powered: bool = False
    generated_at: str = ""
    components: list[dict]
    recommendations: list[str] = []
    growth_trends: dict = {}


class ChatContext(BaseModel):
    business_name: str
    business_type: str
    total_score: int
    risk_tier: str
    ceiling: int
    components: list[dict]
    recent_metrics: dict = {}


class ChatMessage(BaseModel):
    role: str
    content: str


class AssistantRequest(BaseModel):
    message: str
    context: ChatContext
    history: list[ChatMessage] = []


# ============================================================================
# ADVANCED SCORING ALGORITHMS
# ============================================================================

def calculate_industry_percentile(value: float, industry_data: dict) -> float:
    """Calculate percentile rank within industry"""
    if not industry_data or 'distribution' not in industry_data:
        return 0.5
    distribution = industry_data['distribution']
    # Find percentile based on distribution
    for percentile, threshold in sorted(distribution.items()):
        if value <= threshold:
            return float(percentile) / 100
    return 1.0


def calculate_growth_trend(current: float, previous: float, period_days: int) -> str:
    """Calculate growth trend direction"""
    if previous == 0:
        return "new_metric"
    growth_rate = ((current - previous) / previous) * 100
    if growth_rate > 10:
        return "strong_growth"
    elif growth_rate > 0:
        return "moderate_growth"
    elif growth_rate > -10:
        return "stable"
    elif growth_rate > -30:
        return "declining"
    else:
        return "critical_decline"


def score_inflow(v: float, industry_avg: Optional[float] = None, growth_rate: Optional[float] = None) -> Tuple[float, str, float]:
    """Weighted inflow scoring with industry comparison and growth trend"""
    base_score = 0
    performance = ""
    percentile = 0.5
    
    # Base scoring on absolute value
    if v >= 10_000_000:
        base_score = 200
        performance = f"₦{v/1e6:.1f}M weekly (Exceptional volume)"
    elif v >= 5_000_000:
        base_score = 175
        performance = f"₦{v/1e6:.1f}M weekly (High volume)"
    elif v >= 2_500_000:
        base_score = 140
        performance = f"₦{v/1e6:.1f}M weekly (Good volume)"
    elif v >= 1_000_000:
        base_score = 100
        performance = f"₦{v/1e6:.1f}M weekly (Moderate volume)"
    elif v >= 500_000:
        base_score = 70
        performance = f"₦{v/1000:.0f}K weekly (Developing volume)"
    elif v >= 100_000:
        base_score = 35
        performance = f"₦{v/1000:.0f}K weekly (Low volume)"
    else:
        base_score = 0
        performance = "No significant inflow detected"
    
    # Industry comparison adjustment
    if industry_avg and industry_avg > 0:
        percentile = min(1.0, v / industry_avg)
        if percentile > 1.5:
            base_score = min(200, base_score * 1.1)
            performance += " (Above industry average)"
        elif percentile > 0.8:
            base_score = min(200, base_score * 1.05)
            performance += " (At industry average)"
        elif percentile < 0.5:
            base_score = base_score * 0.9
            performance += " (Below industry average)"
    
    # Growth trend adjustment
    if growth_rate:
        if growth_rate > 20:
            base_score = min(200, base_score * 1.15)
            performance += " - Strong upward trend"
        elif growth_rate > 0:
            base_score = min(200, base_score * 1.05)
            performance += " - Positive growth"
        elif growth_rate < -20:
            base_score = base_score * 0.8
            performance += " - Declining trend (needs attention)"
    
    return base_score, performance, percentile


def score_balance(v: float, volatility: Optional[float] = None) -> Tuple[float, str, float]:
    """Balance scoring with volatility adjustment"""
    base_score = 0
    performance = ""
    
    if v >= 10_000_000:
        base_score = 150
        performance = f"₦{v/1e6:.1f}M average daily (Strong liquidity)"
    elif v >= 5_000_000:
        base_score = 140
        performance = f"₦{v/1e6:.1f}M average daily (Very good)"
    elif v >= 2_000_000:
        base_score = 110
        performance = f"₦{v/1e6:.1f}M average daily (Good)"
    elif v >= 500_000:
        base_score = 75
        performance = f"₦{v/1000:.0f}K average daily (Moderate)"
    elif v >= 100_000:
        base_score = 40
        performance = f"₦{v/1000:.0f}K average daily (Low)"
    else:
        base_score = 0
        performance = "Insufficient average balance"
    
    # Volatility adjustment
    if volatility is not None:
        if volatility < 0.2:  # Low volatility
            base_score = min(150, base_score * 1.1)
            performance += " - Stable balance pattern"
        elif volatility > 0.6:  # High volatility
            base_score = base_score * 0.8
            performance += " - High balance fluctuations"
    
    percentile = min(1.0, v / 5_000_000) if v < 5_000_000 else 1.0
    return base_score, performance, percentile


def score_buffer(days: int, amt: float, monthly_expenses: Optional[float] = None) -> Tuple[float, str, float]:
    """Enhanced buffer scoring with expense ratio"""
    base_score = 0
    label = f"₦{amt/1e6:.1f}M retained"
    
    # Base on duration
    if days >= 90:
        base_score = 150
        label += f" for {days}+ days (Excellent coverage)"
    elif days >= 60:
        base_score = 140
        label += f" for {days}+ days (Very good)"
    elif days >= 30:
        base_score = 120
        label += f" for {days}+ days (Good)"
    elif days >= 14:
        base_score = 100
        label += f" for {days}+ days (Moderate)"
    elif days >= 7:
        base_score = 75
        label += f" for {days}+ days (Basic)"
    elif days >= 3:
        base_score = 40
        label += f" for {days}+ days (Minimal)"
    else:
        base_score = 0
        label = "No significant liquidity buffer"
    
    # Expense coverage ratio
    if monthly_expenses and monthly_expenses > 0:
        coverage_months = amt / monthly_expenses
        if coverage_months >= 3:
            base_score = min(150, base_score * 1.15)
            label += f" - Covers {coverage_months:.1f} months of expenses"
        elif coverage_months >= 1:
            base_score = min(150, base_score * 1.05)
            label += f" - Covers {coverage_months:.1f} month of expenses"
        elif coverage_months < 0.5:
            base_score = base_score * 0.8
            label += f" - Covers only {coverage_months:.1f} month of expenses"
    
    percentile = min(1.0, days / 90) if days < 90 else 1.0
    return base_score, label, percentile


def score_pos(v: float, growth_rate: Optional[float] = None, diversity: Optional[float] = None) -> Tuple[float, str, float]:
    """POS scoring with growth and diversity factors"""
    base_score = 0
    performance = ""
    
    if v >= 20_000_000:
        base_score = 150
        performance = f"₦{v/1e6:.1f}M POS monthly (Exceptional)"
    elif v >= 10_000_000:
        base_score = 135
        performance = f"₦{v/1e6:.1f}M POS monthly (Very high)"
    elif v >= 5_000_000:
        base_score = 110
        performance = f"₦{v/1e6:.1f}M POS monthly (High)"
    elif v >= 2_000_000:
        base_score = 85
        performance = f"₦{v/1e6:.1f}M POS monthly (Good)"
    elif v >= 500_000:
        base_score = 55
        performance = f"₦{v/1000:.0f}K POS monthly (Moderate)"
    elif v >= 100_000:
        base_score = 30
        performance = f"₦{v/1000:.0f}K POS monthly (Low)"
    else:
        base_score = 0
        performance = "No POS activity detected"
    
    # Growth trend adjustment
    if growth_rate:
        if growth_rate > 15:
            base_score = min(150, base_score * 1.1)
            performance += " - Rapidly growing"
        elif growth_rate > 0:
            base_score = min(150, base_score * 1.05)
            performance += " - Steady growth"
    
    # Transaction diversity
    if diversity:
        if diversity > 0.7:
            base_score = min(150, base_score * 1.08)
            performance += " - Diverse transaction types"
        elif diversity < 0.3:
            base_score = base_score * 0.9
            performance += " - Limited transaction variety"
    
    percentile = min(1.0, v / 10_000_000) if v < 10_000_000 else 1.0
    return base_score, performance, percentile


def score_repayment(cycles: int, timeliness: Optional[float], defaults: int, 
                   late_payments: int, kind: str) -> Tuple[float, str, float]:
    """Comprehensive repayment scoring with default penalties"""
    if cycles == 0:
        return 0, f"No {kind} repayment history", 0
    
    # Base score from cycles (diminishing returns)
    cycle_score = min(100, cycles * 15)
    
    # Timeliness bonus/penalty
    timeliness_score = 0
    timeliness_desc = ""
    
    if timeliness is not None:
        if timeliness >= 0.95:
            timeliness_score = 15
            timeliness_desc = " - Perfect repayment record"
        elif timeliness >= 0.9:
            timeliness_score = 10
            timeliness_desc = " - Excellent timeliness"
        elif timeliness >= 0.8:
            timeliness_score = 5
            timeliness_desc = " - Good timeliness"
        elif timeliness >= 0.7:
            timeliness_score = 0
            timeliness_desc = " - Fair timeliness"
        elif timeliness >= 0.6:
            timeliness_score = -10
            timeliness_desc = " - Needs improvement"
        else:
            timeliness_score = -20
            timeliness_desc = " - Poor repayment timing"
    
    # Default and late payment penalties
    penalty = 0
    if defaults > 0:
        penalty -= min(50, defaults * 25)
        timeliness_desc += f" - {defaults} default(s) recorded"
    
    if late_payments > 0:
        penalty -= min(30, late_payments * 10)
        timeliness_desc += f" - {late_payments} late payment(s)"
    
    total_score = max(0, min(100, cycle_score + timeliness_score + penalty))
    performance = f"{cycles} successful {kind} cycle(s){timeliness_desc}"
    
    percentile = min(1.0, cycles / 10) if cycles < 10 else 1.0
    return total_score, performance, percentile


def score_payroll(v: float, consistency: Optional[float], employees: int) -> Tuple[float, str, float]:
    """Payroll scoring with consistency and scale factors"""
    base_score = 0
    performance = ""
    
    if v >= 10_000_000:
        base_score = 100
        performance = f"₦{v/1e6:.1f}M/month payroll (Large employer)"
    elif v >= 5_000_000:
        base_score = 85
        performance = f"₦{v/1e6:.1f}M/month payroll (Major employer)"
    elif v >= 2_000_000:
        base_score = 65
        performance = f"₦{v/1e6:.1f}M/month payroll (Good scale)"
    elif v >= 500_000:
        base_score = 45
        performance = f"₦{v/1000:.0f}K/month payroll (Moderate)"
    elif v >= 100_000:
        base_score = 25
        performance = f"₦{v/1000:.0f}K/month payroll (Small)"
    elif v > 0:
        base_score = 15
        performance = f"₦{v/1000:.0f}K/month payroll (Minimal)"
    else:
        base_score = 0
        performance = "No payroll usage on Medikia"
    
    # Consistency bonus
    if consistency:
        if consistency > 0.9:
            base_score = min(100, base_score * 1.12)
            performance += " - Highly consistent payroll"
        elif consistency > 0.7:
            base_score = min(100, base_score * 1.05)
            performance += " - Consistent payroll"
        elif consistency < 0.5:
            base_score = base_score * 0.85
            performance += " - Inconsistent payroll timing"
    
    # Employee scale bonus
    if employees >= 50:
        base_score = min(100, base_score * 1.1)
        performance += f" - {employees} employees on platform"
    elif employees >= 20:
        base_score = min(100, base_score * 1.05)
        performance += f" - {employees} employees on platform"
    
    percentile = min(1.0, v / 10_000_000) if v < 10_000_000 else 1.0
    return base_score, performance, percentile


def score_risk(flags: int, signal: float, chargebacks: Optional[float], 
              disputes: Optional[float], support_tickets: int) -> Tuple[float, str, float]:
    """Multi-factor risk scoring"""
    base_score = 50
    
    # Fraud flags penalty
    if flags == 0 and signal == 0:
        performance = "No fraudulent activity detected"
    elif flags == 0:
        signal_penalty = int(signal * 30)
        base_score = max(0, 50 - signal_penalty)
        performance = f"Low fraud signal ({signal:.2f})"
    else:
        flag_penalty = min(50, flags * 25)
        base_score = max(0, 50 - flag_penalty)
        performance = f"{flags} fraud flag(s) detected"
    
    # Chargeback penalty
    if chargebacks:
        if chargebacks > 0.05:  # >5% chargeback rate
            base_score = max(0, base_score - 20)
            performance += f" - High chargeback rate ({chargebacks*100:.1f}%)"
        elif chargebacks > 0.02:
            base_score = max(0, base_score - 10)
            performance += f" - Elevated chargeback rate ({chargebacks*100:.1f}%)"
    
    # Dispute penalty
    if disputes and disputes > 0.03:
        base_score = max(0, base_score - 15)
        performance += f" - Above-average dispute rate"
    
    # Customer support ticket impact
    if support_tickets > 10:
        base_score = max(0, base_score - 10)
        performance += f" - {support_tickets} support tickets (potential operational issues)"
    elif support_tickets > 5:
        base_score = max(0, base_score - 5)
        performance += f" - {support_tickets} support tickets"
    
    percentile = 1.0 - (base_score / 50) if base_score < 50 else 1.0
    return base_score, performance, percentile


def get_tier(score: int) -> str:
    if score >= 850: return "ELITE"
    if score >= 700: return "PREMIUM"
    if score >= 550: return "STRONG"
    if score >= 400: return "STABLE"
    if score >= 200: return "DEVELOPING"
    return "NEW"


def compute_ceiling(score: int, m: BusinessMetrics) -> int:
    """Dynamic ceiling calculation with multiple factors"""
    base = 3_000_000
    
    # Score-based multiplier
    score_multiplier = (score / 1000) * 20_000_000
    
    # Account age bonus
    age_bonus = 0
    if m.account_age_days >= 730:  # 2 years
        age_bonus = 40_000_000
    elif m.account_age_days >= 365:  # 1 year
        age_bonus = 25_000_000
    elif m.account_age_days >= 180:  # 6 months
        age_bonus = 10_000_000
    
    # Industry bonus
    industry_bonus = 0
    if m.business_type in ['hospital', 'clinic']:
        industry_bonus = 15_000_000
    elif m.business_type == 'pharmacy':
        industry_bonus = 10_000_000
    
    # Growth bonus
    growth_bonus = 0
    if m.inflow_growth_rate_3m and m.inflow_growth_rate_3m > 20:
        growth_bonus = 10_000_000
    elif m.inflow_growth_rate_3m and m.inflow_growth_rate_3m > 10:
        growth_bonus = 5_000_000
    
    total = base + score_multiplier + age_bonus + industry_bonus + growth_bonus
    
    # Phase cap
    phase_caps = {1: 50_000_000, 2: 150_000_000, 3: 500_000_000}
    cap = phase_caps.get(m.exposure_phase, 50_000_000)
    
    return int(min(cap, total))


def risk_adjustment(score: int, m: BusinessMetrics) -> float:
    """Dynamic risk adjustment factor"""
    adj = 1.0
    
    # Positive adjustments
    if m.account_age_days >= 730:
        adj += 0.08
    elif m.account_age_days >= 365:
        adj += 0.05
    
    if m.credit_repayment_timeliness and m.credit_repayment_timeliness >= 0.95:
        adj += 0.07
    elif m.credit_repayment_timeliness and m.credit_repayment_timeliness >= 0.9:
        adj += 0.04
    
    if m.account_activity_rate > 0.8:
        adj += 0.05
    elif m.account_activity_rate > 0.6:
        adj += 0.03
    
    if m.customer_retention_rate and m.customer_retention_rate > 0.8:
        adj += 0.04
    
    # Negative adjustments
    if m.fraud_flags > 0:
        adj -= 0.3 * m.fraud_flags
    
    if m.credit_defaults > 0:
        adj -= 0.2 * m.credit_defaults
    
    if m.liquidity_buffer_days < 7:
        adj -= 0.1
    elif m.liquidity_buffer_days < 3:
        adj -= 0.2
    
    if m.balance_volatility and m.balance_volatility > 0.7:
        adj -= 0.1
    
    if m.chargeback_rate and m.chargeback_rate > 0.05:
        adj -= 0.15
    
    # Phase adjustment
    if m.exposure_phase == 3:
        adj *= 1.1
    
    return max(0.3, min(1.5, adj))


def generate_recommendations(components: List[ScoreComponent], m: BusinessMetrics) -> List[str]:
    """Generate actionable recommendations based on component scores"""
    recommendations = []
    
    for comp in components:
        if comp.score == 0:
            if "Inflow" in comp.name:
                recommendations.append(f"🚀 **Increase Weekly Inflow**: Your current inflow of ₦{m.weekly_inflow_total:,.0f} is below our minimum threshold. Focus on increasing sales and processing payments through Medikia to build this metric.")
            elif "Balance" in comp.name:
                recommendations.append(f"💰 **Build Daily Balances**: Maintain minimum daily balances of ₦100,000+. Your current average is ₦{m.average_daily_balance:,.0f}. Consider keeping operational funds in your Medikia account.")
            elif "POS" in comp.name:
                recommendations.append(f"💳 **Grow POS Volume**: Process more transactions through Medikia POS. Current monthly volume: ₦{m.monthly_pos_volume:,.0f}. Target: ₦200,000+ monthly.")
            elif "Repayment" in comp.name:
                recommendations.append(f"📋 **Build Repayment History**: Start with small credit facilities and repay on time to establish a strong repayment record.")
            elif "Payroll" in comp.name:
                recommendations.append(f"👥 **Enable Payroll**: Run your payroll through Medikia to build this metric. Currently ₦{m.monthly_payroll_via_medikia:,.0f}/month.")
        
        elif comp.score < comp.max * 0.3:
            if "Inflow" in comp.name:
                recommendations.append(f"📈 **Boost Inflow Volume**: Increase weekly inflow from ₦{m.weekly_inflow_total:,.0f} to ₦1,000,000+ for significant score improvement.")
            elif "Balance" in comp.name:
                recommendations.append(f"🏦 **Increase Average Balance**: Work towards maintaining ₦500,000+ average daily balance (currently ₦{m.average_daily_balance:,.0f}).")
            elif "Buffer" in comp.name:
                recommendations.append(f"🛡️ **Build Emergency Buffer**: Maintain ₦500,000+ for 7+ consecutive days. Your current buffer: {m.liquidity_buffer_days} days at ₦{m.credit_buffer_amount:,.0f}.")
            elif "POS" in comp.name:
                recommendations.append(f"💵 **Scale POS Transactions**: Aim for ₦1,000,000+ monthly POS volume (currently ₦{m.monthly_pos_volume:,.0f}).")
            elif "Repayment" in comp.name:
                if m.credit_repayment_cycles == 0:
                    recommendations.append(f"✅ **Start Credit Repayments**: Apply for a small credit facility and build a perfect repayment record.")
                else:
                    recommendations.append(f"📊 **Improve Repayment Timeliness**: Focus on on-time repayments. Current timeliness: {(m.credit_repayment_timeliness or 0)*100:.0f}%.")
        
        elif comp.score < comp.max * 0.6:
            if "Buffer" in comp.name:
                recommendations.append(f"⏰ **Extend Buffer Duration**: Increase your liquidity buffer from {m.liquidity_buffer_days} days to 14+ days for better risk positioning.")
            elif "Repayment" in comp.name:
                if m.credit_repayment_cycles < 5:
                    recommendations.append(f"🔄 **Build More Cycles**: Complete {5 - m.credit_repayment_cycles} more successful repayment cycles to max this component.")
            elif "Payroll" in comp.name and m.employees_on_platform == 0:
                recommendations.append(f"👨‍💼 **Add Employees to Payroll**: Onboard your employees to Medikia Payroll for additional scoring benefits.")
    
    # General recommendations based on overall profile
    if m.fraud_flags > 0:
        recommendations.append(f"⚠️ **Address Risk Flags**: {m.fraud_flags} risk flag(s) detected. Contact support to understand and resolve these issues.")
    
    if m.chargeback_rate and m.chargeback_rate > 0.03:
        recommendations.append(f"🔄 **Reduce Chargebacks**: Your chargeback rate is {m.chargeback_rate*100:.1f}%. Focus on customer service and product quality to reduce disputes.")
    
    if m.account_age_days < 90:
        recommendations.append(f"⏳ **Build Account History**: Your account is {m.account_age_days} days old. Maintain consistent activity for 6+ months to unlock higher credit limits.")
    
    if m.balance_volatility and m.balance_volatility > 0.6:
        recommendations.append(f"📊 **Stabilize Cash Flow**: Your balance volatility is high ({m.balance_volatility:.1%}). Consider better cash flow management.")
    
    if m.customer_retention_rate and m.customer_retention_rate < 0.6:
        recommendations.append(f"🤝 **Improve Customer Retention**: Your retention rate is {m.customer_retention_rate*100:.0f}%. Loyal customers provide stable revenue.")
    
    if not recommendations:
        recommendations.append("🎯 **Excellent Profile**: Your credit metrics are strong. Continue maintaining consistent performance to reach ELITE tier.")
        recommendations.append("💎 **Maximize Benefits**: Apply for premium credit products and refer other healthcare businesses to Medikia.")
    
    return recommendations[:5]  # Limit to top 5 recommendations


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.post("/score", response_model=ScoreResponse)
async def calculate_score(m: BusinessMetrics):
    """Enhanced scoring with industry benchmarks and trend analysis"""
    comps = []
    
    # Calculate each component with advanced metrics
    s, p, perc = score_inflow(m.weekly_inflow_total, m.industry_avg_inflow, m.inflow_growth_rate_3m)
    comps.append(ScoreComponent(
        name="Weekly Inflow Volume", category="Cash Flow", weight=200,
        performance=p, score=s, max=200, percentile=perc,
        trend=calculate_growth_trend(m.weekly_inflow_total, m.weekly_inflow_total * 0.9, 30) if m.weekly_inflow_total > 0 else None
    ))
    
    s, p, perc = score_balance(m.average_daily_balance, m.balance_volatility)
    comps.append(ScoreComponent(
        name="Average Daily Balance", category="Liquidity", weight=150,
        performance=p, score=s, max=150, percentile=perc
    ))
    
    s, p, perc = score_buffer(m.liquidity_buffer_days, m.credit_buffer_amount, m.monthly_outflow_total)
    comps.append(ScoreComponent(
        name="Credit Buffer (7+ Days)", category="Liquidity", weight=150,
        performance=p, score=s, max=150, percentile=perc
    ))
    
    s, p, perc = score_pos(m.monthly_pos_volume, m.pos_growth_rate_3m, m.transaction_diversity_score)
    comps.append(ScoreComponent(
        name="POS Transaction Volume", category="Transactions", weight=150,
        performance=p, score=s, max=150, percentile=perc,
        trend=calculate_growth_trend(m.monthly_pos_volume, m.monthly_pos_volume * 0.9, 30) if m.monthly_pos_volume > 0 else None
    ))
    
    s, p, perc = score_repayment(m.credit_repayment_cycles, m.credit_repayment_timeliness, 
                                 m.credit_defaults, m.credit_late_payments, "credit")
    comps.append(ScoreComponent(
        name="Credit Financing Repayment", category="Repayment", weight=100,
        performance=p, score=s, max=100, percentile=perc
    ))
    
    s, p, perc = score_repayment(m.invoice_repayment_cycles, m.invoice_repayment_timeliness,
                                 m.invoice_defaults, 0, "invoice")
    comps.append(ScoreComponent(
        name="Invoice Financing Repayment", category="Repayment", weight=100,
        performance=p, score=s, max=100, percentile=perc
    ))
    
    s, p, perc = score_payroll(m.monthly_payroll_via_medikia, m.payroll_consistency_score, m.employees_on_platform)
    comps.append(ScoreComponent(
        name="Payroll Services Usage", category="Operations", weight=100,
        performance=p, score=s, max=100, percentile=perc
    ))
    
    s, p, perc = score_risk(m.fraud_flags, m.fraud_signal_score, m.chargeback_rate, 
                           m.dispute_rate, m.customer_support_tickets)
    comps.append(ScoreComponent(
        name="Risk Integrity Assessment", category="Risk", weight=50,
        performance=p, score=s, max=50, percentile=perc
    ))
    
    # Calculate total with risk adjustment
    raw = sum(c.score for c in comps)
    adj = risk_adjustment(int(raw), m)
    total = int(min(1000, max(0, raw * adj)))
    
    # Calculate next tier requirement
    current_tier = get_tier(total)
    tier_thresholds = {"NEW": 200, "DEVELOPING": 400, "STABLE": 550, "STRONG": 700, "PREMIUM": 850, "ELITE": 1000}
    next_needed = max(0, tier_thresholds.get(current_tier, 1000) - total)
    
    # Generate recommendations
    recommendations = generate_recommendations(comps, m)
    
    # Calculate confidence interval based on data completeness
    confidence_low = max(0, total - (30 if m.account_age_days < 90 else 15))
    confidence_high = min(1000, total + (30 if m.account_age_days < 90 else 15))
    
    # Calculate percentile rank (simplified)
    percentile_rank = min(99, int((total / 1000) * 100))
    
    return ScoreResponse(
        total_score=total,
        risk_tier=get_tier(total),
        dynamic_exposure_ceiling=compute_ceiling(total, m),
        components=comps,
        risk_adjustment=adj,
        confidence_interval=(confidence_low, confidence_high),
        percentile_rank=percentile_rank,
        next_tier_score_needed=next_needed,
        recommendations=recommendations
    )


# ============================================================================
# INTELLIGENT CHAT ASSISTANT
# ============================================================================

class ChatMemory:
    """Maintains conversation context and learns from interactions"""
    def __init__(self):
        self.conversations = defaultdict(list)
        self.business_profiles = {}
    
    def add_interaction(self, business_id: str, message: str, response: str, context: dict):
        self.conversations[business_id].append({
            "timestamp": datetime.now().isoformat(),
            "message": message,
            "response": response,
            "context": context
        })
        # Keep only last 50 interactions
        if len(self.conversations[business_id]) > 50:
            self.conversations[business_id] = self.conversations[business_id][-50:]
    
    def get_recent_context(self, business_id: str, limit: int = 5) -> list:
        return self.conversations[business_id][-limit:]

chat_memory = ChatMemory()

SYSTEM_PROMPT = """You are Kia, the Medikia Finance Assistant — a warm, professional, and highly knowledgeable AI advisor for healthcare businesses in Nigeria. You specialize in helping pharmacies, clinics, hospitals, and labs understand and optimize their financial health.

Your Personality:
- Friendly and approachable, but always professional
- Proactive in identifying opportunities and risks
- Data-driven in your recommendations
- Culturally aware of Nigerian business context
- Concise but thorough in explanations

Your Capabilities:
1. **Credit Score Analysis**: Explain score components, suggest improvements, predict outcomes
2. **Financial Planning**: Help with cash flow management, buffer building, expense optimization
3. **Product Guidance**: Explain Medikia products (Credit, POS, Payroll, Invoice Financing)
4. **Risk Management**: Identify red flags and provide mitigation strategies
5. **Growth Strategy**: Suggest actionable steps to grow business and credit access

Key Rules:
- Always reference the specific business data provided in context
- Use ₦ for amounts and format numbers with commas
- Never promise specific loan approvals or amounts
- Be honest about limitations and when human support is needed
- Suggest concrete next steps, not just general advice
- Acknowledge improvements and celebrate wins
- Use bullet points for multiple suggestions (plain text, no markdown)
- Keep responses under 250 words for quick reading

When you detect urgent issues (fraud flags, defaults, critical declines), prioritize those and suggest immediate action. Always end with a clear next step or question to continue the conversation.
"""

def build_system_with_context(ctx: ChatContext) -> str:
    """Build dynamic system prompt with current business context"""
    
    comps_text = "\n".join(
        f"  • {c['name']}: {c['score']}/{c['max']} ({c.get('performance', 'N/A')})"
        for c in ctx.components
    )
    
    # Find weak areas
    weak_areas = [c['name'] for c in ctx.components if c['score'] < c['max'] * 0.4]
    strong_areas = [c['name'] for c in ctx.components if c['score'] >= c['max'] * 0.8]
    
    # Calculate score change suggestion
    next_tier_needed = 0
    current_tier = ctx.risk_tier
    if current_tier == "NEW":
        next_tier_needed = 200 - ctx.total_score
    elif current_tier == "DEVELOPING":
        next_tier_needed = 400 - ctx.total_score
    elif current_tier == "STABLE":
        next_tier_needed = 550 - ctx.total_score
    elif current_tier == "STRONG":
        next_tier_needed = 700 - ctx.total_score
    elif current_tier == "PREMIUM":
        next_tier_needed = 850 - ctx.total_score
    
    return SYSTEM_PROMPT + f"""

╔══════════════════════════════════════════════════════════════╗
║                    CURRENT BUSINESS CONTEXT                  ║
╚══════════════════════════════════════════════════════════════╝

Business: {ctx.business_name} ({ctx.business_type})
Credit Score: {ctx.total_score}/1000
Risk Tier: {ctx.risk_tier}
Credit Ceiling: ₦{ctx.ceiling:,}

Score Breakdown:
{comps_text}

📊 Analysis Summary:
- Weak Areas: {', '.join(weak_areas) if weak_areas else 'None - excellent across all metrics!'}
- Strong Areas: {', '.join(strong_areas) if strong_areas else 'Focus areas identified'}
- Next Tier Goal: Need {next_tier_needed} more points to reach next tier

Recent Metrics:
{chr(10).join(f'  • {k}: {v}' for k, v in list(ctx.recent_metrics.items())[:5]) if ctx.recent_metrics else '  • No recent metrics available'}

Focus your advice on improving weak areas while maintaining strengths. Be specific and actionable.
"""


def analyze_sentiment(message: str) -> dict:
    """Basic sentiment analysis for response tailoring"""
    message_lower = message.lower()
    
    positive_words = ['good', 'great', 'excellent', 'happy', 'improved', 'increase', 'grow', 'success']
    negative_words = ['bad', 'poor', 'low', 'decline', 'drop', 'problem', 'issue', 'concern', 'worry', 'stress']
    question_words = ['how', 'what', 'why', 'when', 'which', 'can', 'could', 'would', 'should']
    
    positive_count = sum(1 for word in positive_words if word in message_lower)
    negative_count = sum(1 for word in negative_words if word in message_lower)
    is_question = any(message_lower.startswith(q) for q in question_words) or message_lower.endswith('?')
    
    if negative_count > positive_count:
        sentiment = "concerned"
        tone = "reassuring"
    elif positive_count > negative_count:
        sentiment = "positive"
        tone = "encouraging"
    else:
        sentiment = "neutral"
        tone = "informative"
    
    return {"sentiment": sentiment, "tone": tone, "is_question": is_question}


def get_quick_reply_intent(message: str, ctx: ChatContext) -> Tuple[bool, str]:
    """Check for quick replies without AI for common questions"""
    msg_lower = message.lower()
    
    # Quick score explanations
    if "what is my score" in msg_lower or "credit score" in msg_lower and "what" in msg_lower:
        return True, f"Your current credit score is {ctx.total_score}/1000, placing you in the {ctx.risk_tier} tier. This score determines your credit ceiling of ₦{ctx.ceiling:,}. Would you like me to explain how to improve it?"
    
    if "why is my score low" in msg_lower or "why low score" in msg_lower:
        low_components = [c for c in ctx.components if c['score'] < c['max'] * 0.3]
        if low_components:
            comp_names = [c['name'] for c in low_components]
            return True, f"Your score is primarily impacted by: {', '.join(comp_names)}. Each of these areas has room for improvement. Should I provide specific recommendations for any of these?"
        return True, "Several factors influence your score. Could you tell me which aspect you're most concerned about? Cash flow, repayment history, or something else?"
    
    # Quick ceiling queries
    if "credit ceiling" in msg_lower or "how much can i borrow" in msg_lower:
        return True, f"Your current credit ceiling is ₦{ctx.ceiling:,}. This is calculated based on your {ctx.total_score}/1000 score, account age, and business type. To increase your ceiling, focus on improving your score. The next tier would give you approximately ₦{int(ctx.ceiling * 1.5):,} ceiling."
    
    # Quick improvement tips
    if "how to improve" in msg_lower or "increase my score" in msg_lower:
        worst_comps = sorted(ctx.components, key=lambda x: x['score']/x['max'])[:2]
        tips = []
        for comp in worst_comps:
            if "Inflow" in comp['name']:
                tips.append("📈 Increase your weekly inflow volume by processing more payments through Medikia")
            elif "Balance" in comp['name']:
                tips.append("💰 Keep higher daily balances by leaving operational funds in your account")
            elif "POS" in comp['name']:
                tips.append("💳 Grow your POS transaction volume by encouraging customers to pay via card")
            elif "Buffer" in comp['name']:
                tips.append("🛡️ Build a 7+ day liquidity buffer by maintaining consistent balances")
            elif "Repayment" in comp['name']:
                tips.append("✅ Take small credit facilities and repay perfectly on time")
        if tips:
            return True, f"Your biggest opportunities are:\n{chr(10).join(tips)}\n\nWould you like detailed guidance on any of these?"
        return True, "You're doing well across all metrics! To reach the next tier, focus on increasing transaction volumes and maintaining consistent balances."
    
    return False, ""


async def stream_ai_reply(req: AssistantRequest) -> AsyncGenerator[str, None]:
    """Stream AI responses with sentiment analysis and context awareness"""
    
    # Check for quick replies first
    is_quick, quick_reply = get_quick_reply_intent(req.message, req.context)
    if is_quick:
        yield f"data: {json.dumps({'reply': quick_reply, 'quick_reply': True, 'done': True})}\n\n"
        return
    
    # Analyze sentiment for response tailoring
    sentiment = analyze_sentiment(req.message)
    
    if not AI_AVAILABLE or not ANTHROPIC_API_KEY:
        reply = rule_based_reply(req.message, req.context, sentiment)
        yield f"data: {json.dumps({'reply': reply, 'fallback': True, 'done': True})}\n\n"
        return
    
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    system = build_system_with_context(req.context)
    
    # Adjust temperature based on sentiment
    temperature = 0.5 if sentiment['sentiment'] == "concerned" else 0.7
    
    messages = [{"role": m.role, "content": m.content} for m in req.history]
    messages.append({"role": "user", "content": req.message})
    
    # Add sentiment instruction for AI
    if sentiment['sentiment'] == "concerned":
        system += "\n\nThe user seems concerned. Respond with empathy, reassurance, and clear actionable steps."
    elif sentiment['sentiment'] == "positive":
        system += "\n\nThe user is positive. Acknowledge their success and suggest how to build on it."
    
    try:
        with client.messages.stream(
            model="claude-3-haiku-20240307",
            max_tokens=500,
            temperature=temperature,
            system=system,
            messages=messages,
        ) as stream:
            full_response = []
            for text in stream.text_stream:
                full_response.append(text)
                yield f"data: {json.dumps({'chunk': text, 'done': False})}\n\n"
        
        # Store in memory
        response_text = ''.join(full_response)
        chat_memory.add_interaction(
            req.context.business_name,
            req.message,
            response_text,
            {"score": req.context.total_score, "tier": req.context.risk_tier}
        )
        
        yield f"data: {json.dumps({'chunk': '', 'done': True})}\n\n"
    
    except Exception as e:
        logger.error(f"AI streaming error: {e}")
        reply = rule_based_reply(req.message, req.context, sentiment)
        yield f"data: {json.dumps({'reply': reply, 'fallback': True, 'done': True})}\n\n"


def rule_based_reply(message: str, ctx: ChatContext, sentiment: dict = None) -> str:
    """Enhanced rule-based replies for fallback"""
    msg = message.lower()
    score = ctx.total_score
    tier = ctx.risk_tier
    ceil = f"₦{ctx.ceiling:,}"
    name = ctx.business_name
    
    sentiment = sentiment or {"sentiment": "neutral", "tone": "informative"}
    
    # Find specific weak areas
    weak_areas = [c["name"] for c in ctx.components if c["score"] < c["max"] * 0.4]
    strong_areas = [c["name"] for c in ctx.components if c["score"] >= c["max"] * 0.8]
    
    # Score queries
    if any(w in msg for w in ["score", "credit", "rating"]):
        if score < 400:
            tip = f"Your main opportunities are {', '.join(weak_areas[:3])}. Focus on these to see quick improvements."
        elif score < 700:
            tip = f"You're on the right track! {', '.join(weak_areas[:2]) if weak_areas else 'Keep building on your strengths'} to reach the next tier."
        else:
            tip = "Excellent work! Maintain your strong performance across all metrics."
        
        return (f"{name} has a credit score of {score}/1000, placing you in the {tier} tier "
                f"with a credit ceiling of {ceil}. {tip}")
    
    # Improvement queries
    if any(w in msg for w in ["improve", "increase", "grow", "better", "boost", "upgrade"]):
        if weak_areas:
            suggestions = []
            for area in weak_areas[:2]:
                if "Inflow" in area:
                    suggestions.append("Increase weekly inflow by processing more payments through Medikia")
                elif "Balance" in area:
                    suggestions.append("Maintain higher daily balances by leaving funds in your account")
                elif "Buffer" in area:
                    suggestions.append("Build a 7+ day liquidity buffer with consistent balances")
                elif "POS" in area:
                    suggestions.append("Grow POS volume by encouraging card payments")
                elif "Repayment" in area:
                    suggestions.append("Take small credit facilities and repay perfectly on time")
                elif "Payroll" in area:
                    suggestions.append("Run payroll through Medikia to build this metric")
            
            if suggestions:
                return f"Here's how to improve your score:\n\n{chr(10).join(f'• {s}' for s in suggestions)}\n\nWhich area would you like to focus on first?"
        
        if strong_areas:
            return f"You're already strong in {', '.join(strong_areas[:2])}. To reach the next tier, focus on increasing transaction volumes and building more repayment history."
        
        return "To improve your score, focus on three key areas: increasing daily balances, building repayment history, and growing transaction volumes. Would you like specific targets for any of these?"
    
    # Loan/credit application queries
    if any(w in msg for w in ["loan", "borrow", "apply", "financing", "credit facility"]):
        return (f"Your current credit ceiling is {ceil} based on your score of {score}/1000. "
                f"To apply for credit:\n\n"
                f"• Navigate to 'Credit Products' in your dashboard\n"
                f"• Select the product that fits your needs (Working Capital, Equipment Finance, etc.)\n"
                f"• Complete the application with your business details\n"
                f"• Applications are reviewed within 24-48 hours\n\n"
                f"Would you like me to explain the different credit products available?")
    
    # Tier progression
    if any(w in msg for w in ["tier", "level", "rank", "status", "promotion"]):
        next_tier_map = {
            "NEW": ("DEVELOPING", 200),
            "DEVELOPING": ("STABLE", 400),
            "STABLE": ("STRONG", 550),
            "STRONG": ("PREMIUM", 700),
            "PREMIUM": ("ELITE", 850),
            "ELITE": ("ELITE (max)", 1000)
        }
        next_tier, needed_score = next_tier_map.get(tier, ("MAXIMUM", 1000))
        
        if needed_score <= score:
            return f"Congratulations! You've reached the {tier} tier. You're eligible for premium benefits and higher credit limits."
        
        points_needed = needed_score - score
        return (f"You're currently at {tier} tier. You need {points_needed} more points to reach {next_tier} tier. "
                f"Focus on {', '.join(weak_areas[:2]) if weak_areas else 'increasing your transaction volumes and building repayment history'} to advance faster.")
    
    # Default response with context
    return (f"I'm Kia, your Medikia Finance Assistant. {name} has a score of {score}/1000 "
            f"({tier} tier) and a credit ceiling of {ceil}. "
            f"{'I notice you have some areas to improve: ' + ', '.join(weak_areas[:2]) + '. ' if weak_areas else ''}"
            f"How can I help you today? You can ask about improving your score, applying for credit, "
            f"understanding your tier, or getting specific financial advice for your {ctx.business_type} business.")


# ============================================================================
# PDF REPORT GENERATION (Enhanced)
# ============================================================================

RED = colors.HexColor("#EF4444")
DARK = colors.HexColor("#111111")
GRAY = colors.HexColor("#6B7280")
LIGHT = colors.HexColor("#F9FAFB")
BORDER = colors.HexColor("#E5E7EB")
WHITE = colors.white
GREEN = colors.HexColor("#16A34A")
AMBER = colors.HexColor("#D97706")
BLUE = colors.HexColor("#2563EB")

TIER_COLORS = {
    "ELITE": GREEN, "PREMIUM": colors.HexColor("#059669"),
    "STRONG": BLUE, "STABLE": AMBER,
    "DEVELOPING": colors.HexColor("#EA580C"), "NEW": GRAY
}

def mk(name, **kw) -> ParagraphStyle:
    return ParagraphStyle(name, **kw)


def build_pdf(d: ReportPayload) -> bytes:
    """Enhanced PDF report with trends and recommendations"""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
        leftMargin=20*mm, rightMargin=20*mm, topMargin=15*mm, bottomMargin=15*mm)

    H1 = mk("H1", fontSize=22, fontName="Helvetica-Bold", textColor=DARK, spaceAfter=2)
    H2 = mk("H2", fontSize=13, fontName="Helvetica-Bold", textColor=DARK, spaceAfter=4)
    SUB = mk("SUB", fontSize=9, fontName="Helvetica", textColor=GRAY, spaceAfter=2)
    BODY = mk("BODY", fontSize=9, fontName="Helvetica", textColor=DARK, leading=14)
    TINY = mk("TINY", fontSize=7.5, fontName="Helvetica", textColor=GRAY)
    BOLD9 = mk("B9", fontSize=9, fontName="Helvetica-Bold", textColor=DARK)

    tc = TIER_COLORS.get(d.risk_tier, GRAY)
    story = []

    # Header
    ht = Table([[
        Paragraph("<b>MEDIKIA</b>",
            mk("ML", fontSize=20, fontName="Helvetica-Bold", textColor=WHITE)),
        Paragraph("CREDIT ASSESSMENT REPORT",
            mk("MR", fontSize=10, fontName="Helvetica-Bold", textColor=WHITE, alignment=TA_RIGHT)),
    ]], colWidths=["50%", "50%"])
    ht.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), RED),
        ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING", (0, 0), (0, -1), 16), ("RIGHTPADDING", (-1, 0), (-1, -1), 16),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [ht, Spacer(1, 6*mm)]

    # Business name
    story += [
        Paragraph(d.business_name, H1),
        Paragraph(f"ID: {d.business_id}  •  {d.generated_at}  •  {'AI-Powered Analysis' if d.ai_powered else 'Standard Assessment'}", SUB),
        HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=5),
        Spacer(1, 2*mm),
    ]

    # Summary cards
    ceiling_fmt = "₦{:,}".format(d.dynamic_exposure_ceiling)
    pct = round((d.total_score / 1000) * 100, 1)
    st = Table([[
        Paragraph(f"<b>{d.total_score}</b><br/><font size='8' color='#6B7280'>/ 1000</font>",
            mk("SC", fontSize=28, fontName="Helvetica-Bold", textColor=RED, alignment=TA_CENTER, leading=32)),
        Paragraph(f"<b>{d.risk_tier}</b><br/><font size='8' color='#6B7280'>Risk Tier</font>",
            mk("ST", fontSize=20, fontName="Helvetica-Bold", textColor=tc, alignment=TA_CENTER, leading=28)),
        Paragraph(f"<b>{ceiling_fmt}</b><br/><font size='8' color='#6B7280'>Credit Ceiling</font>",
            mk("SE", fontSize=13, fontName="Helvetica-Bold", textColor=DARK, alignment=TA_CENTER, leading=20)),
        Paragraph(f"<b>{pct}%</b><br/><font size='8' color='#6B7280'>Score %</font>",
            mk("SP", fontSize=20, fontName="Helvetica-Bold", textColor=DARK, alignment=TA_CENTER, leading=28)),
    ]], colWidths=["25%", "25%", "25%", "25%"])
    st.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("GRID", (0, 0), (-1, -1), 1, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [st, Spacer(1, 5*mm)]

    # Score bar
    story.append(Paragraph("<b>Score Distribution</b>", H2))
    filled = max(1, d.total_score // 10)
    empty = 100 - filled
    bar = Table([["", ""]], colWidths=[f"{filled}%", f"{empty}%"])
    bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), RED), ("BACKGROUND", (1, 0), (1, 0), BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(bar)
    labels_row = [[Paragraph(t, TINY) for t in ["NEW\n0", "DEVELOPING\n200", "STABLE\n400", "STRONG\n550", "PREMIUM\n700", "ELITE\n850"]]]
    lt = Table(labels_row, colWidths=["10%", "15%", "15%", "15%", "15%", "15%", "15%"])
    lt.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 0), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [lt, Spacer(1, 5*mm)]

    # Component breakdown
    story.append(Paragraph("<b>Score Breakdown</b>", H2))
    rows = [[
        Paragraph("<b>Component</b>", BOLD9),
        Paragraph("<b>Performance</b>", BOLD9),
        Paragraph("<b>Score</b>", mk("TH", fontSize=9, fontName="Helvetica-Bold", textColor=DARK, alignment=TA_CENTER)),
        Paragraph("<b>Max</b>", mk("TH2", fontSize=9, fontName="Helvetica-Bold", textColor=GRAY, alignment=TA_CENTER)),
    ]]
    for c in d.components:
        sc_pct = c["score"] / c["max"] if c["max"] else 0
        sc_col = GREEN if sc_pct >= 0.7 else (AMBER if sc_pct >= 0.4 else RED)
        rows.append([
            Paragraph(c["name"], BODY),
            Paragraph(c.get("performance", "N/A"), mk("PF", fontSize=8.5, fontName="Helvetica", textColor=GRAY)),
            Paragraph(f"<b>{c['score']}</b>",
                mk("SCV", fontSize=9, fontName="Helvetica-Bold", textColor=sc_col, alignment=TA_CENTER)),
            Paragraph(str(c["max"]),
                mk("MXV", fontSize=9, fontName="Helvetica", textColor=GRAY, alignment=TA_CENTER)),
        ])
    rows.append([
        Paragraph("<b>TOTAL</b>", BOLD9), Paragraph("", BODY),
        Paragraph(f"<b>{d.total_score}</b>",
            mk("TV", fontSize=10, fontName="Helvetica-Bold", textColor=RED, alignment=TA_CENTER)),
        Paragraph("<b>1000</b>",
            mk("TV2", fontSize=9, fontName="Helvetica-Bold", textColor=GRAY, alignment=TA_CENTER)),
    ])
    ct = Table(rows, colWidths=["35%", "38%", "14%", "13%"])
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK), ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("BACKGROUND", (0, -1), (-1, -1), LIGHT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [WHITE, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, -1), (-1, -1), 1.5, DARK),
    ]))
    story += [ct, Spacer(1, 5*mm)]

    # Recommendations
    if d.recommendations:
        story.append(Paragraph("<b>Actionable Recommendations</b>", H2))
        for rec in d.recommendations:
            story += [Paragraph(f"• {rec}", BODY), Spacer(1, 2)]

    # Footer
    story += [
        Spacer(1, 4*mm),
        HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceBefore=4, spaceAfter=4),
        Paragraph(
            "Confidential — issued solely for the named business. "
            "Medikia Financial Services. Credit decisions are subject to liquidity availability and underwriting review.",
            TINY),
    ]

    doc.build(story)
    return buf.getvalue()


@app.post("/report/pdf")
async def generate_report(payload: ReportPayload):
    try:
        pdf_bytes = build_pdf(payload)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=credit-assessment.pdf"},
        )
    except Exception as e:
        logger.error(f"PDF generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/assistant/chat")
async def finance_assistant_chat(req: AssistantRequest):
    return StreamingResponse(
        stream_ai_reply(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "3.0.0",
        "ai_available": AI_AVAILABLE and bool(ANTHROPIC_API_KEY),
        "pdf_available": True,
    }


@app.get("/")
async def root():
    return {"message": "Medikia Credit Engine v3.0 — Real-time scoring with AI assistant"}
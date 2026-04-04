

from __future__ import annotations

import io
import json
import os
import logging
from typing import Optional, AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel, Field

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

app = FastAPI(title="Medikia Credit Engine", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")



class BusinessMetrics(BaseModel):
    business_id: str
    business_name: Optional[str] = "Unknown Business"
    weekly_inflow_total: float = Field(0, ge=0)
    monthly_inflow_total: float = Field(0, ge=0)
    average_daily_balance: float = Field(0, ge=0)
    liquidity_buffer_days: int = Field(0, ge=0)
    credit_buffer_amount: float = Field(0, ge=0)
    monthly_pos_volume: float = Field(0, ge=0)
    credit_repayment_cycles: int = Field(0, ge=0)
    credit_repayment_timeliness: Optional[float] = None
    invoice_repayment_cycles: int = Field(0, ge=0)
    invoice_repayment_timeliness: Optional[float] = None
    monthly_payroll_via_medikia: float = Field(0, ge=0)
    fraud_signal_score: float = Field(0, ge=0, le=1)
    fraud_flags: int = Field(0, ge=0)
    account_age_days: int = Field(0, ge=0)
    exposure_phase: int = Field(1, ge=1, le=3)


class ScoreComponent(BaseModel):
    name: str
    performance: str
    score: float
    max: int


class ScoreResponse(BaseModel):
    total_score: int
    risk_tier: str
    dynamic_exposure_ceiling: int
    components: list[ScoreComponent]
    ai_powered: bool = True
    risk_adjustment: float = 1.0


class ReportPayload(BaseModel):
    business_name: str
    business_id: str
    total_score: int
    risk_tier: str
    dynamic_exposure_ceiling: int
    ai_powered: bool = False
    generated_at: str = ""
    components: list[dict]


class ChatContext(BaseModel):
    business_name: str
    total_score: int
    risk_tier: str
    ceiling: int
    components: list[dict]


class ChatMessage(BaseModel):
    role: str
    content: str


class AssistantRequest(BaseModel):
    message: str
    context: ChatContext
    history: list[ChatMessage] = []



def score_inflow(v: float) -> tuple[float, str]:
    if v >= 5_000_000:  return 200, f"₦{v/1e6:.1f}M weekly"
    if v >= 2_500_000:  return 150, f"₦{v/1e6:.1f}M weekly"
    if v >= 1_000_000:  return 100, f"₦{v/1e6:.1f}M weekly"
    if v >= 500_000:    return  60, f"₦{v/1000:.0f}K weekly"
    if v >= 100_000:    return  30, f"₦{v/1000:.0f}K weekly"
    return 0, "No meaningful inflow"

def score_balance(v: float) -> tuple[float, str]:
    if v >= 5_000_000:  return 150, f"₦{v/1e6:.1f}M retained daily"
    if v >= 2_000_000:  return 112, f"₦{v/1e6:.1f}M retained daily"
    if v >= 500_000:    return  75, f"₦{v/1000:.0f}K retained daily"
    if v >= 100_000:    return  40, f"₦{v/1000:.0f}K retained daily"
    return 0, "Insufficient balance"

def score_buffer(days: int, amt: float) -> tuple[float, str]:
    label = f"₦{amt/1e6:.1f}M retained for {days}+ days"
    if days >= 30: return 150, label
    if days >= 14: return 120, label
    if days >= 7:  return 112, label
    if days >= 3:  return  60, label
    return 0, "No liquidity buffer"

def score_pos(v: float) -> tuple[float, str]:
    if v >= 10_000_000: return 150, f"₦{v/1e6:.1f}M POS monthly"
    if v >= 4_000_000:  return 112, f"₦{v/1e6:.1f}M POS monthly"
    if v >= 1_000_000:  return  75, f"₦{v/1e6:.1f}M POS monthly"
    if v >= 200_000:    return  40, f"₦{v/1000:.0f}K POS monthly"
    return 0, "No POS activity"

def score_repayment(cycles: int, timeliness: Optional[float], kind: str) -> tuple[float, str]:
    if cycles == 0: return 0, "No repayment history"
    base = min(100, cycles * 20)
    if timeliness is not None:
        if timeliness >= 1.0: base = min(100, base + 10)
        elif timeliness < 0.8: base = max(0, base - 20)
    return base, f"{cycles} successful {kind} cycle(s)"

def score_payroll(v: float) -> tuple[float, str]:
    if v >= 5_000_000: return 100, f"₦{v/1e6:.1f}M/month via Medikia Payroll"
    if v >= 1_000_000: return  75, f"₦{v/1e6:.1f}M/month via Medikia Payroll"
    if v >= 200_000:   return  40, f"₦{v/1000:.0f}K/month via Medikia Payroll"
    if v > 0:          return  20, f"₦{v/1000:.0f}K/month via Medikia Payroll"
    return 0, "No payroll usage"

def score_risk(flags: int, signal: float) -> tuple[float, str]:
    if flags == 0 and signal == 0: return 50, "No fraudulent activity"
    if flags == 0: return max(0, int(50 - signal * 30)), f"Low fraud signal ({signal:.2f})"
    return max(0, 50 - flags * 25), f"{flags} fraud flag(s) detected"

def get_tier(score: int) -> str:
    if score >= 850: return "ELITE"
    if score >= 650: return "STRONG"
    if score >= 400: return "STABLE"
    if score >= 150: return "DEVELOPING"
    return "NEW"

def compute_ceiling(score: int, m: BusinessMetrics) -> int:
    base     = 5_000_000
    phase1   = (score / 1000) * 15_000_000
    maturity = 0.3 if m.account_age_days >= 365 else 0
    return int(min(100_000_000, base + phase1 + maturity * 30_000_000))

def risk_adjustment(score: int, m: BusinessMetrics) -> float:
    adj = 1.0
    if m.account_age_days >= 365: adj += 0.05
    if m.credit_repayment_timeliness and m.credit_repayment_timeliness >= 1.0: adj += 0.05
    if m.fraud_flags > 0: adj -= 0.3 * m.fraud_flags
    if m.liquidity_buffer_days < 3: adj -= 0.1
    return max(0.5, min(1.2, adj))


@app.post("/score", response_model=ScoreResponse)
async def calculate_score(m: BusinessMetrics):
    comps = []
    s, p = score_inflow(m.weekly_inflow_total);           comps.append(ScoreComponent(name="Weekly Inflow Volume",       performance=p, score=s, max=200))
    s, p = score_balance(m.average_daily_balance);        comps.append(ScoreComponent(name="Average Daily Balance",      performance=p, score=s, max=150))
    s, p = score_buffer(m.liquidity_buffer_days, m.credit_buffer_amount); comps.append(ScoreComponent(name="Credit Buffer (7+ Days)", performance=p, score=s, max=150))
    s, p = score_pos(m.monthly_pos_volume);               comps.append(ScoreComponent(name="POS Transaction Volume",     performance=p, score=s, max=150))
    s, p = score_repayment(m.credit_repayment_cycles, m.credit_repayment_timeliness, "credit");  comps.append(ScoreComponent(name="Credit Financing Repayment",  performance=p, score=s, max=100))
    s, p = score_repayment(m.invoice_repayment_cycles, m.invoice_repayment_timeliness, "invoice"); comps.append(ScoreComponent(name="Invoice Financing Repayment", performance=p, score=s, max=100))
    s, p = score_payroll(m.monthly_payroll_via_medikia);  comps.append(ScoreComponent(name="Payroll Services Usage",     performance=p, score=s, max=100))
    s, p = score_risk(m.fraud_flags, m.fraud_signal_score); comps.append(ScoreComponent(name="Risk Integrity Assessment", performance=p, score=s, max=50))

    raw  = sum(c.score for c in comps)
    adj  = risk_adjustment(int(raw), m)
    total = int(min(1000, max(0, raw * adj)))

    return ScoreResponse(
        total_score=total, risk_tier=get_tier(total),
        dynamic_exposure_ceiling=compute_ceiling(total, m),
        components=comps, risk_adjustment=adj,
    )


RED    = colors.HexColor("#EF4444")
DARK   = colors.HexColor("#111111")
GRAY   = colors.HexColor("#6B7280")
LIGHT  = colors.HexColor("#F9FAFB")
BORDER = colors.HexColor("#E5E7EB")
WHITE  = colors.white
GREEN  = colors.HexColor("#16A34A")
AMBER  = colors.HexColor("#D97706")
BLUE   = colors.HexColor("#2563EB")

TIER_COLORS = {"ELITE": GREEN, "STRONG": BLUE, "STABLE": AMBER,
               "DEVELOPING": colors.HexColor("#EA580C"), "NEW": GRAY}

def mk(name, **kw) -> ParagraphStyle:
    return ParagraphStyle(name, **kw)

def build_pdf(d: ReportPayload) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
        leftMargin=20*mm, rightMargin=20*mm, topMargin=15*mm, bottomMargin=15*mm)

    H1   = mk("H1",   fontSize=22, fontName="Helvetica-Bold", textColor=DARK, spaceAfter=2)
    H2   = mk("H2",   fontSize=13, fontName="Helvetica-Bold", textColor=DARK, spaceAfter=4)
    SUB  = mk("SUB",  fontSize=9,  fontName="Helvetica",      textColor=GRAY, spaceAfter=2)
    BODY = mk("BODY", fontSize=9,  fontName="Helvetica",      textColor=DARK, leading=14)
    TINY = mk("TINY", fontSize=7.5,fontName="Helvetica",      textColor=GRAY)
    BOLD9= mk("B9",   fontSize=9,  fontName="Helvetica-Bold", textColor=DARK)

    tc = TIER_COLORS.get(d.risk_tier, GRAY)
    story = []

    # Header
    ht = Table([[
        Paragraph("<b>MEDIKIA</b>",
            mk("ML", fontSize=20, fontName="Helvetica-Bold", textColor=WHITE)),
        Paragraph("CREDIT ASSESSMENT REPORT",
            mk("MR", fontSize=10, fontName="Helvetica-Bold", textColor=WHITE, alignment=TA_RIGHT)),
    ]], colWidths=["50%","50%"])
    ht.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,-1),RED),
        ("TOPPADDING",(0,0),(-1,-1),12),("BOTTOMPADDING",(0,0),(-1,-1),12),
        ("LEFTPADDING",(0,0),(0,-1),16),("RIGHTPADDING",(-1,0),(-1,-1),16),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story += [ht, Spacer(1,6*mm)]

    # Business name
    story += [
        Paragraph(d.business_name, H1),
        Paragraph(f"ID: {d.business_id}  •  {d.generated_at}  •  {'AI-Powered' if d.ai_powered else 'Rule Engine'}",SUB),
        HRFlowable(width="100%",thickness=1,color=BORDER,spaceAfter=5),
        Spacer(1,2*mm),
    ]

    # Summary cards
    ceiling_fmt = "₦{:,}".format(d.dynamic_exposure_ceiling)
    pct = round((d.total_score / 1000) * 100, 1)
    st = Table([[
        Paragraph(f"<b>{d.total_score}</b><br/><font size='8' color='#6B7280'>/ 1000</font>",
            mk("SC",fontSize=28,fontName="Helvetica-Bold",textColor=RED,alignment=TA_CENTER,leading=32)),
        Paragraph(f"<b>{d.risk_tier}</b><br/><font size='8' color='#6B7280'>Risk Tier</font>",
            mk("ST",fontSize=20,fontName="Helvetica-Bold",textColor=tc,alignment=TA_CENTER,leading=28)),
        Paragraph(f"<b>{ceiling_fmt}</b><br/><font size='8' color='#6B7280'>Credit Ceiling</font>",
            mk("SE",fontSize=13,fontName="Helvetica-Bold",textColor=DARK,alignment=TA_CENTER,leading=20)),
        Paragraph(f"<b>{pct}%</b><br/><font size='8' color='#6B7280'>Score %</font>",
            mk("SP",fontSize=20,fontName="Helvetica-Bold",textColor=DARK,alignment=TA_CENTER,leading=28)),
    ]], colWidths=["25%","25%","25%","25%"])
    st.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,-1),LIGHT),("GRID",(0,0),(-1,-1),1,BORDER),
        ("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story += [st, Spacer(1,5*mm)]

    # Score bar
    story.append(Paragraph("<b>Score Distribution</b>", H2))
    filled = max(1, d.total_score // 10)
    empty  = 100 - filled
    bar = Table([["",""]], colWidths=[f"{filled}%",f"{empty}%"])
    bar.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(0,0),RED),("BACKGROUND",(1,0),(1,0),BORDER),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story.append(bar)
    labels_row = [[Paragraph(t, TINY) for t in ["NEW\n0","DEVELOPING\n150","STABLE\n400","STRONG\n650","ELITE\n850"]]]
    lt = Table(labels_row, colWidths=["10%","18%","18%","18%","18%","18%"])
    lt.setStyle(TableStyle([("TOPPADDING",(0,0),(-1,-1),2),("BOTTOMPADDING",(0,0),(-1,-1),0),("LEFTPADDING",(0,0),(-1,-1),0)]))
    story += [lt, Spacer(1,5*mm)]

    # Component breakdown table
    story.append(Paragraph("<b>Score Breakdown</b>", H2))
    rows = [[
        Paragraph("<b>Component</b>",  BOLD9),
        Paragraph("<b>Performance</b>",BOLD9),
        Paragraph("<b>Score</b>", mk("TH",fontSize=9,fontName="Helvetica-Bold",textColor=DARK,alignment=TA_CENTER)),
        Paragraph("<b>Max</b>",   mk("TH2",fontSize=9,fontName="Helvetica-Bold",textColor=GRAY,alignment=TA_CENTER)),
    ]]
    for c in d.components:
        sc_pct = c["score"] / c["max"] if c["max"] else 0
        sc_col = GREEN if sc_pct >= 0.7 else (AMBER if sc_pct >= 0.3 else RED)
        rows.append([
            Paragraph(c["name"],        BODY),
            Paragraph(c["performance"], mk("PF",fontSize=8.5,fontName="Helvetica",textColor=GRAY)),
            Paragraph(f"<b>{c['score']}</b>",
                mk("SCV",fontSize=9,fontName="Helvetica-Bold",textColor=sc_col,alignment=TA_CENTER)),
            Paragraph(str(c["max"]),
                mk("MXV",fontSize=9,fontName="Helvetica",textColor=GRAY,alignment=TA_CENTER)),
        ])
    rows.append([
        Paragraph("<b>TOTAL</b>", BOLD9), Paragraph("",BODY),
        Paragraph(f"<b>{d.total_score}</b>",
            mk("TV",fontSize=10,fontName="Helvetica-Bold",textColor=RED,alignment=TA_CENTER)),
        Paragraph("<b>1000</b>",
            mk("TV2",fontSize=9,fontName="Helvetica-Bold",textColor=GRAY,alignment=TA_CENTER)),
    ])
    ct = Table(rows, colWidths=["35%","38%","14%","13%"])
    ct.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),DARK),("TEXTCOLOR",(0,0),(-1,0),WHITE),
        ("BACKGROUND",(0,-1),(-1,-1),LIGHT),
        ("ROWBACKGROUNDS",(0,1),(-1,-2),[WHITE,LIGHT]),
        ("GRID",(0,0),(-1,-1),0.5,BORDER),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LEFTPADDING",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LINEABOVE",(0,-1),(-1,-1),1.5,DARK),
    ]))
    story += [ct, Spacer(1,5*mm)]

    # Recommendations
    story.append(Paragraph("<b>Recommendations</b>", H2))
    notes = []
    for c in d.components:
        pct_c = c["score"] / c["max"] if c["max"] else 0
        if c["score"] == 0:
            notes.append(f"<b>{c['name']}</b>: No activity recorded — building history here will significantly boost your score.")
        elif pct_c < 0.5:
            notes.append(f"<b>{c['name']}</b>: Below 50% of maximum. Consistent improvement will unlock a higher credit ceiling.")
    if not notes:
        notes = ["All components performing at acceptable levels. Maintain consistency to progress to the next tier."]
    for n in notes:
        story += [Paragraph(f"• {n}", BODY), Spacer(1,2)]

    # Footer
    story += [
        Spacer(1,4*mm),
        HRFlowable(width="100%",thickness=0.5,color=BORDER,spaceBefore=4,spaceAfter=4),
        Paragraph(
            "Confidential — issued solely for the named business. "
            "Medikia Financial Services. Credit decisions are subject to liquidity availability and hybrid underwriting.",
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


# ══════════════════════════════════════════════════════════════════════════════
# ROUTE: /assistant/chat  (SSE streaming via Anthropic Claude)
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are the Medikia Finance Assistant — a professional, 
friendly AI advisor embedded inside the Medikia healthcare business banking platform. 
You help healthcare businesses (pharmacies, clinics, hospitals) understand and improve 
their credit scores, manage their credit ceiling, and make smart financial decisions.

Rules:
- Always be concise, specific, and actionable.
- Never make up numbers — use only what's in the context provided.
- If asked about topics outside credit/finance, politely redirect.
- Format responses in plain text — no markdown headers, no bullet symbols like *.
- Use ₦ for Nigerian Naira amounts.
- Speak confidently but never promise loan approval.
"""

def build_system_with_context(ctx: ChatContext) -> str:
    comps_text = "\n".join(
        f"  - {c['name']}: {c['score']}/{c['max']} — {c['performance']}"
        for c in ctx.components
    )
    return SYSTEM_PROMPT + f"""

Current Business Context:
Business: {ctx.business_name}
Credit Score: {ctx.total_score}/1000
Risk Tier: {ctx.risk_tier}
Credit Ceiling: ₦{ctx.ceiling:,}

Score Breakdown:
{comps_text}
"""

def rule_based_reply(message: str, ctx: ChatContext) -> str:
    msg   = message.lower()
    score = ctx.total_score
    tier  = ctx.risk_tier
    ceil  = f"₦{ctx.ceiling:,}"
    name  = ctx.business_name

    gaps = [c["name"] for c in ctx.components if c["score"] < c["max"] * 0.5]

    if any(w in msg for w in ["score","credit","rating"]):
        tip = ("Focus on building inflow volume and maintaining daily balances."
               if score < 400 else
               "Keep up your activity to advance to the next tier.")
        return (f"{name} has a credit score of {score}/1000, placing you in the {tier} tier "
                f"with a credit ceiling of {ceil}. {tip}")

    if any(w in msg for w in ["improve","increase","grow","better","boost"]):
        if not gaps:
            return ("Your scores are solid across all components. "
                    "Build more repayment cycles and increase POS volume to advance.")
        return (f"Your biggest improvement areas are: {', '.join(gaps)}. "
                f"Strengthening these will directly increase your score and unlock a higher credit ceiling.")

    if any(w in msg for w in ["loan","borrow","apply","financing","credit"]):
        return (f"Your current credit ceiling is {ceil} based on a score of {score}/1000. "
                f"All credit applications go through hybrid underwriting review. "
                f"Navigate to the Loan Application section to apply.")

    if any(w in msg for w in ["tier","level","rank","status"]):
        next_tier = {"NEW":"DEVELOPING (150+)","DEVELOPING":"STABLE (400+)",
                     "STABLE":"STRONG (650+)","STRONG":"ELITE (850+)"}.get(tier,"the highest tier")
        return (f"You're currently at {tier} tier. Next milestone: {next_tier}. "
                f"Consistent daily transactions and completing repayment cycles are the fastest paths forward.")

    if any(w in msg for w in ["ceiling","limit","maximum","exposure"]):
        return (f"Your current credit ceiling is {ceil}, based on your score of {score}/1000. "
                f"The ceiling formula is: ₦5M base + (score/1000 × ₦15M). "
                f"Reaching a score of 1000 unlocks a ceiling of ₦20M at Phase 1.")

    return (f"I'm your Medikia Finance Assistant. {name} has a score of {score}/1000 "
            f"({tier} tier) and a credit ceiling of {ceil}. "
            f"Ask me about improving your score, your tier progression, or how to apply for credit financing.")


async def stream_ai_reply(req: AssistantRequest) -> AsyncGenerator[str, None]:
    if not AI_AVAILABLE or not ANTHROPIC_API_KEY:
        reply = rule_based_reply(req.message, req.context)
        yield f"data: {json.dumps({'reply': reply, 'fallback': True, 'done': True})}\n\n"
        return

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    system = build_system_with_context(req.context)

    messages = [{"role": m.role, "content": m.content} for m in req.history]
    messages.append({"role": "user", "content": req.message})

    try:
        with client.messages.stream(
            model="claude-haiku-4-5-20251001",
            max_tokens=400,
            system=system,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield f"data: {json.dumps({'chunk': text, 'done': False})}\n\n"

        yield f"data: {json.dumps({'chunk': '', 'done': True})}\n\n"

    except Exception as e:
        logger.error(f"AI streaming error: {e}")
        reply = rule_based_reply(req.message, req.context)
        yield f"data: {json.dumps({'reply': reply, 'fallback': True, 'done': True})}\n\n"


@app.post("/assistant/chat")
async def finance_assistant_chat(req: AssistantRequest):
    return StreamingResponse(
        stream_ai_reply(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ══════════════════════════════════════════════════════════════════════════════
# HEALTH
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "ai_available": AI_AVAILABLE and bool(ANTHROPIC_API_KEY),
        "pdf_available": True,
    }

@app.get("/")
async def root():
    return {"message": "Medikia Credit Engine v2.0 — POST /score | /report/pdf | /assistant/chat"}
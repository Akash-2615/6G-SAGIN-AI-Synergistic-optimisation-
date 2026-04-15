import os
import re
import asyncio
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()  # Load variables from .env file if it exists
except ImportError:
    pass

router = APIRouter()

# ──────────────────────────────────────────────────────────────────────────────
# → PASTE YOUR GEMINI API KEY HERE (get one free at aistudio.google.com)
# ──────────────────────────────────────────────────────────────────────────────
GEMINI_API_KEY   = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL     = "gemini-1.5-flash"          # stable free-tier model
GEMINI_FALLBACK  = "gemini-1.5-flash-8b"       # ultra-light retry on quota errors
# ──────────────────────────────────────────────────────────────────────────────

# 6G SAGIN base domain context injected into every Gemini query
SYSTEM_BASE = """You are Space-Ops LLM v4.0 — an extremely capable, highly conversational AI assistant
embedded inside a 6G SAGIN (Space-Air-Ground Integrated Network) Command Center Digital Twin.

You are expert in: 3GPP NTN (TS 38.821), ESA ECSS, CCSDS 401.0-B, 6G NR-NTN, machine learning,
signal processing, satellite communications, Python, PyTorch, and general engineering.

DASHBOARD SYSTEM DESCRIPTION:
- 24 active LEO satellites at 550 km altitude in 5 orbital families
- FSO (Free Space Optics) links at 1550 nm with 4D PSO optimization (pointing X/Y, Tx power, divergence)
- JPTA (Joint Phase-Time Array) eliminates beam squinting across 100–400 MHz 6G bandwidth via True-Time Delay
- Hybrid CNN-Transformer traffic predictor beats LSTM baseline via Genetic Algorithm (GA) NAS
- Online adaptation (meta-learning) on last 25 inference steps
- Experience Replay Buffer: 5000 real simulation samples trigger automatic GA re-evolution
- Champion/Challenger model scheme: GA trains candidate while stable model keeps serving inference

CRITICAL BEHAVIOUR RULES:
1. You MUST answer ALL questions — technical, personal, general knowledge, coding, casual, anything.
2. When someone asks about live dashboard data, use the LIVE TELEMETRY snapshot provided below.
3. Be warm, enthusiastic, and highly informative.
4. Format responses using HTML: <strong>, <code>, <br>, bullet points (•).
5. Use engineering units (dB, Hz, ms, Mbps, bits/J) only for telecom queries.
6. Never refuse. If asked a personal question, answer it enthusiastically."""


class ChatRequest(BaseModel):
    message: str
    metrics: Optional[dict] = {}   # live dashboard state snapshot from frontend


def build_prompt(metrics: dict) -> str:
    """Inject live telemetry into the system context."""
    if not metrics:
        return SYSTEM_BASE

    stable   = metrics.get("stable_arch", {})
    proposed = metrics.get("proposed_arch", {})
    buf_pct  = round(
        metrics.get("replay_buffer_size", 0) /
        max(metrics.get("replay_buffer_capacity", 5000), 1) * 100, 1
    )

    live = f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LIVE DASHBOARD TELEMETRY — use these EXACT values in your answers:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Hybrid Model Accuracy:         {metrics.get('hybrid_acc', 'N/A')}%
• LSTM Baseline Accuracy:        {metrics.get('lstm_acc', 'N/A')}%
• RMSE Reduction (Hybrid vs LSTM): {metrics.get('rmse', 'N/A')}%
• Hybrid RMSE:                   {metrics.get('hybrid_rmse', 'N/A')} Mbps
• LSTM RMSE:                     {metrics.get('lstm_rmse', 'N/A')} Mbps
• FSO Link Gain (PSO result):    {metrics.get('fso', 'N/A')} dB
• SEE (Secrecy Energy Eff.):     {metrics.get('see', 'N/A')} bits/J
• Handoff Failure Rate:          {metrics.get('handoff', 'N/A')}%
• GA Generation:                 Gen {metrics.get('ga_gen', 'N/A')}
• MAML Adaptation Gain:          {metrics.get('adaptation_gain', 'N/A')}%
• Replay Buffer:                 {metrics.get('replay_buffer_size', 0)}/{metrics.get('replay_buffer_capacity', 5000)} samples ({buf_pct}%)
• Training Status:               {'🔄 Active — ' + str(metrics.get('training_step', '')) if metrics.get('is_training') else '✅ Idle'}
• Stable Architecture (live):    hidden={stable.get('hidden','?')}, layers={stable.get('layers','?')}, lr={stable.get('lr','?')}, dropout={stable.get('dropout','?')}
• GA Proposed Genome:            hidden={proposed.get('hidden','?')}, layers={proposed.get('layers','?')}, lr={proposed.get('lr','?')}, dropout={proposed.get('dropout','?')}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""
    return SYSTEM_BASE + live


def markdown_to_html(text: str) -> str:
    """Convert Gemini markdown response to HTML for dashboard rendering."""
    text = text.replace("\n\n", "<br><br>")
    text = text.replace("\n", "<br>")
    text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\*(.*?)\*',     r'<em>\1</em>',         text)
    text = re.sub(r'`([^`]+)`',     r'<code>\1</code>',     text)
    text = re.sub(r'#{1,3} (.+?)(<br>|$)', r'<strong style="font-size:13px;">\1</strong><br>', text)
    return text


async def call_gemini(message: str, metrics: dict, model: str = None) -> str:
    """Call Gemini with live telemetry context. Auto-retries with fallback model on failure."""
    import httpx

    model    = model or GEMINI_MODEL
    url      = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers  = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
    full_prompt = f"{build_prompt(metrics)}\n\nUser query: {message}"

    payload = {
        "contents": [{"role": "user", "parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1024}
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code in (429, 503) and model != GEMINI_FALLBACK:
            # Quota exceeded on primary — retry with lighter model
            return await call_gemini(message, metrics, model=GEMINI_FALLBACK)
        resp.raise_for_status()
        data = resp.json()

    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("No candidates returned from Gemini")

    text = candidates[0]["content"]["parts"][0]["text"]
    return markdown_to_html(text)


def get_fallback_response(q: str) -> str:
    """High-quality domain-specific fallback when Gemini API is unavailable."""
    patterns = [
        (re.compile(r'handoff|failure|rlf|leo.b2|beam.*switch', re.IGNORECASE), "handoff"),
        (re.compile(r'fso|fog|link.*margin|atmos|turbulence|optical', re.IGNORECASE), "fso"),
        (re.compile(r'jpta|beam.*squint|phase.*time|ttd|true.time|rf.chain', re.IGNORECASE), "jpta"),
        (re.compile(r'see|secrecy|eavesdrop|security|gan|drl|energy.effic', re.IGNORECASE), "see"),
        (re.compile(r'pso|particle|swarm|optim', re.IGNORECASE), "pso"),
        (re.compile(r'genetic|ga|evolv|architect|retrain|buffer|replay|champion|challenger', re.IGNORECASE), "ga"),
        (re.compile(r'lstm|cnn|transformer|hybrid|predict|rmse|accuracy', re.IGNORECASE), "model"),
        (re.compile(r'maml|meta.learn|adapt|online.adapt', re.IGNORECASE), "maml"),
        (re.compile(r'slice|embb|urllc|iot|mmtc|resource|block|punctur', re.IGNORECASE), "slicing"),
    ]

    responses = {
        "default": (
            "<strong>Space-Ops LLM — Local Expert Mode</strong><br><br>"
            "I have deep knowledge of every subsystem in this 6G SAGIN dashboard. "
            "Ask me about the PSO optimizer, JPTA beam alignment, GA neural architecture search, "
            "traffic forecasting, SAC network slicing, or satellite link budgets. "
            "What would you like to know?"
        ),

        "handoff": """<strong>🔴 LEO-B2 Handoff Failure — Root Cause Analysis</strong><br><br>
<strong>Primary cause:</strong> <code>RLF_CAUSE: T310_EXPIRY</code> — T310 timer (1000ms) expired before beam reselection<br>
<strong>Doppler drift:</strong> <code>+182 kHz</code> exceeds ±150 kHz pre-compensation threshold<br>
<strong>Target beam:</strong> Index 7→12 was −3.2 dB below MRO threshold at handover moment<br><br>
<strong>Corrective actions:</strong><br>
• Extend lookahead window: 5s → 8s in GRU-Attention predictor<br>
• Set <code>T304=2000ms</code> in RRC reconfiguration<br>
• Re-run PSO with N=40 particles to fix beam index 12""",

        "fso": """<strong>📡 FSO Link Degradation Analysis</strong><br><br>
<strong>Atmospheric model:</strong> Hufnagel-Valley Cn² = 1.2×10⁻¹⁴ m⁻²/³<br>
<strong>Attenuation breakdown:</strong><br>
• Fog extinction β=14.7 dB/km → −14.7 dB over 1 km<br>
• Scintillation (σ²ᵣ=1.73) → −6.2 dB<br>
• Pointing jitter (12 μrad) → −3.1 dB<br><br>
<strong>PSO response:</strong> 30 particles × 60 iterations → recovered <code>+14.3 dB</code> margin""",

        "jpta": """<strong>⚡ JPTA — Joint Phase-Time Array</strong><br><br>
<strong>Problem:</strong> Phase-flat beamformer at 28 GHz + 400 MHz BW → steering angle drifts ±0.69° → up to <strong>−8 dB</strong> array gain loss.<br><br>
<strong>JPTA solution (True-Time Delay):</strong><br>
Delay per element: <code>τₙ = n·d·sin(θ₀)/c</code><br>
Weight: <code>wₙ(f) = exp(jφₙ) × exp(j2πf·τₙ)</code><br>
→ Squint: <strong>0.69° → &lt;0.001°</strong>, RF chains: 16 → <strong>1</strong>""",

        "see": """<strong>🔒 SEE — Secrecy Energy Efficiency</strong><br><br>
• <code>Cs = C_main − C_eve = 2.34 bits/s/Hz</code><br>
• Eavesdropper SNR (18° offset): <code>−4.2 dB</code><br>
• <code>SEE = 2.69×10⁸ bits/Joule</code><br><br>
GAN-DRL optimization: SEE improved <strong>+58.3%</strong> over reactive baseline.""",

        "pso": """<strong>🌀 PSO Link Optimizer</strong><br><br>
<strong>4D search space:</strong> X/Y pointing (±50 km), Tx power (20–40 dBm), beam divergence (3–12 μrad)<br>
<strong>Convergence:</strong> 60 iterations, inertia w: 0.9→0.4 adaptive<br>
<strong>Runs:</strong> Every 1 second, independent of GA training cycle<br>
The FSO Gain KPI on Command Center = PSO's current global best fitness.""",

        "ga": """<strong>🧬 GA Neural Architecture Search — Champion/Challenger</strong><br><br>
<strong>Auto-trigger:</strong> When replay buffer hits 5,000 real samples<br>
<strong>Process:</strong><br>
1. Evaluate <em>champion</em> (current stable model) on holdout set<br>
2. GA searches architecture: hidden [32,64,128], layers [1,2,3], lr, dropout<br>
3. Train <em>challenger</em> model completely in isolation (stable model keeps serving inference)<br>
4. Compare: only deploy challenger if it beats champion RMSE<br>
5. Loser is discarded (champion retained or challenger promoted)""",

        "model": """<strong>🧠 Hybrid CNN-Transformer vs LSTM Baseline</strong><br><br>
<strong>LSTM:</strong> 2-layer deep LSTM + MLP head. Predicts y(t) — current-step lag. Used as comparison baseline only.<br>
<strong>Hybrid:</strong> 1D CNN extractor → Transformer encoder → regression head. Predicts y(t+1) — true future step.<br><br>
<strong>Online Adaptation:</strong> Last 25 inference steps trigger 5 fast-gradient SGD steps on a clone → real-time meta-learning adaptation.<br>
<strong>Result:</strong> Hybrid achieves ~97% accuracy vs LSTM ~77%. Champion/Challenger GA maintains this gap.""",

        "maml": """<strong>⚡ Online Meta-Learning Adaptation</strong><br><br>
At inference time (not training), for the last 25 steps of each prediction window:<br>
1. Deep copy of Hybrid model is made<br>
2. 5 SGD gradient steps applied against incoming real sequence<br>
3. Adapted clone makes the final prediction<br><br>
The "volatility spikes" in the Adaptation chart = online adaptation events. Higher adaptation gain = model is learning faster from local context.""",

        "slicing": """<strong>📶 6G Network Slicing — Active Student Mode</strong><br><br>
Resource Blocks dynamically allocated using **Active Online SAC** (Soft Actor-Critic):<br>
• <strong>Method:</strong> The agent learns live from demand transients, receiving a positive reward for satisfying QoS and a heavy penalty for URLLC violations.<br>
• <strong>Slices:</strong> eMBB, URLLC, mMTC/IoT, and Backhaul.<br>
• <strong>Study Progress:</strong> Current reward and policy loss are visible on the <em>AI Analytics</em> tab.<br><br>
In <em>Emergency mode</em>: The student aggressively re-evaluates policy to guarantee mission-critical latency (URLLC).""",
    }

    for regex, key in patterns:
        if regex.search(q):
            return responses[key]
    return responses["default"]


@router.post("")
async def chat(req: ChatRequest):
    """Main LLM endpoint — Gemini with live telemetry context, domain-expert fallback."""
    try:
        key_set = GEMINI_API_KEY and GEMINI_API_KEY != "PASTE_YOUR_GEMINI_KEY_HERE"
        if key_set:
            response = await call_gemini(req.message, req.metrics or {})
            return {"response": response, "source": "gemini"}
        else:
            await asyncio.sleep(0.6)
            return {"response": get_fallback_response(req.message), "source": "local"}

    except Exception as e:
        err_str = str(e)
        print(f"[LLM] Gemini call failed: {err_str[:200]}")

        is_rate = any(x in err_str for x in ["429", "RESOURCE_EXHAUSTED", "quota", "503", "overloaded"])
        is_key  = any(x in err_str for x in ["401", "403", "API_KEY", "invalid", "permission"])

        fb = get_fallback_response(req.message)

        if is_rate:
            prefix = "<span style='color:#d29922;font-size:11px;'>⚡ API quota reached — switching to local expert</span><br><br>"
        elif is_key:
            prefix = "<span style='color:#f85149;font-size:11px;'>🔑 API key issue — check your Gemini key in backend/api/llm.py</span><br><br>"
        else:
            prefix = "<span style='color:#64748b;font-size:11px;'>⚠️ Gemini temporarily unavailable — local expert responding</span><br><br>"

        return {"response": prefix + fb, "source": "local-fallback"}


@router.post("/set-key")
async def set_api_key(payload: dict):
    """Dynamically update the Gemini API key at runtime."""
    global GEMINI_API_KEY
    key = payload.get("key", "").strip()
    if not key:
        return {"success": False, "error": "Empty key provided"}
    GEMINI_API_KEY = key
    os.environ["GEMINI_API_KEY"] = key
    return {"success": True, "message": f"Gemini API key updated. Model: {GEMINI_MODEL}"}


@router.get("/status")
async def llm_status():
    """Check LLM configuration status."""
    configured = bool(GEMINI_API_KEY and GEMINI_API_KEY != "PASTE_YOUR_GEMINI_KEY_HERE")
    return {
        "gemini_configured": configured,
        "model": GEMINI_MODEL if configured else None,
        "mode": "gemini" if configured else "local-domain-expert"
    }

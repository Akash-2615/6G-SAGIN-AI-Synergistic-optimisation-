from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel
from models.pso_optimizer import PSOOptimizer
import numpy as np
import asyncio

router = APIRouter()


class PSOSettings(BaseModel):
    fog: float
    pe: float
    cn2: float
    particles: int

@router.post("/settings")
async def update_settings(req: PSOSettings):
    from global_state import state
    state.pso_current_fog = req.fog
    state.pso_current_cn2_idx = int(round((req.cn2 - 1) / 9 * 4))
    state.pso_particles = req.particles
    state.pso_pe = req.pe
    return {"status": "ok"}

class PSORequest(BaseModel):
    n_particles: int
    fog: float
    pointing_error: float
    cn2: float

from fastapi.responses import StreamingResponse

@router.post("/run")
async def run_pso(req: PSORequest):
    import json
    async def event_generator():
        optimizer = PSOOptimizer(req.n_particles)
        cn2_idx = int(round((req.cn2 - 1) / 9 * 4))
        from global_state import state
        
        # 🚀 Instant initial yield (NDJSON Format)
        res = optimizer.step(req.fog, cn2_idx, n_sats=state.n_sats)
        yield json.dumps(res) + "\n"
        
        for _ in range(59):
            await asyncio.sleep(0.06)
            res = optimizer.step(req.fog, cn2_idx, n_sats=state.n_sats)
            
            # ── Sync manual results to global telemetry ───────────────
            raw_margin   = float(res["gbest_fit"])
            raw_baseline = float(res.get("baseline", 20.0))
            
            if raw_margin > getattr(state, 'fso_margin', 0.0):
                state.fso_margin = round(raw_margin, 2)
                state.fso_gain   = round(max(0, raw_margin - raw_baseline), 2)
                state.pso_last_baseline = round(raw_baseline, 2)
                
            saved_power_db = 30.0 - res.get("gbest_tx", 30.0)
            state.see = 50.0 + max(0.0, saved_power_db * 2.5)
            yield json.dumps(res) + "\n"
            
    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

@router.get("/weather")
async def get_weather():
    from models.pso_optimizer import link_margin_complex, PSOOptimizer
    conds = ['Clear','Haze','Light Fog','Mod. Fog','Heavy Fog','Light Rain']
    
    # Mathematical FOG db/km degradation factors correlating to real-world physics
    fog_dbkms = [0.1, 1.5, 4.0, 8.0, 15.0, 5.0]
    
    base = []
    pso_res = []
    api_res = []
    
    for fog in fog_dbkms:
        # Base: 10m misalignment, 30 dBm initial power, wide 12 urad sweeping beam, moderate Cn2 turbulence (2)
        base_mrgn = link_margin_complex(0.01, 0.01, 30.0, 12.0, fog, 2)
        base.append(round(base_mrgn, 2))
        
        # API: Heuristic standard alignment offset
        api_res.append(round(link_margin_complex(0.003, 0.003, 31.0, 12.0, fog, 2), 2))
        
        # PSO: Quick structural miniature AI optimization natively evaluating the weather 
        # Spawn closer to optimal center mechanically to prevent massive UI Y-axis blowouts prior to convergence
        opt = PSOOptimizer(n_particles=20, start_spread=2)
        for _ in range(60): opt.step(fog, 2)
        pso_res.append(round(opt.gbest_fit, 2))
        
    return {
        "conditions": conds,
        "base": base,
        "api": api_res,
        "pso": pso_res
    }

@router.get("/live-state")
async def get_pso_live_state():
    """Returns the current live swarm state from the background PSO loop.
    Frontend polls this every ~800ms to update 3D visualization and charts."""
    from global_state import state
    import time as _t

    counter    = getattr(state, 'pso_loop_counter', 0)
    CYCLE_STEPS = 60
    
    # ── Dynamic Timer Calculation ───────────────────────────────────────
    # We use the empirically measured duration of the previous cycle 
    # to accurately predict the time remaining for the current cycle, 
    # automatically adjusting for slow hardware or complex environments.
    last_dur    = getattr(state, 'pso_last_cycle_duration_s', 120.0)
    cycle_s     = last_dur
    
    start_t     = getattr(state, 'pso_cycle_start_time', _t.time())
    elapsed     = round(_t.time() - start_t, 1)
    sec_remain  = max(0.0, round(cycle_s - elapsed, 1))

    return {
        # Convergence data
        "gbest_history":  getattr(state, 'pso_gbest_history', []),
        "mean_history":   getattr(state, 'pso_mean_history', []),
        "baseline":       getattr(state, 'pso_last_baseline', 20.0),
        "gbest_now":      getattr(state, 'fso_margin', 35.0),
        "fso_margin":     getattr(state, 'fso_margin', 35.0),
        "fso_gain":       getattr(state, 'fso_gain', 15.0),
        # Swarm particle state for 3D
        "particles_x":   getattr(state, 'pso_swarm_x', []),
        "particles_y":   getattr(state, 'pso_swarm_y', []),
        "fits":          getattr(state, 'pso_swarm_fits', []),
        "gbest_x":       getattr(state, 'pso_gbest_x', 0.0),
        "gbest_y":       getattr(state, 'pso_gbest_y', 0.0),
        # Cycle telemetry
        "loop_counter":       counter,
        "cycle_steps":        CYCLE_STEPS,
        "cycle_seconds":      cycle_s,
        "seconds_remaining":  sec_remain,
        "elapsed_this_cycle": elapsed,
        "bg_running":         getattr(state, 'pso_bg_running', False),
        "last_cycle_duration_s": last_dur,
        "last_run_duration_s":   getattr(state, 'pso_last_run_duration_s', 3.6),
        # Conditions
        "fog":              getattr(state, 'pso_current_fog', 1.5),
        "cn2_idx":          getattr(state, 'pso_current_cn2_idx', 1),
        "pe":               getattr(state, 'pso_pe', 5.0),
        "particles":        getattr(state, 'pso_particles', 40),
        "condition_label":  getattr(state, 'pso_condition_label', 'Clear Sky'),
    }


from fastapi import APIRouter
from pydantic import BaseModel
import numpy as np
import time

router = APIRouter()

class SlicingRequest(BaseModel):
    state: str
    bandwidth: float

from models.sac_slicer import SACSlicerEdge
from global_state import state as global_state

sac_agent = SACSlicerEdge()

@router.get("/live")
async def get_live_autonomous_slicing():
    """
    Fully autonomous endpoint. Reads the real-time background Traffic Predictor demand
    and computes both the SAC Network Slicing and the JPTA dynamic physics.
    """
    # 1. Fetch live load from global simulated environment
    dynamic_demand = getattr(global_state, 'current_demand', 50.0)
    # Add minor high-frequency jitter for neural visualization
    dynamic_demand += np.random.normal(0, 0.5) 


    # 2. Query Soft Actor-Critic Inference
    sac_output = sac_agent.get_allocation(dynamic_demand, n_beams=8)
    
    # Sync accuracy to global state for systemic monitoring (Tab 6 etc.)
    global_state.rl_accuracy = sac_output.get("accuracy", 95.0)

    # 3. Autonomous JPTA Physics (Replaces the UI Frequency/Angle sliders)
    import time
    t = time.time()
    # Carrier frequency also slightly drifts based on load (simulating thermal oscillator shift)
    fc = 100.0 + (dynamic_demand / 200.0) 
    bw = 2.0
    freqs = np.linspace(fc - bw/2, fc + bw/2, 64)
    
    # Simulate a satellite zenith pass: angle moves from -30 to +30 degrees
    angle_deg = 30 * np.sin(t * 0.2) 
    
    phase_angles = []
    for f in freqs:
        sin_t = np.sin(angle_deg * np.pi / 180)
        eff = fc / f * sin_t
        eff = max(-1, min(1, eff))
        phase_angles.append(float(np.arcsin(eff) * 180 / np.pi))
        
    # The intelligent JPTA true-time delay actively fights the phase squint
    jpta_angles = [float(angle_deg + np.random.normal(0, 0.01)) for _ in freqs]
    
    ph_cap = []
    for a in phase_angles:
        squint = abs(a - angle_deg)
        cap = np.log2(1 + max(0, 100 * np.cos(squint * np.pi / 180)**2))
        ph_cap.append(float(cap))
        
    jt_cap = [float(np.log2(1 + 100) + np.random.normal(0, 0.1)) for _ in freqs]

    return {
        "demand": float(dynamic_demand),
        "allocation": sac_output.get("total_allocation", 0.0),
        "accuracy": sac_output.get("accuracy", 0.0),
        "slicing": sac_output,
        "jpta": {
            "freqs": freqs.tolist(),
            "phase_angles": phase_angles,
            "jpta_angles": jpta_angles,
            "ph_cap": ph_cap,
            "jt_cap": jt_cap,
            "angle_deg": float(angle_deg)
        }
    }

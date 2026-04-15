from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from global_state import state

router = APIRouter()

class SimulationSettings(BaseModel):
    noise: float = None
    burstiness: float = None
    mobility: float = None
    volatility: float = None
    maml_gain: float = None
    mutation: float = None
    crossover: float = None
    entropy: float = None

@router.post("/settings")
async def update_settings(settings: SimulationSettings):
    try:
        if settings.noise is not None: state.sim_noise_level = settings.noise
        if settings.burstiness is not None: state.sim_burstiness = settings.burstiness
        if settings.mobility is not None: state.sim_mobility = settings.mobility
        if settings.volatility is not None: state.sim_pso_volatility = settings.volatility
        if settings.maml_gain is not None: state.sim_maml_adapt_gain = settings.maml_gain
        if settings.mutation is not None: state.sim_ga_mutation = settings.mutation
        if settings.crossover is not None: state.sim_ga_crossover = settings.crossover
        if settings.entropy is not None: state.sim_sac_entropy = settings.entropy
        
        return {"status": "success", "message": "Simulation parameters updated live."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

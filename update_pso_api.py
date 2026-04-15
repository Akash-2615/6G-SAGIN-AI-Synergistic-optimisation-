import re

with open('backend/api/pso.py', 'r') as f:
    content = f.read()

settings_endpoint = """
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
"""

if "/settings" not in content:
    content = content.replace('class PSORequest(BaseModel):', settings_endpoint + '\nclass PSORequest(BaseModel):')
    with open('backend/api/pso.py', 'w') as f:
        f.write(content)

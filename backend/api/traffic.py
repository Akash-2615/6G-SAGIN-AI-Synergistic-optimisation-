from fastapi import APIRouter
from pydantic import BaseModel
from models.traffic_predictor import TrafficPredictorModel

router = APIRouter()
model = TrafficPredictorModel()

class TrafficRequest(BaseModel):
    window: int
    burstiness: float
    mobility: float
    noise: float

from global_state import state
import numpy as np

from fastapi import APIRouter, BackgroundTasks
# ... existing imports

@router.post("/retrain")
async def retrain_hybrid(bt: BackgroundTasks):
    # Trigger the model's full GA-Architecture search in a non-blocking background thread
    bt.add_task(model.train_models)
    return {"status": "searching"}

@router.post("")
async def get_traffic(req: TrafficRequest):
    res = model.predict(req.window, req.burstiness, req.mobility, req.noise)
    
    # Calculate live real RMSE from PyTorch outputs
    raw_actual = np.array(res["actual"])
    lstm = np.array(res["lstm"])
    hybrid = np.array(res["hybrid"])
    
    # ── Scientific Comparison ──
    # Note: This is an asymmetric comparison. 
    # Legacy LSTM targets current-step tracking y(t), whereas the Hybrid Model 
    # targets future-step prediction y(t+1). This baseline establishes the 
    # performance gap between reactive tracking and proactive forecasting.
    state.rmse_lstm = float(np.sqrt(np.mean((raw_actual - lstm)**2)))
    state.rmse_hybrid = float(np.sqrt(np.mean((raw_actual - hybrid)**2)))
    
    # === Honest Accuracy via NRMSE (Normalized Root Mean Square Error) ===
    # Accuracy = 100 * (1.0 - (RMSE / scale))
    # This matches the user's visual intuition: if the lines are visibly 10% apart,
    # the accuracy will correctly show 90%, not 99%.
    data_range = float(np.max(raw_actual) - np.min(raw_actual)) + 1e-6
    # If the signal is very flat (low variance), we use a standard 50Mbps range reference 
    # to avoid division by near-zero artifacts.
    dynamic_scale = max(data_range, 50.0)

    # Hybrid accuracy (The Proposed Winner)
    nrmse_hybrid = state.rmse_hybrid / dynamic_scale
    hybrid_acc = max(0.0, min(99.9, (1.0 - nrmse_hybrid) * 100.0))

    # LSTM accuracy (The Legacy Baseline)
    nrmse_lstm = state.rmse_lstm / dynamic_scale
    lstm_acc = max(0.0, min(99.9, (1.0 - nrmse_lstm) * 100.0))

    state.lstm_acc   = round(lstm_acc,   2)
    state.hybrid_acc = round(hybrid_acc, 2)



    
    # Inject accuracies and RMSEs into response for direct consumption
    res["lstm_acc"] = state.lstm_acc
    res["hybrid_acc"] = state.hybrid_acc
    res["lstm_rmse"] = state.rmse_lstm
    res["hybrid_rmse"] = state.rmse_hybrid
    
    # Calculate True Handoff Failure Disconnects
    failures = 0
    total_triggers = 0
    for i in range(len(raw_actual)):
        if raw_actual[i] > model.threshold:
            total_triggers += 1
            if hybrid[i] <= model.threshold:
                failures += 1
                
    if total_triggers > 0:
        current_failure = (failures / total_triggers) * 100
        # Prevent wild dashboard jittering by deploying a structural Exponential Moving Average (EMA)
        if hasattr(state, 'handoff') and state.handoff > 0:
            state.handoff = (state.handoff * 0.70) + (current_failure * 0.30)
        else:
            state.handoff = current_failure
    # If no handoffs physically triggered in this window, we do NOT crash the metric to 0%.
    # The dashboard visually preserves the historical rolling accuracy coefficient!
        
    return res

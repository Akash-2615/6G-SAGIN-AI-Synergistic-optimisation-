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
    
    # ── Detailed Model Evaluation Metrics ──
    mae_lstm = float(np.mean(np.abs(raw_actual - lstm)))
    mae_hybrid = float(np.mean(np.abs(raw_actual - hybrid)))
    
    ss_tot = np.sum((raw_actual - np.mean(raw_actual))**2)
    r2_lstm = float(1 - (np.sum((raw_actual - lstm)**2) / ss_tot)) if ss_tot != 0 else 0.0
    r2_hybrid = float(1 - (np.sum((raw_actual - hybrid)**2) / ss_tot)) if ss_tot != 0 else 0.0

    # Classification Metrics via Spike Detection (85th percentile threshold)
    spike_thresh = np.percentile(raw_actual, 85)
    act_spikes = (raw_actual > spike_thresh)
    lstm_spikes = (lstm > spike_thresh)
    hybrid_spikes = (hybrid > spike_thresh)

    def calc_clf(act, pred):
        tp = np.sum(act & pred)
        fp = np.sum((~act) & pred)
        fn = np.sum(act & (~pred))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        return float(precision), float(recall), float(f1)
        
    prec_lstm, rec_lstm, f1_lstm = calc_clf(act_spikes, lstm_spikes)
    prec_hyb, rec_hyb, f1_hyb = calc_clf(act_spikes, hybrid_spikes)

    res["metrics"] = {
        "lstm": {"mse": float(state.rmse_lstm**2), "mae": mae_lstm, "r2": r2_lstm, "prec": prec_lstm, "rec": rec_lstm, "f1": f1_lstm},
        "hybrid": {"mse": float(state.rmse_hybrid**2), "mae": mae_hybrid, "r2": r2_hybrid, "prec": prec_hyb, "rec": rec_hyb, "f1": f1_hyb}
    }
    
    print(f"\n[Traffic Predictor Matrix]")
    print(f"  ├─ Hybrid CNN-Transformer → Acc: {state.hybrid_acc}% | MSE: {float(state.rmse_hybrid**2):.4f} | R²: {r2_hybrid:.4f} | F1: {f1_hyb:.4f} | Prec: {prec_hyb:.2%} | Rec: {rec_hyb:.2%}")
    print(f"  └─ Legacy LSTM Baseline   → Acc: {state.lstm_acc}% | MSE: {float(state.rmse_lstm**2):.4f} | R²: {r2_lstm:.4f} | F1: {f1_lstm:.4f} | Prec: {prec_lstm:.2%} | Rec: {rec_lstm:.2%}\n")
    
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

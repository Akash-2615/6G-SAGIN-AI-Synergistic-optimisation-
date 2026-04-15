import numpy as np

def generate_traffic_data(N: int, burstiness: float, mobility: float, noise_level: float):
    """Generates synthetic 6G network traffic including diurnal rhythms and unpredictable burst cycles."""
    t = np.arange(N)
    hour = (t / N) * 24
    
    # Diurnal pattern (baseline traffic following 24h peaks)
    diurnal = 30 * np.exp(-0.5 * ((hour - 9) / 1.5)**2) + 50 * np.exp(-0.5 * ((hour - 20) / 2)**2) + 10
    
    # Burst traffic (unpredictable spikes simulating large data transfers)
    burst = np.zeros(N)
    n_bursts = int(round(N * burstiness * 0.15))
    for _ in range(n_bursts):
        bt = np.random.randint(0, N)
        bd = 5 + np.random.randint(0, 20)
        ba = 10 + np.random.rand() * 30 * burstiness
        for k in range(bt, min(bt + bd, N)):
            burst[k] += ba * np.exp(-(k - bt) / (bd / 3))
            
    # Gaussian noise (simulating measurement errors and Doppler effects)
    noise = np.random.normal(0, 2 + noise_level * 8, N)
    
    # Combined final simulated load
    actual = np.clip(diurnal + burst + noise, 5, 100)
    
    # 5th Feature: Momentum Gradient (velocity of traffic change per step)
    gradient = np.gradient(actual)
    
    # Empirically-inspired synthetic Beamforming Physics parameters (Requested from Dataset)
    interference = np.random.normal(-75, 10 + noise_level * 15, N)
    latency = np.clip(1 + np.abs(np.random.normal(0, 3 + (burst * 0.05), N)), 1, 50)
    mobility_raw = np.clip(np.random.normal(mobility * 2.5, 0.5, N), 0, 10)
    beam_gain = np.clip(np.random.normal(18, 5, N) - (noise_level * 5), 0, 30)
    
    # 5 Additional Highly Correlated 6G Features (Expanded Tensor Space)
    obstacle = np.clip(np.random.normal(0.5, 0.2, N), 0.1, 1.0)
    transmit_power = np.clip(35 + (noise_level * 10) + np.random.normal(0, 2, N), 20, 50)
    snr_improvement = np.clip(beam_gain - (noise_level * 3) + np.random.normal(0, 1.5, N), 0, 25)
    energy_consumption = np.clip((actual / 10.0) + (transmit_power / 10.0) + np.random.normal(0, 0.5, N), 1.0, 15.0)
    beam_training_time = np.clip(10 + (mobility * 15) + np.random.normal(0, 3, N), 5, 50)
    
    return {
        "t": t.tolist(),
        "actual": actual.tolist(),
        "diurnal": diurnal.tolist(),
        "burst": burst.tolist(),
        "noise": noise.tolist(),
        "gradient": gradient.tolist(),
        "interference": interference.tolist(),
        "latency": latency.tolist(),
        "mobility": mobility_raw.tolist(),
        "gain": beam_gain.tolist(),
        "obstacle": obstacle.tolist(),
        "power": transmit_power.tolist(),
        "snr": snr_improvement.tolist(),
        "energy": energy_consumption.tolist(),
        "training_time": beam_training_time.tolist()
    }

def generate_satellite_data(N_sats=6):
    """Generates pseudo-random characteristics for the LEO satellite constellation."""
    sats = []
    for i in range(N_sats):
        # Generate algorithmic standard IDs dynamically (LEO-1A, LEO-2C...)
        name = f"LEO-{i//3 + 1}{chr(65 + (i % 3))}"
        # Dynamically trigger natural handoff windows at mathematical borders
        status = "Handoff" if np.random.rand() > 0.85 else "Nominal"
        
        sats.append({
            "name": name,
            "elevation": round(15 + np.random.rand() * 60, 1),
            "doppler": round((np.random.rand() - 0.5) * 200, 1),
            "snr": round(18 + np.random.rand() * 14, 1),
            "status": status
        })
    return sats

import threading
from collections import deque
import os
import json
import time

class AppState:
    _instance = None
    
    # How many real-simulation feature rows to accumulate before auto-retrain fires
    REPLAY_BUFFER_CAPACITY = 25000 

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AppState, cls).__new__(cls)
            # Initialize all values exactly once
            cls._instance.lock = threading.Lock()
            cls._instance.rmse_gru = 1.0
            cls._instance.rmse_lstm = 1.0
            cls._instance.rmse_hybrid = 1.0
            cls._instance.adaptation_gain = 0.0
            cls._instance.lstm_acc = 0.0
            cls._instance.hybrid_acc = 0.0
            cls._instance.ga_gen = 5
            cls._instance.fso_gain = 15.0
            cls._instance.fso_margin = 35.0
            cls._instance.see = 62.5
            cls._instance.handoff = 2.5
            cls._instance.n_sats = 24
            cls._instance.ga_fitness_history = []
            cls._instance.meta_loss_history = []
            cls._instance.rl_reward_history = []
            cls._instance.rl_loss_history = []
            cls._instance.current_rl_reward = 0.0
            cls._instance.is_training = False
            cls._instance.training_step = "Idle"
            cls._instance.training_progress = 0
            cls._instance.stable_arch = {"hidden": 128, "layers": 3, "lr": 0.0012, "dropout": 0.20}
            cls._instance.proposed_arch = {"hidden": 256, "layers": 4, "lr": 0.0008, "dropout": 0.15}
            cls._instance.replay_buffer = [] 
            cls._instance.auto_retrain_pending = False
            cls._instance.pso_loop_counter = 0
            cls._instance.pso_cycle_seconds = 60
            cls._instance.pso_current_fog = 1.5
            cls._instance.pso_current_cn2_idx = 1
            cls._instance.pso_condition_label = "Clear Sky"
            cls._instance.pso_swarm_x = []
            cls._instance.pso_swarm_y = []
            cls._instance.pso_swarm_fits = []
            cls._instance.pso_gbest_history = []
            cls._instance.pso_mean_history = []
            cls._instance.pso_last_baseline = 20.0
            cls._instance.pso_bg_running = False
            cls._instance.pso_gbest_x = 0.0
            cls._instance.pso_gbest_y = 0.0
            cls._instance.pso_cycle_start_time = time.time()
            cls._instance.pso_last_cycle_duration_s = 60.0
            cls._instance.pso_last_run_duration_s = 3.6
            
            # ── Simulation Control Parameters ────────────────────────────
            cls._instance.sim_noise_level = 0.3
            cls._instance.sim_burstiness = 0.6
            cls._instance.sim_mobility = 0.5
            cls._instance.sim_pso_volatility = 0.7
            cls._instance.sim_maml_adapt_gain = 0.11
            cls._instance.sim_ga_mutation = 0.02
            cls._instance.sim_ga_crossover = 0.7
            cls._instance.sim_sac_entropy = 0.7
            cls._instance.rl_reward_history = []     # Live RL "Student" reward tracking
            cls._instance.rl_loss_history = []
            cls._instance.current_rl_reward = 0.0
            cls._instance.current_demand = 50.0      # Current global traffic demand (Mbps)

            # ── External Persistence Layout ──────────────────────────────
            # We move weights to a system-level hidden folder to prevent 
            # VS Code Live Server from detecting file changes and reloading the UI.
            cls._instance.weights_dir = "/Users/akash/.gemini/antigravity/6g_sagin_state"
            if not os.path.exists(cls._instance.weights_dir):
                os.makedirs(cls._instance.weights_dir, exist_ok=True)
            cls._instance.history_file = os.path.join(cls._instance.weights_dir, "history_cache.json")

        return cls._instance

    def save_histories(self):
        """Secure the transient histories to disk for reload persistence."""
        data = {
            "ga_fitness_history": self.ga_fitness_history,
            "pso_gbest_history": self.pso_gbest_history,
            "pso_mean_history": self.pso_mean_history,
            "rl_reward_history": self.rl_reward_history,
            "rl_loss_history": self.rl_loss_history,
            "fso_margin": self.fso_margin,
            "ga_gen": self.ga_gen
        }
        try:
            with open(self.history_file, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            print(f"[Persistence] History save failed: {e}")

    def load_histories(self):
        """Restore the digital twin's memory from the last session."""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r') as f:
                    data = json.load(f)
                self.ga_fitness_history = data.get("ga_fitness_history", [])
                self.pso_gbest_history = data.get("pso_gbest_history", [])
                self.pso_mean_history = data.get("pso_mean_history", [])
                self.rl_reward_history = data.get("rl_reward_history", [])
                self.rl_loss_history = data.get("rl_loss_history", [])
                self.fso_margin = data.get("fso_margin", 35.0)
                self.ga_gen = data.get("ga_gen", 5)
                print(f"[Persistence] Digital Twin memory restored from {self.history_file}")
            except Exception as e:
                print(f"[Persistence] History restoration failed: {e}")

state = AppState()


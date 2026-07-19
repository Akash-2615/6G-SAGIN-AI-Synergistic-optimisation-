# 🛰️ 6G SAGIN AI Command Center: Digital Twin

This project implements a high-fidelity, real-time Digital Twin for a **6G Space-Air-Ground Integrated Network (SAGIN)**. The system pairs advanced multi-modal AI models—including Genetic Architecture Search, PSO Link Optimization, SAC Network Slicing, and CNN-Transformer spatial-temporal forecasting—to solve non-linear time-varying communication challenges in next-generation satellite-terrestrial networks.

This is a true "Zero-Touch" autonomous network architecture that dynamically self-heals, self-routes, and self-optimizes in real time.

![6G SAGIN Digital Twin Architecture](frontend/assets/6g-sagin-digital-twin-architecture.png)

---

## 🚀 The Core AI Engine: Zero-Touch Automation Flow

The true power of this Digital Twin lies in how the different AI agents collaborate seamlessly to maintain signal integrity despite orbital, atmospheric, and terrestrial chaos.

### 1. Spatio-Temporal Traffic Predictor (The "Map")
- **Role:** Forecasts extreme traffic spikes across 6G terrestrial sectors before they happen.
- **Architecture:** Hybrid CNN-Transformer. A 1D Convolutional network extracts spatial features across nodes, which is then fed into a Multi-Head Self-Attention Transformer block to decode temporal relationships without facing typical LSTM "phase lag."
- **Meta-Learning (MAML):** In production inference, the model continuously executes a fast-adaptation loop (Model-Agnostic Meta-Learning). It takes 5 micro-gradient steps against incoming sequential data on the fly to aggressively lock in >96% accuracy during rapid user mobility shifts.

### 2. JPTA Beam Scheduling (The "Rough Aim")
- **Role:** Translates software predictions into hardware phase-shifts.
- **How it works:** Once the Traffic Predictor identifies an impending localized load spike, the Joint Phase-Time Array (JPTA) electronically calculates the required True-Time Delay (TTD) vectors. It determines exactly how to physically point and shape the radio frequency (RF) beams at the antenna level to eliminate beam squinting across massive 100–400 MHz 6G bandwidths.

### 3. PSO Link Optimizer (The "Fine Focus")
- **Role:** Physical layer linkage alignment optimization through dynamic atmospheric noise.
- **How it works:** Space channels are highly erratic due to atmospheric fading, weather (fog attenuation), and orbital drift. The JPTA passes its "perfect mathematical angle" to the Particle Swarm Optimizer (PSO). 
- **The Swarm:** 40 independent swarm particles initialize around the JPTA's target angle. They violently explore the 4D parameter space (X/Y Pointing, Tx Power, Divergence Angle) in real-time, executing micro-adjustments to maximize the actual Free Space Optics (FSO) Link Margin (Signal-to-Noise Ratio). 

### 4. SAC RL Network Slicer (The "Manager")
- **Role:** Deterministic 6G slice allocation.
- **How it works:** Utilizing Soft Actor-Critic (SAC) reinforcement learning running continuously in the background, the framework dynamically reallocates physical Resource Blocks (eMBB, URLLC, IoT, Backhaul). It receives severe negative rewards for priority latency puncturing, ensuring that mission-critical flows never experience buffering during handoff events.

### 5. Genetic Algorithm: Neural Architecture Evolution (The "Supervisor")
- **Role:** Discovers the optimal physical structure (Hyperparameters) for the AI models.
- **Champion/Challenger Model:** The simulation streams live structural physics into a massive Experience Replay Buffer. Once filled with real-world samples, an automatic meta-evolution triggers. The GA evaluates massive populations of neural architectures (hidden dims, dropout, learning rate, layers), performs crossover/mutation, and quietly trains a "Challenger" model. If the Challenger beats the live "Champion" RMSE, it is hot-swapped into the production pipeline instantly.

### 6. Space-Ops LLM
- **Role:** Generative AI operational bridge.
- **How it works:** A live Gemini 1.5 AI agent that acts as your co-pilot. It ingests the exact, live multidimensional mathematical state of the digital twin at the millisecond you query it, yielding hyper-contextualized advice, root cause analysis on Link Failures, and strategic slice adjustments.

---

## 🛠 Technology Stack

### Backend Engine
- **Framework:** `FastAPI` + `Uvicorn` for high-throughput, non-blocking asynchronous REST & NDJSON streaming.
- **Machine Learning Layer:** Native `PyTorch` (`torch`, `torch.nn`). All AI (Transformers, GANs, RL) happens directly on-tensor.
- **Physics Core:** `Numpy` and `Scipy` for continuous mathematical simulation and environment bootstrapping operations.
- **Communication:** Python `websockets` driving continuous real-time multi-dimensional arrays to visualization layers.

### Frontend Interface
- **Core:** Vanilla `HTML5`, `CSS3` (Native Custom Properties, Flexbox, CSS Keyframes), and Vanilla `ES6 JavaScript`. Strictly avoids large frameworks (React/Angular) to keep real-time DOM update latency < 5ms.
- **Visualizations:** `Plotly.js` (running entirely in WebGL context) enabling full 60FPS fluid execution of massive multi-dimensional matrix scatter plotting and 3D geospatial point rendering.
- **Style:** Extreme high-fidelity holographic aesthetic featuring dynamic particle node meshes, synchronous physics rendering, and dynamic DOM metric injections.

---

## ⚡ Quick Start: How to Run the Digital Twin

Setup your environment to safely execute heavy computational machine-learning algorithms:

### 1. Requirements

Ensure you have Python 3.9+ installed.

```bash
# Clone the repo
git clone https://github.com/Akash-2615/6G-SAGIN-AI-Synergistic-optimisation-.git
cd 6G-SAGIN-AI-Synergistic-optimisation-/backend

# Install the deep learning and web dependencies
pip install -r requirements.txt
```

### 2. Configure the LLM Access

To utilize the Space-Ops conversational copilot, you must configure a local `.env` file to securely load the Gemini API key.

Create a `.env` file in the root folder (`6G-SAGIN-AI-Synergistic-optimisation-/.env`) and add:
```env
GEMINI_API_KEY=your_apiKey_here
```

### 3. Boot the API & Simulation Engine

Start the Python FastAPI server. It is built to serve asynchronous endpoints and simultaneously fire a continuous Event Loop for the multi-feature physics simulator.

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
> **Note:** On first boot, the system requires ~50-80 seconds to synthetically bootstrap a baseline 25,000-load dataset and complete an initial 5-Generation Genetic Search. Subsequent boots take `< 2 seconds`.

### 4. Launch the Visual Interface

Because the frontend is pure HTML/JS, it requires NO compilation. 

Navigate your terminal to the root directory and serve the `frontend/` folder:

```bash
python3 -m http.server 5501
```
Open your browser to: `http://localhost:5501/frontend/index.html`

*(Alternatively, use the VS Code Live Server extension).*

---

## 📊 Dashboard Modules (Tabs)

1. **Command Center:** Global overhead tracking panel. Evaluates PyTorch output RMSE variances, and physical satellite constellation orbital tracks across polar/sun-sync buckets.
2. **Traffic Predictor:** Time-series plotting visualizing the aggressive real-time delta between True Base Load, Legacy LSTM Prediction, and the proactive Proposed Hybrid Model.
3. **PSO Link Optimizer:** Real-time 3D projection engine displaying generic node swarms searching for FSO line-of-sight across atmospheric turbulence and dynamic fog.
4. **JPTA & Slicing:** Core logic panel. Configures frequency matrices, manipulates bandwidth scaling, and traces SAC RL active policies for URLLC/eMBB allocation.
5. **Space-Ops LLM:** Conversational AI analyzing active telemetry and orchestrating the command plane.
6. **AI Analytics:** The "Brain" monitor. Exposes MAML Online Adaptation curves, the Live Experience Buffer array fill status, and live Gen-to-Gen architecture performance tracking.
7. **Architecture (Digital Twin):** High-fidelity Command Center schematic displaying the fully interactive network overlay mapped intelligently across Data Ingest, AI Core, and Deployment stages.

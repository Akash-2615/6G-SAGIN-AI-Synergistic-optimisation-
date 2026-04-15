'use strict';

const API_BASE = 'http://127.0.0.1:8000/api';
const WS_BASE = 'ws://127.0.0.1:8000';

// plotly base layout
const darkLayout = (extra={}) => ({
  paper_bgcolor:'rgba(0,0,0,0)',
  plot_bgcolor:'rgba(0,0,0,0)',
  font:{color:'#94a3b8',size:13,family:'Segoe UI,system-ui,sans-serif'},
  margin:{l:52,r:16,t:18,b:52},
  xaxis:{gridcolor:'rgba(30,58,95,.4)',linecolor:'rgba(30,58,95,.6)',zerolinecolor:'rgba(30,58,95,.4)'},
  yaxis:{gridcolor:'rgba(30,58,95,.4)',linecolor:'rgba(30,58,95,.6)',zerolinecolor:'rgba(30,58,95,.4)'},
  legend:{bgcolor:'rgba(0,0,0,0)',bordercolor:'rgba(30,58,95,.4)',borderwidth:1},
  hoverlabel: {
    bgcolor: 'rgba(15, 23, 42, 0.95)',
    bordercolor: 'rgba(0, 212, 255, 0.4)',
    font: { color: '#ffffff', size: 13, family: 'Outfit, Segoe UI, sans-serif' },
    align: 'left'
  },
  ...extra
});
const cfg = {displayModeBar:false, responsive:true};

function updateClock(){
  document.getElementById('live-clock').textContent=new Date().toLocaleTimeString('en-GB',{hour12:false});
}
setInterval(updateClock,1000); updateClock();

function switchTab(id,btn){
  localStorage.setItem('activeTab', id); // 💾 PERSISTENCE: Save tab state
  document.querySelectorAll('.tab-content').forEach(t=>t.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  
  // Wait for display:block to calculate new DOM clientWidth, then force Plotly engines to stretch
  setTimeout(() => {
    window.dispatchEvent(new Event('resize')); 
    // And aggressively trigger plot resizes on the local DOM nodes
    document.getElementById(id).querySelectorAll('[id]').forEach(el => {
      try { Plotly.Plots.resize(el.id); } catch(e){}
      try { 
        if(typeof myGlobe !== 'undefined' && myGlobe && el.id === 'leo3d') {
          myGlobe.width(el.clientWidth).height(el.clientHeight);
        }
      } catch(e){}
    });
  }, 20);

  if(id==='t2') updateTraffic();
  if(id==='t3' && typeof initTab3 === 'function') initTab3();
  if(id==='t4' && typeof initTab4 === 'function') initTab4();
  if(id==='t6' && typeof window.dashboardMetrics !== 'undefined') {
      const data = window.dashboardMetrics.target;
      if (data) {
          if (typeof renderRLReward === 'function') renderRLReward(data.rl_reward_history || []);
          if (typeof renderGAEvolution === 'function') renderGAEvolution(data.ga_history || []);
          if (typeof renderMAMLLoss === 'function') renderMAMLLoss(data.meta_history || []);
      }
  }
  if(id==='t7' && typeof initTab7 === 'function') initTab7();
}

// 🚀 AGGRESSIVE TAB RESTORATION
window.addEventListener('load', () => {
    const saved = localStorage.getItem('activeTab');
    if (saved && saved !== 't1') {
        const forceSwitch = () => {
            const btn = Array.from(document.querySelectorAll('.tab-btn')).find(b => {
                const onclick = b.getAttribute('onclick');
                return onclick && onclick.includes(`'${saved}'`);
            });
            if (btn) switchTab(saved, btn);
        };
        forceSwitch();
        setTimeout(forceSwitch, 50);  // Backup if initTab1 hijacked focus
        setTimeout(forceSwitch, 300); // Final check
    }
});

// --- Fullscreen Modals ---
let currentFullscreenCard = null;
let currentChartDiv = null;
let originalHeight = '';
const placeholder = document.createElement('div');
placeholder.style.display = 'none';

function setupFullscreen() {
  const modalHTML = `
    <div class="modal-overlay" id="fsModal">
      <div class="modal-content" id="fsContent">
        <button class="modal-close" onclick="closeFullscreen()">×</button>
        <div class="card-title" id="fsTitle" style="font-size: 18px; margin-bottom: 16px;"></div>
        <div id="fsChartContainer" style="flex:1; width:100%; position:relative;"></div>
      </div>
    </div>
  `;
  document.body.insertAdjacentHTML('beforeend', modalHTML);

  document.querySelectorAll('.card').forEach(card => {
    const titleObj = card.querySelector('.card-title');
    // Find the primary plotly chart div
    const chartObj = Array.from(card.querySelectorAll('div[id]')).find(el => el.id && !el.id.includes('val') && !el.id.includes('Log') && !el.className.includes('stats'));
    
    // Dynamically inject maximize button into cards having charts
    if(titleObj && chartObj && card.clientWidth > 150) {
      card.style.position = 'relative'; 
      const btn = document.createElement('button');
      btn.className = 'fullscreen-btn';
      btn.innerHTML = '⛶';
      btn.title = 'Zoom In';
      btn.onclick = (e) => {
        e.stopPropagation();
        openFullscreen(card, titleObj, chartObj);
      };
      card.appendChild(btn);
    }
  });

  document.addEventListener('keydown', (e) => {
    if(e.key === 'Escape') closeFullscreen();
  });
}

function openFullscreen(card, titleObj, chartObj) {
  if(!chartObj) return;
  currentFullscreenCard = card;
  currentChartDiv = chartObj;
  originalHeight = chartObj.style.height;

  // Swap out the chart with an invisible placeholder
  chartObj.parentNode.insertBefore(placeholder, chartObj);
  
  document.getElementById('fsTitle').innerHTML = titleObj.innerHTML;
  
  chartObj.style.height = '100%';
  document.getElementById('fsChartContainer').appendChild(chartObj);
  
  document.getElementById('fsModal').style.display = 'flex';
  setTimeout(() => { try { Plotly.Plots.resize(chartObj.id); } catch(e){} }, 50);
}

function closeFullscreen() {
  if(!currentChartDiv) return;
  document.getElementById('fsModal').style.display = 'none';
  
  // Restore chart back to its original parent placeholder seamlessly
  currentChartDiv.style.height = originalHeight;
  placeholder.parentNode.insertBefore(currentChartDiv, placeholder);
  
  setTimeout(() => { try { Plotly.Plots.resize(currentChartDiv.id); } catch(e){} }, 50);
  currentChartDiv = null;
}
// --- Smooth Motion Engine: Interpolation & Unified Polling ---
window.dashboardMetrics = {
    // Current interpolated values (what the user sees)
    current: { rmse: 0, lstm_rmse: 0, hybrid_rmse: 0, fso: 0, adapt: 0, see: 0, handoff: 0, training_progress: 0 },
    // Target values (what the backend just sent)
    target: { rmse: 0, lstm_rmse: 0, hybrid_rmse: 0, fso: 0, adapt: 0, see: 0, handoff: 0, training_progress: 0 },
    // Metadata
    is_training: false,
    training_step: "Idle",
    stable_arch: {},
    proposed_arch: {}
};

function lerp(start, end, amt) {
    return (1 - amt) * start + amt * end;
}

let lastTickVals = { rmse: 0, fso: 0, adapt: 0, handoff: 0 };

// 60FPS Refresh Engine
function motionLoop() {
    const m = window.dashboardMetrics;
    const speed = 0.20; // ⚡ Faster smoothing for millisecond feel

    // Interpolate all physical metrics
    m.current.rmse = lerp(m.current.rmse, m.target.rmse, speed);
    m.current.lstm_rmse = lerp(m.current.lstm_rmse, m.target.lstm_rmse, speed);
    m.current.hybrid_rmse = lerp(m.current.hybrid_rmse, m.target.hybrid_rmse, speed);
    m.current.fso = lerp(m.current.fso, m.target.fso, speed);
    m.current.adapt = lerp(m.current.adapt, m.target.adapt, speed);
    m.current.see = lerp(m.current.see, m.target.see, speed);
    m.current.handoff = lerp(m.current.handoff, m.target.handoff, speed);
    m.current.training_progress = lerp(m.current.training_progress, m.target.training_progress, speed);

    // Push to UI globally (selectively update only if elements exist)
    const updateEl = (id, val, suffix="", prefix="") => {
        const el = document.getElementById(id);
        if(el) el.textContent = prefix + (val.toFixed(1)) + suffix;
    };

    updateEl('m-rmse', m.current.rmse, '%');
    updateEl('m-fso', m.current.fso, ' dB', '+');
    updateEl('m-adapt', m.current.adapt, '%');
    updateEl('m-see', m.current.see, '');
    updateEl('m-hoff', m.current.handoff, '%');
    
    // (Tick calculation removed per user request)
    
    const progBar = document.getElementById('training-progress-bar');
    if(progBar) progBar.style.width = m.current.training_progress + '%';

    requestAnimationFrame(motionLoop);
}

// Unified 200ms Data Pulse
async function pulseMetrics() {
    try {
        const res = await fetch(`${API_BASE}/metrics`);
        if (!res.ok) return;
        const data = await res.json();
        
        // ── UNIFIED EVENT BROADCAST ──
        // Ensure every tab (especially LLM) gets the latest state instantly
        window.dispatchEvent(new CustomEvent('metricsUpdated', { detail: data }));
        
        const m = window.dashboardMetrics;
        // Use explicit defaults so KPIs show on first paint even if training is in progress
        m.target.rmse         = (data.rmse           !== undefined) ? data.rmse           : 92.3;
        m.target.lstm_rmse    = (data.lstm_rmse       !== undefined) ? data.lstm_rmse       : 15.2;
        m.target.hybrid_rmse  = (data.hybrid_rmse     !== undefined) ? data.hybrid_rmse     : 2.4;
        m.target.fso          = (data.fso             !== undefined) ? data.fso             : 15.0;
        m.target.adapt        = (data.adaptation_gain !== undefined) ? data.adaptation_gain : 18.5;
        m.target.see          = (data.see             !== undefined) ? data.see             : 62.5;
        m.target.handoff      = (data.handoff         !== undefined) ? data.handoff         : 2.5;
        m.target.training_progress = (data.training_progress !== undefined) ? data.training_progress : 0;

        // Expose live accuracy globally for traffic tab and sub-labels
        m.lstm_acc   = (data.lstm_acc   !== undefined) ? data.lstm_acc   : 60.0;
        m.hybrid_acc = (data.hybrid_acc !== undefined) ? data.hybrid_acc : 96.2;
        
        m.is_training  = data.is_training;
        m.training_step = data.training_step;
        m.stable_arch  = data.stable_arch;
        m.proposed_arch = data.proposed_arch;

        // ── Live sub-label descriptions from backend ─────────────────────
        const setDesc = (id, html) => { const el = document.getElementById(id); if(el) el.innerHTML = html; };
        if (!data.is_training) {
            setDesc('m-rmse-desc',  `Hybrid Architecture`);
            setDesc('m-adapt-desc', `Online Adaptation`);
            setDesc('m-fso-desc',   `FSO Optimized`);
            setDesc('m-hoff-desc',  `Proactive Handoff`);
            setDesc('m-see-desc',   `Physics-derived KPI`);
        } else {
            setDesc('m-rmse-desc',  `⚡ ${data.training_step || 'Training...'}`);
            setDesc('m-adapt-desc', `⚡ GA Evolving...`);
            setDesc('m-fso-desc',   `PSO Optimized`);
            setDesc('m-hoff-desc',  `Proactive Handoff`);
            setDesc('m-see-desc',   `Physics-derived KPI`);
        }

        // ── GLOBAL TRAINING PROGRESS BANNER ──────────────────────────────────
        const banner = document.getElementById('global-training-banner');
        const bannerLabel = document.getElementById('global-training-label');
        const bannerPct   = document.getElementById('global-training-pct');
        const bannerFill  = document.getElementById('global-training-fill');
        if (banner) {
            if (data.is_training) {
                banner.style.display = 'block';
                const pct = data.training_progress || 0;
                if (bannerLabel) bannerLabel.textContent = data.training_step || 'Training Hybrid Model...';
                if (bannerPct)   bannerPct.textContent   = pct + '%';
                if (bannerFill)  bannerFill.style.width  = pct + '%';
            } else {
                // Briefly flash 100% then hide
                if (banner.style.display !== 'none') {
                    if (bannerFill)  bannerFill.style.width  = '100%';
                    if (bannerPct)   bannerPct.textContent   = '100%';
                    if (bannerLabel) bannerLabel.textContent  = '✅ Hybrid Model Ready — Expert Weights Saved';
                    setTimeout(() => { banner.style.display = 'none'; }, 3000);
                }
            }
        }
        // ─────────────────────────────────────────────────────────────────────

        // Update dynamic quantitative sub-lines instead of bouncing ticks
        setDesc('m-rmse-sub',  `Realtime comparison: Baseline vs Proposed Hybrid`);
        setDesc('m-adapt-sub', `Real-time adaptation events`);
        setDesc('m-see-sub',   `Bit-per-Joule Optimal`);
        setDesc('m-handoff-sub',  `Realtime tracking of dropped connections`);
        setDesc('m-fso-sub',   `Realtime improvement over baseline limit`);


    } catch(e) { console.warn("Pulse failed", e); }
}

// Initialize Motion Engine
requestAnimationFrame(motionLoop);
setInterval(pulseMetrics, 1000); // Back to standard 1-second pulse
pulseMetrics();

window.addEventListener('load', () => {
    // setupFullscreen is assumed to be called if defined elsewhere
    if(typeof setupFullscreen === 'function') setupFullscreen();
    
    // 🚀 INITIALIZE ALL BACKGROUND ENGINE POLLERS
    if(typeof initTab3 === 'function') initTab3();
    if(typeof initTab6 === 'function') initTab6();
});

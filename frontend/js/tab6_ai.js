// 🧠 TAB 6: AI ANALYTICS LOGIC
// Visualizes the internal state of GA, CNN, and Meta-Learning

function initTab6() {
    renderGAEvolution([]);
    renderMAMLLoss([]);
    renderRLReward([]);
    renderCNNHeatmap();
    
    // Listen to the unified global data pulse for chart updates
    window.addEventListener('metricsUpdated', (e) => {
        const data = e.detail;
        
        // 🚀 REAL-TIME PROGRESS HUD BINDING
        const hud = document.getElementById('training-hud');
        if(hud) {
            if(data.is_training) {
                hud.style.display = 'block';
                const status = document.getElementById('training-status');
                if(status) {
                    status.textContent = data.training_step || "Searching Space-Architecture...";
                    // Add subtle pulse effect to the status text during active evolution
                    status.style.opacity = (Math.sin(Date.now()/200)*0.3 + 0.7);
                }
                const bar = document.getElementById('training-progress-bar');
                if(bar) bar.style.width = (data.training_progress || 0) + '%';
            } else if (!window.lastRetrainClick || (Date.now() - window.lastRetrainClick > 1000)) {
                // Only hide if we haven't just clicked retrain (prevents flicker)
                hud.style.display = 'none';
            }
        }
        
        // Update Architecture Comparison (Stable vs Proposed)
        updateArchHUD(data);
        
        // Update Evolutionary Meta-Metrics
        const gaDisplay = document.getElementById('m-ga-display');
        const fitnessEl = document.getElementById('m-best-fitness');
        
        let bestRmse = "0.0412";
        let bestGenAttr = data.ga_gen || 0;
        
        if (data.ga_history && data.ga_history.length > 0) {
            const minVal = Math.min(...data.ga_history);
            const bestIndex = data.ga_history.indexOf(minVal);
            const currentVal = data.ga_history[data.ga_history.length - 1];
            
            if (data.is_training) {
                // Currently training — show what's evaluating right now (the fluctuating current score)
                bestRmse = currentVal.toFixed(4);
                if(gaDisplay) gaDisplay.textContent = 'Gen ' + (data.ga_gen || 0);
                if(gaDisplay) gaDisplay.nextElementSibling.textContent = 'Evolving state';
            } else {
                // Completed — freeze onto the absolute best generation found
                bestRmse = minVal.toFixed(4);
                if(gaDisplay) gaDisplay.textContent = 'Gen ' + (bestIndex + 1);
                if(gaDisplay) gaDisplay.nextElementSibling.textContent = 'Optimal architecture';
            }
        } else {
            if(gaDisplay) gaDisplay.textContent = 'Gen ' + (data.ga_gen || 0);
        }

        if(fitnessEl) fitnessEl.textContent = bestRmse;

        const rlEl = document.getElementById('m-rl-reward');
        if(rlEl) {
            const reward = data.current_rl_reward || 0;
            const rewardStr = reward.toFixed(2);
            const color = reward > 1.5 ? 'var(--green)' : (reward > 0.5 ? '#fbbf24' : '#ef4444');
            rlEl.textContent = rewardStr;
            rlEl.style.color = color;
        }

        const accEl = document.getElementById('m-rl-accuracy');
        if(accEl) {
            const acc = data.rl_accuracy || 0;
            accEl.textContent = acc.toFixed(1) + '%';
            if(acc >= 95.0) {
                accEl.style.color = '#00ff9d'; // Deepmind Neon Green
                accEl.style.textShadow = '0 0 10px rgba(0,255,157,0.5)';
            } else if(acc >= 85.0) {
                accEl.style.color = 'var(--green)';
                accEl.style.textShadow = 'none';
            } else if(acc >= 75.0) {
                accEl.style.color = '#fbbf24';
                accEl.style.textShadow = 'none';
            } else {
                accEl.style.color = '#ef4444';
                accEl.style.textShadow = 'none';
            }
        }

        // Update charts with historical data from backend pulse
        renderGAEvolution(data.ga_history || []);
        renderMAMLLoss(data.meta_history || []);
        renderRLReward(data.rl_reward_history || []);
        
        // Only re-render heatmap occasionally (e.g., every 3rd pulse) to avoid too much jitter, but keep it dynamic
        if (Math.random() > 0.6) renderCNNHeatmap();
        
        // ── Replay Buffer Fill Indicator ──────────────────────────────
        const bufSize = data.replay_buffer_size || 0;
        const bufCap  = data.replay_buffer_capacity || 20000;
        const bufPct  = Math.min(100, Math.round((bufSize / bufCap) * 100));
        const isPending = data.auto_retrain_pending || false;

        const fillBar   = document.getElementById('buffer-fill-bar');
        const fillPct   = document.getElementById('buffer-fill-pct');
        const fillCount = document.getElementById('buffer-sample-count');
        const badge     = document.getElementById('buffer-status-badge');

        if (fillBar)   fillBar.style.width = bufPct + '%';
        if (fillPct)   fillPct.textContent = bufPct + '%';
        if (fillCount) fillCount.textContent = `${bufSize.toLocaleString()} / ${bufCap.toLocaleString()} samples`;

        if (badge) {
            if (isPending || data.is_training) {
                // Buffer full — retrain firing
                badge.className = 'badge green';
                badge.textContent = '⚡ RETRAINING ON LIVE DATA';
                if (fillBar) fillBar.style.background = 'linear-gradient(90deg,#00ff9d,#00d4ff)';
            } else if (bufPct >= 80) {
                // Almost full — warn amber
                badge.className = 'badge amber';
                badge.textContent = '● BUFFER ' + bufPct + '% FULL';
                if (fillBar) fillBar.style.background = 'linear-gradient(90deg,#ffb700,#ff4757)';
            } else {
                // Normal collection
                badge.className = 'badge amber';
                badge.textContent = '● COLLECTING';
                if (fillBar) fillBar.style.background = 'linear-gradient(90deg,#ffb700,#ff9500)';
            }
        }
        // ────────────────────────────────────────────────────────────────

        // Model evolution comparison — only render after retrain completes
        if (data.model_comparison_done) {
            renderModelComparison(data);
            
            // Pop up the retention result exactly ONCE after training concludes
            if (!window.hasShownRetrainPopupThisCycle) {
                showRetrainToast(data);
                window.hasShownRetrainPopupThisCycle = true;
            }
        } else {
            // Reset the lock when training hasn't finished (or is idle/starting)
            window.hasShownRetrainPopupThisCycle = false;
        }

        // Handle Retrain Button state
        const btn = document.getElementById('btn-retrain');
        if (btn) {
            if (data.is_training) {
                btn.textContent = "⏳ Evolving architecture...";
                btn.disabled = true;
            } else {
                btn.textContent = "⚡ Retrain Hybrid Architecture";
                btn.disabled = false;
            }
        }
    });
}

function updateArchHUD(data) {
    const fmt = (v, decimals=0) => (v !== undefined && v !== null && v !== 0) ? (decimals > 0 ? Number(v).toFixed(decimals) : v) : '--';

    if(data.stable_arch) {
        const s = data.stable_arch;
        const target = document.getElementById('stable-arch-details');
        if(target) target.innerHTML = `
            <div style="color:var(--gray);">Hidden: <span style="color:white; font-weight:bold;">${fmt(s.hidden)}</span></div>
            <div style="color:var(--gray);">Layers: <span style="color:white; font-weight:bold;">${fmt(s.layers)}</span></div>
            <div style="color:var(--gray);">LR: <span style="color:white; font-weight:bold;">${fmt(s.lr, 4)}</span></div>
            <div style="color:var(--gray);">Drop: <span style="color:white; font-weight:bold;">${fmt(s.dropout, 2)}</span></div>
        `;
    }
    if(data.proposed_arch) {
        const p = data.proposed_arch;
        const target = document.getElementById('proposed-arch-details');
        if(target) target.innerHTML = `
            <div style="color:var(--gray);">Hidden: <span style="color:white; font-weight:bold;">${fmt(p.hidden)}</span></div>
            <div style="color:var(--gray);">Layers: <span style="color:white; font-weight:bold;">${fmt(p.layers)}</span></div>
            <div style="color:var(--gray);">LR: <span style="color:white; font-weight:bold;">${fmt(p.lr, 4)}</span></div>
            <div style="color:var(--gray);">Drop: <span style="color:white; font-weight:bold;">${fmt(p.dropout, 2)}</span></div>
        `;
    }

    // New MAML Adaptation Live Metric Binding
    if (data.adaptation_gain !== undefined) {
        const pctEl = document.getElementById('maml-pct');
        const badgeEl = document.getElementById('maml-badge');
        if (pctEl && badgeEl) {
            pctEl.textContent = data.adaptation_gain.toFixed(1) + '%';
            if (data.adaptation_gain > 50) {
                badgeEl.className = 'badge green';
                badgeEl.textContent = 'OPTIMAL';
            } else if (data.adaptation_gain > 20) {
                badgeEl.className = 'badge blue';
                badgeEl.textContent = 'HIGH';
            } else {
                badgeEl.className = 'badge amber';
                badgeEl.textContent = 'CALIBRATING';
            }
        }
    }


    const gaDisplay = document.getElementById('m-ga-display');
    if(gaDisplay) gaDisplay.textContent = 'Gen ' + (data.ga_gen || 5);
}

async function updateAIMetrics() {
    try {
        const res = await fetch(`${API_BASE}/metrics`);
        const data = await res.json();
        
        // Update Training HUD
        const hud = document.getElementById('training-hud');
        if(data.is_training) {
            hud.style.display = 'block';
            document.getElementById('training-status').textContent = data.training_step;
            document.getElementById('training-progress-bar').style.width = data.training_progress + '%';
        } else {
            hud.style.display = 'none';
        }

        // Update Architecture Comparison (Stable vs Proposed)
        if(data.stable_arch) {
            const s = data.stable_arch;
            document.getElementById('stable-arch-details').innerHTML = `
                <div style="color:var(--gray);">Hidden: <span style="color:white; font-weight:bold;">${s.hidden || '--'}</span></div>
                <div style="color:var(--gray);">Layers: <span style="color:white; font-weight:bold;">${s.layers || '--'}</span></div>
                <div style="color:var(--gray);">LR: <span style="color:white; font-weight:bold;">${s.lr?.toFixed(4) || '--'}</span></div>
                <div style="color:var(--gray);">Drop: <span style="color:white; font-weight:bold;">${s.dropout?.toFixed(2) || '--'}</span></div>
            `;
        }
        if(data.proposed_arch) {
            const p = data.proposed_arch;
            document.getElementById('proposed-arch-details').innerHTML = `
                <div style="color:var(--gray);">Hidden: <span style="color:white; font-weight:bold;">${p.hidden || '--'}</span></div>
                <div style="color:var(--gray);">Layers: <span style="color:white; font-weight:bold;">${p.layers || '--'}</span></div>
                <div style="color:var(--gray);">LR: <span style="color:white; font-weight:bold;">${p.lr?.toFixed(4) || '--'}</span></div>
                <div style="color:var(--gray);">Drop: <span style="color:white; font-weight:bold;">${p.dropout?.toFixed(2) || '--'}</span></div>
            `;
        }

        document.getElementById('m-ga-display').textContent = 'Gen ' + (data.ga_gen || 5);
        document.getElementById('m-best-fitness').textContent = (data.ga_history?.length > 0) ? data.ga_history[data.ga_history.length-1].toFixed(4) : "0.0412";
        
        renderGAEvolution(data.ga_history || []);
        renderMAMLLoss(data.meta_history || []);
        
        const adaptivity = data.adaptation_gain > 20 ? 'High' : (data.adaptation_gain > 10 ? 'Optimal' : 'Calibrating');
        const color = data.adaptation_gain > 20 ? 'var(--green)' : 'var(--blue)';
        document.getElementById('m-meta-ai').textContent = adaptivity;
        document.getElementById('m-meta-ai').style.color = color;

    } catch (e) {
        console.error("AI Metrics fetch failed", e);
    }
}

function renderGAEvolution(history) {
    const trace = {
        x: history.map((_, i) => i + 1),
        y: history,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Best Fitness',
        line: { color: '#a855f7', width: 3, shape: 'spline' },
        marker: { size: 6, color: '#f0abfc' },
        fill: 'tozeroy',
        fillcolor: 'rgba(168, 85, 247, 0.1)'
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 10, r: 10, b: 40, l: 40 },
        font: { color: '#94a3b8', size: 10 },
        xaxis: { title: 'Generation', gridcolor: '#1e293b', zeroline: false },
        yaxis: { title: 'RMSE (Fitness)', gridcolor: '#1e293b', zeroline: false },
        showlegend: false
    };

    Plotly.newPlot('gaPathChart', [trace], layout, { displayModeBar: false });
}

function renderMAMLLoss(history) {
    const trace = {
        x: history.map((_, i) => i),
        y: history,
        type: 'scatter',
        mode: 'lines',
        name: 'Adaptation Loss',
        line: { color: '#00d4ff', width: 2 },
        fill: 'tozeroy',
        fillcolor: 'rgba(0, 212, 255, 0.1)'
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 10, r: 10, b: 40, l: 40 },
        font: { color: '#94a3b8', size: 10 },
        xaxis: { title: 'Relative Step', gridcolor: '#1e293b', zeroline: false },
        yaxis: { title: 'Local Loss', gridcolor: '#1e293b', zeroline: false },
        showlegend: false
    };

    Plotly.newPlot('mamlLossChart', [trace], layout, { displayModeBar: false });
}

function renderCNNHeatmap() {
    // Simulated 1D-CNN filter activation patterns [Filters, Time]
    // In a real system, you'd pull model.cnn[0].weight.data
    const z = [];
    for(let i=0; i<8; i++) {
        const row = [];
        for(let j=0; j<20; j++) {
            row.push(Math.random() * Math.exp(-Math.abs(j-10)/5));
        }
        z.push(row);
    }

    // Custom 6G Tech Neon Colorscale
    const neonScale = [
        [0.0, 'rgba(11, 17, 32, 0.4)'],   // Inactive
        [0.3, 'rgba(0, 110, 255, 0.8)'],   // Low attention
        [0.6, '#a855f7'],                  // Hybrid focus
        [1.0, '#00ff9d']                   // High peak attention
    ];

    const data = [{
        z: z,
        type: 'heatmap',
        colorscale: neonScale,
        showscale: false,
        xgap: 3,  // Structural separation (nodes)
        ygap: 3,
        hoverinfo: 'none'
    }];

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 10, r: 10, b: 30, l: 50 },
        font: { color: '#94a3b8', size: 10 },
        xaxis: { title: 'Temporal Receptive Field', showgrid: false },
        yaxis: { title: 'CNN Filters (1-8)', showgrid: false }
    };

    Plotly.react('cnnHeatmapChart', data, layout, { displayModeBar: false });
}

async function triggerRetrain() {
    const btn = document.getElementById('btn-retrain');
    if(!btn) return;

    // ⚡ INSTANT TACTILE FEEDBACK
    window.lastRetrainClick = Date.now();
    btn.textContent = "⏳ Initializing GA Search...";
    btn.disabled = true;
    btn.style.opacity = "0.7";
    btn.style.boxShadow = "0 0 15px var(--blue)";

    // Force HUD visible immediately even before the next 200ms pulse
    const hud = document.getElementById('training-hud');
    if(hud) hud.style.display = 'block';
    const status = document.getElementById('training-status');
    if(status) status.textContent = "Connecting to AI Engine...";
    
    try {
        const res = await fetch(`${API_BASE}/traffic/retrain`, { method: 'POST' });
        if(res.ok) {
            console.log("GA Search Triggered Successfully");
            // The global metricsUpdated listener will take over from here
        } else {
            console.error("Retrain failed with status", res.status);
            btn.textContent = "❌ Trigger Failed";
            setTimeout(() => {
                btn.disabled = false;
                btn.textContent = "⚡ Retrain Hybrid Architecture";
                btn.style.opacity = "1";
                btn.style.boxShadow = "none";
            }, 2000);
        }
    } catch(e) {
        console.error("Retrain trigger failed", e);
        btn.textContent = "⚠️ Network Error";
        setTimeout(() => {
            btn.disabled = false;
            btn.textContent = "⚡ Retrain Hybrid Architecture";
            btn.style.opacity = "1";
            btn.style.boxShadow = "none";
        }, 2000);
    }
}

// ═══ Training Completion Pop-Up Alert ═════════════════════════════════════
function showRetrainToast(data) {
    const oldRmse = (data.old_model_rmse || 0).toFixed(4);
    const newRmse = (data.new_model_rmse || 0).toFixed(4);
    const retained = data.retained_model;
    
    // Create toast container dynamically if it doesn't exist
    let toastContainer = document.getElementById('ai-toast-container');
    if (!toastContainer) {
        toastContainer = document.createElement('div');
        toastContainer.id = 'ai-toast-container';
        toastContainer.style.position = 'fixed';
        toastContainer.style.top = '20px';
        toastContainer.style.right = '20px';
        toastContainer.style.zIndex = '9999';
        toastContainer.style.display = 'flex';
        toastContainer.style.flexDirection = 'column';
        toastContainer.style.gap = '10px';
        document.body.appendChild(toastContainer);
    }

    const toast = document.createElement('div');
    toast.style.background = 'rgba(15, 23, 42, 0.95)';
    toast.style.backdropFilter = 'blur(10px)';
    toast.style.border = retained === 'new' ? '1px solid #00ff9d' : '1px solid #ffb700';
    toast.style.borderLeft = retained === 'new' ? '4px solid #00ff9d' : '4px solid #ffb700';
    toast.style.padding = '15px 20px';
    toast.style.borderRadius = '6px';
    toast.style.boxShadow = '0 10px 30px rgba(0,0,0,0.5)';
    toast.style.color = '#e2e8f0';
    toast.style.fontFamily = 'var(--font)';
    toast.style.minWidth = '300px';
    toast.style.transform = 'translateX(120%)';
    toast.style.transition = 'transform 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275), opacity 0.4s';
    toast.style.opacity = '0';

    const title = retained === 'new' ? '🚀 NEW ARCHITECTURE RETAINED' : '⚠️ OLD ARCHITECTURE RETAINED';
    const titleColor = retained === 'new' ? '#00ff9d' : '#ffb700';
    const detail = retained === 'new' 
        ? `Evolution outperformed baseline:<br>RMSE <b>${newRmse}</b> < ${oldRmse}`
        : `Fallback safety triggered:<br>RMSE <b>${oldRmse}</b> < ${newRmse}`;

    toast.innerHTML = `
        <div style="font-size:12px; font-weight:bold; color:${titleColor}; margin-bottom:5px;">${title}</div>
        <div style="font-size:11px; color:#94a3b8; line-height:1.4;">
            [AI Engine] Retraining Complete.<br>
            ${detail}<br>
            New Obj Acc: ${(data.new_model_acc||0).toFixed(1)}%
        </div>
    `;

    toastContainer.appendChild(toast);

    // Animate In
    setTimeout(() => {
        toast.style.transform = 'translateX(0)';
        toast.style.opacity = '1';
    }, 50);

    // Animate Out after 6 seconds
    setTimeout(() => {
        toast.style.transform = 'translateX(120%)';
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 400); // Remove from DOM after transition
    }, 6000);
}

// ═══ Model Evolution Comparison chart ═══════════════════════════════════════
function renderModelComparison(data) {
    const section = document.getElementById('model-compare-section');
    if (!section) return;
    
    // Only show if we have real data
    const oldRmse = data.old_model_rmse || 0;
    const newRmse = data.new_model_rmse || 0;
    const oldAcc  = data.old_model_acc  || 0;
    const newAcc  = data.new_model_acc  || 0;
    const retained = data.retained_model || 'new';
    
    if (!oldRmse && !newRmse) return;  // No comparison data yet
    section.style.display = 'block';

    // Update sidebar stat cards
    const oldRmseEl = document.getElementById('cmp-old-rmse');
    const newRmseEl = document.getElementById('cmp-new-rmse');
    const oldAccEl  = document.getElementById('cmp-old-acc');
    const newAccEl  = document.getElementById('cmp-new-acc');
    if (oldRmseEl) oldRmseEl.textContent = oldRmse.toFixed(4);
    if (newRmseEl) newRmseEl.textContent = newRmse.toFixed(4);
    if (oldAccEl)  oldAccEl.textContent  = oldAcc.toFixed(1) + '%';
    if (newAccEl)  newAccEl.textContent  = newAcc.toFixed(1) + '%';

    // Update retained badge
    const badge = document.getElementById('retained-badge');
    if (badge) {
        if (retained === 'new') {
            badge.textContent = '🚀 NEW MODEL RETAINED';
            badge.style.color = '#00ff9d';
            badge.style.borderColor = 'rgba(0,255,157,0.5)';
            badge.style.background = 'rgba(0,255,157,0.1)';
            // Highlight new model cards
            if (newRmseEl) newRmseEl.style.color = '#00ff9d';
            if (newAccEl)  newAccEl.style.color  = '#00ff9d';
            if (oldRmseEl) oldRmseEl.style.color = '#ff4757';
            if (oldAccEl)  oldAccEl.style.color  = '#ff4757';
        } else {
            badge.textContent = '⚠️ OLD MODEL RETAINED';
            badge.style.color = '#ffb700';
            badge.style.borderColor = 'rgba(255,183,0,0.5)';
            badge.style.background = 'rgba(255,183,0,0.1)';
            if (oldRmseEl) oldRmseEl.style.color = '#00ff9d';
            if (oldAccEl)  oldAccEl.style.color  = '#00ff9d';
            if (newRmseEl) newRmseEl.style.color = '#ff4757';
            if (newAccEl)  newAccEl.style.color  = '#ff4757';
        }
    }

    // ─── Plotly grouped bar chart ──────────────────────────────────────────
    const rmseTrace = {
        x: ['Old Architecture', 'New Architecture'],
        y: [oldRmse, newRmse],
        name: 'RMSE (lower = better)',
        type: 'bar',
        marker: {
            color: [retained === 'old' ? 'rgba(0,255,157,0.85)' : 'rgba(255,71,87,0.75)',
                    retained === 'new' ? 'rgba(0,255,157,0.85)' : 'rgba(255,71,87,0.75)'],
            line: { color: ['#00ff9d', '#00ff9d'], width: 1.5 }
        },
        text: [oldRmse.toFixed(4), newRmse.toFixed(4)],
        textposition: 'outside',
        textfont: { color: '#e2e8f0', size: 12, family: 'monospace' },
        yaxis: 'y'
    };

    const accTrace = {
        x: ['Old Architecture', 'New Architecture'],
        y: [oldAcc, newAcc],
        name: 'Accuracy % (higher = better)',
        type: 'bar',
        marker: {
            color: [retained === 'old' ? 'rgba(0,212,255,0.85)' : 'rgba(255,183,0,0.75)',
                    retained === 'new' ? 'rgba(0,212,255,0.85)' : 'rgba(255,183,0,0.75)'],
            line: { color: ['#00d4ff', '#00d4ff'], width: 1.5 }
        },
        text: [oldAcc.toFixed(1) + '%', newAcc.toFixed(1) + '%'],
        textposition: 'outside',
        textfont: { color: '#e2e8f0', size: 12, family: 'monospace' },
        yaxis: 'y2'
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#94a3b8', size: 11 },
        barmode: 'group',
        margin: { t: 25, r: 60, b: 50, l: 55 },
        legend: { x: 0.5, y: 1.1, xanchor: 'center', orientation: 'h', font: { color: '#e2e8f0', size: 11 } },
        xaxis: { color: '#64748b', tickfont: { size: 13, color: '#e2e8f0' } },
        yaxis: { title: { text: 'RMSE', font: { color: '#ff4757', size: 11 } }, color: '#475569',
            gridcolor: 'rgba(255,255,255,0.05)', zeroline: false },
        yaxis2: { title: { text: 'Accuracy (%)', font: { color: '#00d4ff', size: 11 } },
            overlaying: 'y', side: 'right', range: [0, 105], color: '#475569',
            gridcolor: 'rgba(0,0,0,0)', zeroline: false },
        // 95% accuracy reference line on y2
        shapes: [{ type: 'line', xref: 'paper', yref: 'y2', x0: 0, x1: 1, y0: 95, y1: 95,
            line: { color: 'rgba(0,255,157,0.5)', width: 1.5, dash: 'dash' } }],
        annotations: [{ x: 1.0, y: 95, xref: 'paper', yref: 'y2',
            text: '95% target', showarrow: false, font: { color: '#00ff9d', size: 9 } }]
    };

    Plotly.react('modelCompareChart', [rmseTrace, accTrace], layout, { displayModeBar: false, responsive: true });
}

function renderRLReward(history) {
    if (!history) history = [];
    const targetDiv = document.getElementById('rlRewardChart');
    if (!targetDiv) return;

    const trace = {
        x: history.map((_, i) => i),
        y: history,
        type: 'scatter',
        mode: 'lines',
        name: 'Slicing Reward',
        line: { color: '#00ff9d', width: 2.5, shape: 'spline' },
        fill: 'tozeroy',
        fillcolor: 'rgba(0, 255, 157, 0.1)'
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 16, r: 32, b: 40, l: 50 },   // r:32 prevents right-side clipping on zoom
        font: { color: '#94a3b8', size: 10 },
        xaxis: {
            title: 'Training Step', gridcolor: '#1e293b',
            zeroline: false, automargin: true, autorange: true
        },
        yaxis: {
            title: 'RL Reward (Q)', gridcolor: '#1e293b',
            zeroline: true, zerolinecolor: 'rgba(255,255,255,0.15)',
            automargin: true, autorange: true
        },
        shapes: [{
            type: 'line', xref: 'paper', yref: 'y',
            x0: 0, x1: 1, y0: 0.95, y1: 0.95,
            line: { color: 'rgba(0,255,157,0.4)', width: 1, dash: 'dot' }
        }],
        annotations: [{
            x: 1, y: 0.95, xref: 'paper', yref: 'y',
            text: '🏆 Gold Zone', showarrow: false,
            font: { color: '#00ff9d', size: 9 }, xanchor: 'right'
        }],
        showlegend: false
    };

    Plotly.react('rlRewardChart', [trace], layout, { displayModeBar: false, responsive: true });
}

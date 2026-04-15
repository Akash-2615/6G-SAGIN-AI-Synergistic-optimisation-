// ══════════════════════════════════════════════════════════════════════════════
// TAB 7 — ADVANCED 6G SAGIN TECHNICAL ARCHITECTURE V5 [REALTIME DIGITAL TWIN]
// ══════════════════════════════════════════════════════════════════════════════

let archInitialized = false;
let archParticles = [];
let archPaths = [];
let archAnimFrame = null;
let archNetAnim = null;

const ARCH_NODES = [
    // ── Stage 1: Data Source ───
    { id: 'api',     label: '6G CORE (Source)',     icon: '⚡', x: 12, y: 65, stage: 1,
                     subtitle: 'Core Internet Backbone' },
    { id: 'ground',  label: 'HUB / GATEWAY',        icon: '🏢', x: 12, y: 35, stage: 1,
                     subtitle: 'Terrestrial Gateway' },

    // ── Stage 2: Learning Hub ──
    { id: 'maml',    label: 'ONLINE ADAPT',           icon: '🔄', x: 30, y: 20,  stage: 2,
                     subtitle: 'Meta-Learning Fast Adapt' },
    { id: 'buffer',  label: 'REPLAY BUFFER',        icon: '📥', x: 30, y: 50, stage: 2,
                     subtitle: 'Experience Memory Store' },
    { id: 'jpta',    label: 'JPTA BEAM',            icon: '📡', x: 30, y: 80, stage: 2,
                     subtitle: 'Joint Phase Time Array ' },

    // ── Stage 3: AI Core ───
    { id: 'ga',      label: 'NAS EVOLVE',           icon: '🧬', x: 50, y: 15, stage: 3,
                     badge: 'GENETIC ALGORITHM',
                     subtitle: 'Neural Architecture Search' },
    { id: 'choice',  label: 'MODEL SELECTOR',       icon: '⚖️', x: 50, y: 38, stage: 3,
                     subtitle: 'Best-Model Evaluation' },
    { id: 'trans',   label: 'CNN-TRANSFORMER',      icon: '🤖', x: 50, y: 62, stage: 3,
                     subtitle: 'Deep Hybrid Neural Net' },
    { id: 'traffic', label: 'TRAFFIC PREDICTOR',    icon: '🧠', x: 50, y: 85, stage: 3,
                     badge: 'VISION ENGINE',
                     subtitle: 'Proactive Demand Prediction' },

    // ── Stage 4: Optimisation ──
    { id: 'pso',     label: 'PSO OPTIMIZER',        icon: '🎯', x: 70, y: 20, stage: 4,
                     subtitle: 'Particle Swarm Optim.' },
    { id: 'sac',     label: 'SAC RL SLICER',       icon: '✂️', x: 70, y: 50, stage: 4,
                     badge: 'MANAGER',
                     subtitle: 'Intelligent Slice Allocation' },
    { id: 'feeder',  label: 'PRIMARY FEEDER',       icon: '🔗', x: 70, y: 80, stage: 4,
                     badge: 'GOLD BACKHAUL',
                     subtitle: 'Hub ↔ Satellite Link' },

    // ── Stage 5: Deployment ──
    { id: 'sat',     label: 'SATELLITE BUS',        icon: '🛰️', x: 88, y: 15, stage: 5,
                     subtitle: 'LEO / MEO Delivery Hub' },
    { id: 'swarm',   label: 'USER SITES',           icon: '📱', x: 88, y: 38, stage: 5,
                     subtitle: 'End-User 6G Service' },
    { id: 'dash',    label: 'CMD HUB',              icon: '🖥️', x: 88, y: 62, stage: 5,
                     subtitle: 'Control & Monitoring' },
    { id: 'live',    label: 'LIVE DASHBOARD',       icon: '🏦', x: 88, y: 85, stage: 5,
                     subtitle: 'Realtime Parity' }
];

const STAGE_LABELS = [
    { x: 12, label: 'DATA INGEST',   color: '#58a6ff' },
    { x: 30, label: 'LEARNING',      color: '#bc8cff' },
    { x: 50, label: 'AI CORE',       color: '#3fb950' },
    { x: 70, label: 'OPTIMISATION',  color: '#d29922' },
    { x: 88, label: 'DEPLOYMENT',    color: '#f85149' }
];

// Semantic labels for key decision edges
const ARCH_EDGE_LABELS = {
    'choice->trans': { text: 'BEST MODEL ✓', color: '#3fb950' },
    'choice->ga':    { text: 'RETRY ✗',       color: '#f85149' },
    'dash->live':    { text: 'STREAM OUT',    color: '#58a6ff' }
};

// curveDir: 1 = bow left-of-travel (default), -1 = bow right-of-travel
const ARCH_EDGES = [
    // ─ Ground Logic (Proactive Chain)
    { from: 'api',     to: 'ground',  color: '#58a6ff', count: 3, speed: 1.0, curveDir:  1 },
    { from: 'ground',  to: 'traffic', color: '#3fb950', count: 4, speed: 1.5, curveDir: -1 },
    { from: 'traffic', to: 'sac',     color: '#d29922', count: 3, speed: 1.4, curveDir:  1 },
    
    // ─ Learning Loop (NAS/GA) - Restored for density
    { from: 'api',     to: 'buffer',  color: '#bc8cff', count: 2, speed: 1.2, curveDir:  1 },
    { from: 'api',     to: 'maml',    color: '#3fb950', count: 2, speed: 1.5, curveDir: -1 },
    { from: 'api',     to: 'trans',   color: '#58a6ff', count: 3, speed: 1.3, curveDir:  1 },
    { from: 'buffer',  to: 'ga',      color: '#bc8cff', count: 4, speed: 1.8, curveDir:  1 },
    { from: 'ga',      to: 'choice',  color: '#bc8cff', count: 3, speed: 1.2, curveDir:  1 },
    { from: 'choice',  to: 'trans',   color: '#3fb950', count: 3, speed: 1.5, curveDir: -1, label: 'choice->trans' },
    { from: 'maml',    to: 'trans',   color: '#f85149', count: 2, speed: 2.0, curveDir:  1 },
    { from: 'trans',   to: 'traffic', color: '#3fb950', count: 4, speed: 1.8, curveDir:  1 },

    // ─ Uplink Pipeline (The Gold Feeder)
    { from: 'sac',     to: 'feeder',  color: '#fbbf24', count: 4, speed: 2.0, curveDir:  1 },
    { from: 'feeder',  to: 'sat',     color: '#fbbf24', count: 4, speed: 2.5, curveDir: -1 },

    // ─ Orbital Alignment (PSO)
    { from: 'pso',     to: 'sat',     color: '#3fb950', count: 3, speed: 2.0, curveDir:  1 },
    { from: 'jpta',    to: 'pso',     color: '#58a6ff', count: 2, speed: 1.4, curveDir:  1 },
    { from: 'traffic', to: 'jpta',    color: '#3fb950', count: 2, speed: 1.2, curveDir:  1 },
    { from: 'api',     to: 'jpta',    color: '#3fb950', count: 2, speed: 1.0, curveDir: -1 },

    // ─ Service Delivery (Users)
    { from: 'sat',     to: 'swarm',   color: '#00ff9d', count: 5, speed: 2.0, curveDir:  1 },
    
    // ─ Feedback & Monitoring
    { from: 'sat',     to: 'dash',    color: '#58a6ff', count: 2, speed: 1.0, curveDir: -1 },
    { from: 'traffic', to: 'dash',    color: '#3fb950', count: 2, speed: 0.9, curveDir: -1 },
    { from: 'dash',    to: 'live',    color: '#58a6ff', count: 4, speed: 1.5, curveDir:  1, label: 'dash->live' }
];

function initTab7() {
    if (archInitialized) return;
    archInitialized = true;

    const t7 = document.getElementById('t7');
    t7.innerHTML = `
        <div class="arch-container">
            <div class="digital-twin-card">
                <div class="twin-header">
                    <div class="twin-title" style="flex:1; text-align:center; font-family:'Times New Roman', Times, serif; font-size:28px; letter-spacing:4px; text-transform:uppercase; font-weight:900; color:var(--blue); text-shadow:0 0 16px rgba(0,212,255,0.9), 0 0 32px rgba(0,255,255,0.6);">6G SAGIN DIGITAL TWIN ARCHITECTURE</div>
                    <div class="twin-metrics">
                        <div class="twin-metric-item">
                            <div class="twin-metric-label">ACCURACY</div>
                            <div class="twin-metric-value" id="twin-eff">--%</div>
                        </div>
                        <div class="twin-metric-item">
                            <div class="twin-metric-label">RMSE</div>
                            <div class="twin-metric-value" id="twin-rmse">--</div>
                        </div>
                        <div class="twin-metric-item">
                            <div class="twin-metric-label">LINK MARGIN</div>
                            <div class="twin-metric-value" id="twin-margin">-- dB</div>
                        </div>
                        <div class="twin-metric-item">
                            <div class="twin-metric-label">ADAPT GAIN</div>
                            <div class="twin-metric-value" id="twin-align">--%</div>
                        </div>
                    </div>
                </div>
                <div class="twin-diagnosis" id="twin-diag">Diagnosis: Initializing realtime parity...</div>
                
                <div class="arch-canvas-wrapper" id="arch-canvas-wrapper" style="min-height: calc(100vh - 185px); position:relative; overflow:hidden; background: #0a0f18;">
                    <!-- Particle Networking Canvas -->
                    <canvas id="arch-network-bg" style="position:absolute; width:100%; height:100%; top:0; left:0; pointer-events:none; z-index:0;"></canvas>

                    <svg id="arch-lines" style="position:absolute; width:100%; height:100%; pointer-events:none; z-index:1;"></svg>
                    <div id="arch-particles" style="position:absolute; width:100%; height:100%; pointer-events:none; z-index:2;"></div>
                    <div id="arch-nodes" style="position:absolute; width:100%; height:100%; z-index:3;"></div>
                </div>
            </div>
        </div>
    `;

    renderNodes();
    
    window.addEventListener('resize', () => {
        if (t7.classList.contains('active')) renderPaths();
    });

    setInterval(updateArchitectureLiveMetrics, 1000);
    startNetworkBackground();
}

function renderNodes() {
    const container = document.getElementById('arch-nodes');
    let html = '';

    // ── Stage label banners at top of each column
    STAGE_LABELS.forEach(s => {
        html += `<div style="
            position:absolute;
            left:${s.x}%;
            top:1%;
            transform:translateX(-50%);
            font-size:11px;
            font-weight:800;
            letter-spacing:2.5px;
            color:${s.color};
            text-transform:uppercase;
            font-family:'Outfit',sans-serif;
            padding:5px 16px;
            border:1px solid ${s.color}44;
            background: ${s.color}12;
            border-radius:20px;
            white-space:nowrap;
            pointer-events:none;
        ">${s.label}</div>`;
    });

    // ── Nodes
    ARCH_NODES.forEach(n => {
        const stageColors = { 1:'#58a6ff', 2:'#bc8cff', 3:'#3fb950', 4:'#d29922', 5:'#f85149' };
        const sc = stageColors[n.stage] || '#fff';
        // Support explicit badge text, fallback to legacy isDNA
        const badgeText = n.badge || (n.isDNA ? 'DNA EVO' : null);
        const badge    = badgeText
            ? `<div class="dna-label" style="color:${sc}; border-color:${sc}; box-shadow:0 0 8px ${sc}44; text-shadow:0 0 6px ${sc};">${badgeText}</div>`
            : '';
        const subtitle = n.subtitle
            ? `<div style="font-size:10.5px; font-weight:600; color:rgba(255,255,255,0.78); letter-spacing:0.4px; margin-top:2px; font-family:'Outfit',sans-serif; line-height:1.3; text-transform:none;">${n.subtitle}</div>`
            : '';
        html += `
            <div class="arch-node" id="node-${n.id}"
                style="left:${n.x}%; top:${n.y}%; border-color:${sc}; box-shadow: 0 0 12px ${sc}33;">
                ${badge}
                <div style="display:flex; flex-direction:row; align-items:center; gap:8px;">
                    <div class="arch-node-icon">${n.icon}</div>
                    <div class="arch-node-label">${n.label}</div>
                </div>
                ${subtitle}
            </div>
        `;
    });
    container.innerHTML = html;
}

function renderPaths() {
    const svg = document.getElementById('arch-lines');
    const container = document.getElementById('arch-canvas-wrapper');
    if (!container) return;
    const bRect = container.getBoundingClientRect();
    if (!bRect.width) return;

    const ARROW_SZ = 10;
    const W = bRect.width, H = bRect.height;

    svg.innerHTML = `
        <defs>
            ${ARCH_EDGES.map((e, i) => `
                <marker id="arrow-${i}" markerWidth="${ARROW_SZ}" markerHeight="${ARROW_SZ}"
                    refX="${ARROW_SZ - 1}" refY="${ARROW_SZ / 2}" orient="auto" markerUnits="userSpaceOnUse">
                    <path d="M 0 0 L ${ARROW_SZ} ${ARROW_SZ/2} L 0 ${ARROW_SZ} z"
                        fill="${e.color}" fill-opacity="0.9" />
                </marker>
            `).join('')}
        </defs>
    `;

    // ── Stage separator lines
    const sepX = [21, 40, 60, 79]; // % between stages
    sepX.forEach(xp => {
        const xPx = W * xp / 100;
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', xPx); line.setAttribute('y1', H * 0.06);
        line.setAttribute('x2', xPx); line.setAttribute('y2', H - 8);
        line.setAttribute('stroke', 'rgba(255,255,255,0.055)');
        line.setAttribute('stroke-width', '1');
        line.setAttribute('stroke-dasharray', '4, 8');
        svg.appendChild(line);
    });

    // Build a quick lookup: node id → its column x%
    const nodeXMap = {};
    ARCH_NODES.forEach(n => { nodeXMap[n.id] = n.x; });

    function rectEdgePoint(r, bR, ux, uy) {
        const cx = r.left - bR.left + r.width  / 2;
        const cy = r.top  - bR.top  + r.height / 2;
        const hw = r.width  / 2;
        const hh = r.height / 2;
        const tx = ux !== 0 ? hw / Math.abs(ux) : Infinity;
        const ty = uy !== 0 ? hh / Math.abs(uy) : Infinity;
        return { x: cx + ux * Math.min(tx, ty), y: cy + uy * Math.min(tx, ty) };
    }

    archPaths = [];
    ARCH_EDGES.forEach((edge, idx) => {
        const fromEl = document.getElementById(`node-${edge.from}`);
        const toEl   = document.getElementById(`node-${edge.to}`);
        if (!fromEl || !toEl) return;

        const r1 = fromEl.getBoundingClientRect();
        const r2 = toEl.getBoundingClientRect();
        const cx1 = r1.left - bRect.left + r1.width  / 2;
        const cy1 = r1.top  - bRect.top  + r1.height / 2;
        const cx2 = r2.left - bRect.left + r2.width  / 2;
        const cy2 = r2.top  - bRect.top  + r2.height / 2;

        const dist = Math.hypot(cx2 - cx1, cy2 - cy1) || 1;
        const ux = (cx2 - cx1) / dist;
        const uy = (cy2 - cy1) / dist;

        const p1 = rectEdgePoint(r1, bRect,  ux,  uy);
        const p2 = rectEdgePoint(r2, bRect, -ux, -uy);
        const x1 = p1.x, y1 = p1.y;
        const x2 = p2.x - ux * ARROW_SZ;
        const y2 = p2.y - uy * ARROW_SZ;

        const midX = (x1 + x2) / 2, midY = (y1 + y2) / 2;

        const pathEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        pathEl.setAttribute('d', `M ${x1} ${y1} L ${x2} ${y2}`);
        pathEl.setAttribute('stroke', edge.color);
        pathEl.setAttribute('stroke-width', '3.5');
        pathEl.setAttribute('stroke-opacity', '0.2');
        pathEl.setAttribute('fill', 'none');
        pathEl.setAttribute('marker-end', `url(#arrow-${idx})`);
        svg.appendChild(pathEl);

        const streakEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        streakEl.setAttribute('d', `M ${x1} ${y1} L ${x2} ${y2}`);
        streakEl.setAttribute('stroke', edge.color);
        streakEl.setAttribute('stroke-width', '5.0');
        streakEl.setAttribute('fill', 'none');
        streakEl.style.filter = `drop-shadow(0 0 10px ${edge.color})`;
        svg.appendChild(streakEl);

        // Semantic edge labels
        if (edge.label && ARCH_EDGE_LABELS[edge.label]) {
            const lm = ARCH_EDGE_LABELS[edge.label];
            const lEl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
            lEl.setAttribute('x', midX);
            lEl.setAttribute('y', midY - 9);
            lEl.setAttribute('text-anchor', 'middle');
            lEl.setAttribute('fill', lm.color);
            lEl.setAttribute('font-size', '9');
            lEl.setAttribute('font-weight', '800');
            lEl.setAttribute('font-family', 'Outfit, sans-serif');
            lEl.setAttribute('letter-spacing', '0.5');
            lEl.setAttribute('filter', 'drop-shadow(0 0 4px rgba(0,0,0,1))');
            lEl.textContent = lm.text;
            svg.appendChild(lEl);
        }

        archPaths.push({ 
            basePath: pathEl, 
            streakPath: streakEl, 
            len: pathEl.getTotalLength(), 
            edgeData: edge,
            offset: 0 
        });
    });
    
    // Configure the initial stroke-dasharrays based on path geometry
    archPaths.forEach(p => {
        const patternLength = p.len / Math.max(1, p.edgeData.count);
        const streakLen = patternLength * 0.25; // 25% of the segment is the neon ray
        const spaceLen = patternLength * 0.75;
        p.streakPath.style.strokeDasharray = `${streakLen} ${spaceLen}`;
    });
    
    if (!archAnimFrame) animate();
}

function spawnParticles() {
    // Deprecated: Replaced by native SVG dashed streaks
}

function animate() {
    if (document.getElementById('t7') && document.getElementById('t7').classList.contains('active')) {
        archPaths.forEach(p => {
            // Speed scaled relative to total length so streaks move visibly fast
            const speed_px = p.edgeData.speed * 1.5; 
            p.offset -= speed_px; 
            if(p.offset <= -p.len) p.offset += p.len; // Reset loop smoothly
            p.streakPath.style.strokeDashoffset = p.offset;
        });
    }
    archAnimFrame = requestAnimationFrame(animate);
}

async function updateArchitectureLiveMetrics() {
    if (!document.getElementById('t7') || !document.getElementById('t7').classList.contains('active')) return;
    if (archPaths.length === 0) renderPaths();
    
    try {
        const res = await fetch(`${API_BASE}/metrics`);
        if (!res.ok) return;
        const data = await res.json();
        
        const effEl = document.getElementById('twin-eff');
        if (effEl) effEl.textContent = (data.hybrid_acc || 0).toFixed(1) + '%';
        
        const rmseEl = document.getElementById('twin-rmse');
        if (rmseEl) rmseEl.textContent = (data.hybrid_rmse || 0).toFixed(3);
        
        const marginEl = document.getElementById('twin-margin');
        if (marginEl) marginEl.textContent = (data.fso_margin || 0).toFixed(1) + ' dB';
        
        const alignEl = document.getElementById('twin-align');
        if (alignEl) {
            const gain = (data.adaptation_gain !== undefined)
                ? Math.min(99.9, Math.max(0, data.adaptation_gain))
                : Math.min(99.9, Math.max(0, 90 - (data.hybrid_rmse || 1) * 10));
            alignEl.textContent = gain.toFixed(1) + '%';
        }
        
        const diag = document.getElementById('twin-diag');
        if (diag) {
            if (data.fso_margin < 15.0) {
                diag.textContent = "Diagnosis: Critical FSO Attenuation. Atmospheric Noise exceeds safety margin.";
                diag.style.color = "#f85149";
            } else if (data.hybrid_rmse > 0.45) {
                diag.textContent = "Diagnosis: Network Anomaly detected. Increasing online adaptation rate.";
                diag.style.color = "#d29922";
            } else {
                diag.textContent = "Diagnosis: System Nominal. Real-time parity synced with satellite bus.";
                diag.style.color = "#3fb950";
            }
        }

    } catch (e) { }
}

window.addEventListener('load', initTab7);
window.addEventListener('resize', () => {
    if (document.getElementById('t7') && document.getElementById('t7').classList.contains('active')) renderPaths();
});

function startNetworkBackground() {
    const canvas = document.getElementById('arch-network-bg');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let width, height;
    const points = [];
    
    function initCanvas() {
        width = canvas.width = canvas.offsetWidth;
        height = canvas.height = canvas.offsetHeight;
        points.length = 0;
        // Adjust density based on screen size
        const numPoints = Math.floor((width * height) / 18000);
        for(let i=0; i<numPoints; i++) {
            points.push({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.4,
                vy: (Math.random() - 0.5) * 0.4,
                radius: Math.random() * 1.5 + 0.5
            });
        }
    }
    
    window.addEventListener('resize', initCanvas);
    initCanvas();
    
    function draw() {
        // Only draw if Tab 7 is active to save CPU
        if (!document.getElementById('t7').classList.contains('active')) {
            archNetAnim = requestAnimationFrame(draw);
            return;
        }
        
        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = 'rgba(0, 212, 255, 0.5)';
        ctx.lineWidth = 0.5;
        
        for(let i=0; i<points.length; i++) {
            const p = points[i];
            p.x += p.vx;
            p.y += p.vy;
            // Bounce off edges
            if(p.x < 0 || p.x > width) p.vx *= -1;
            if(p.y < 0 || p.y > height) p.vy *= -1;
            
            // Draw particle
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
            ctx.fill();
            
            // Draw connecting lines if close
            for(let j=i+1; j<points.length; j++) {
                const p2 = points[j];
                const dx = p.x - p2.x;
                const dy = p.y - p2.y;
                const dist = Math.sqrt(dx*dx + dy*dy);
                
                if (dist < 130) {
                    ctx.beginPath();
                    ctx.strokeStyle = `rgba(0, 212, 255, ${0.18 * (1 - dist/130)})`;
                    ctx.moveTo(p.x, p.y);
                    ctx.lineTo(p2.x, p2.y);
                    ctx.stroke();
                }
            }
        }
        archNetAnim = requestAnimationFrame(draw);
    }
    
    if (archNetAnim) cancelAnimationFrame(archNetAnim);
    draw();
}

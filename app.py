import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# --- PHYSICS CONSTANTS ---
GRID_SIZE = 200
PHYSICAL_SIZE = 20.0  # cm
RES = PHYSICAL_SIZE / GRID_SIZE  # 0.1 cm/voxel
NUM_STEPS = 30

# Precompute grid coordinates
x_coords = np.linspace(RES/2, PHYSICAL_SIZE - RES/2, GRID_SIZE)
y_coords = np.linspace(RES/2, PHYSICAL_SIZE - RES/2, GRID_SIZE)
X, Y = np.meshgrid(x_coords, y_coords)

BEAM_PARAMS = {
    0:   {"Sx": 20.0, "Sy": 10.0, "Dx": -1.0, "Dy": 0.0},
    45:  {"Sx": 20.0, "Sy": 0.0,  "Dx": -0.7071, "Dy": 0.7071},
    90:  {"Sx": 10.0, "Sy": 0.0,  "Dx": 0.0, "Dy": 1.0},
    135: {"Sx": 0.0,  "Sy": 0.0,  "Dx": 0.7071, "Dy": 0.7071},
    180: {"Sx": 0.0,  "Sy": 10.0, "Dx": 1.0, "Dy": 0.0},
    270: {"Sx": 10.0, "Sy": 20.0, "Dx": 0.0, "Dy": -1.0}
}

TISSUE_VALUES = {
    'soft': 0.05,
    'lung': 0.02,
    'bone': 0.12
}

# --- SIMULATION LOGIC ---
def run_dose_calc(mu_base, d0, upper_tissue, lower_tissue, active_beams):
    mu_upper = TISSUE_VALUES.get(upper_tissue, mu_base)
    mu_lower = TISSUE_VALUES.get(lower_tissue, mu_base)
    
    total_dose = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    
    for b_angle in active_beams:
        params = BEAM_PARAMS.get(b_angle)
        if not params: continue
        
        Sx, Sy = params["Sx"], params["Sy"]
        Dx, Dy = params["Dx"], params["Dy"]
        
        # Calculate distance and depth
        dx_vec = X - Sx
        dy_vec = Y - Sy
        r = np.sqrt(dx_vec**2 + dy_vec**2) + 1e-6
        
        depth_x = dx_vec * Dx + dy_vec * Dy
        depth_x = np.maximum(depth_x, 0)
        
        # Ray marching for attenuation
        sum_mu = np.zeros_like(r)
        step_dy = dy_vec / NUM_STEPS
        for i in range(NUM_STEPS):
            sample_y = Sy + step_dy * (i + 0.5)
            mu_mask = (sample_y < 10.0)
            sum_mu += np.where(mu_mask, mu_upper, mu_lower)
            
        avg_mu = sum_mu / NUM_STEPS
        att = avg_mu * depth_x
        
        # singularity fix: cap effective r at 2.0 cm for inverse square
        r_eff = np.maximum(r, 2.0)
        
        dose = d0 * (1.0 / (r_eff**2)) * np.exp(-att)
        total_dose += dose
        
    # Normalize to 0-100%
    max_val = np.max(total_dose)
    if max_val > 0:
        normalized = (total_dose / max_val) * 100.0
    else:
        normalized = total_dose
        
    return normalized, max_val

# --- FRONTEND TEMPLATE ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Radiation Therapy Simulator (Python Backend)</title>
    <style>
        :root {
            --bg-main: #f0f2f5;
            --bg-panel: #ffffff;
            --text-main: #333333;
            --border-color: #dddddd;
            --accent: #007bff;
            --canvas-bg: #000000;
        }
        body {
            margin: 0;
            font-family: -apple-system, system-ui, sans-serif;
            background-color: var(--bg-main);
            color: var(--text-main);
            display: flex;
            flex-direction: column;
            min-height: 100vh;
        }
        .header {
            padding: 15px 20px;
            background: #ffffff;
            border-bottom: 1px solid var(--border-color);
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        .main-content {
            display: flex;
            flex: 1;
            flex-wrap: wrap;
            padding: 20px;
            gap: 20px;
            justify-content: center;
        }
        .canvas-container {
            position: relative;
            width: 430px;
        }
        canvas#heatmap {
            background: var(--canvas-bg);
            border: 1px solid #444;
            cursor: crosshair;
            border-radius: 4px;
        }
        .controls {
            background: var(--bg-panel);
            padding: 20px;
            border-radius: 8px;
            width: 320px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
            border: 1px solid var(--border-color);
        }
        .control-group { margin-bottom: 15px; }
        .control-group label { display: block; margin-bottom: 5px; font-weight: 600; font-size: 0.9rem; }
        .slider-row { display: flex; align-items: center; gap: 10px; }
        .slider-row input { flex: 1; }
        .beam-buttons { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
        .beam-btn { padding: 8px 0; border: 1px solid #ccc; background: #f9f9f9; border-radius: 4px; cursor: pointer; font-weight: 600; }
        .beam-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
        select { width: 100%; padding: 8px; border-radius: 4px; border: 1px solid #ccc; }
        .reset-btn { width: 100%; padding: 12px; background: #e74c3c; color: white; border: none; border-radius: 4px; font-weight: bold; cursor: pointer; margin-top: 10px; }
        .charts-container { display: flex; flex-wrap: wrap; gap: 20px; padding: 20px; justify-content: center; }
        .chart-box { background: var(--bg-panel); padding: 15px; border-radius: 8px; border: 1px solid var(--border-color); width: 430px; }
        .chart-canvas { background: var(--canvas-bg); border: 1px solid #444; border-radius: 4px; width: 100%; height: 250px; }
        .tooltip {
            position: absolute; background: rgba(0,0,0,0.8); color: #fff; padding: 5px 10px; border-radius: 4px;
            pointer-events: none; font-size: 0.8rem; display: none; transform: translate(-50%, -100%); margin-top: -10px;
            border: 1px solid #555; z-index: 100;
        }
        .reference-bar { background: #1e1e1e; color: #cfcfcf; text-align: center; padding: 12px; font-size: 0.8rem; font-family: monospace; }
        #loading { position: fixed; top: 10px; right: 10px; background: orange; color: black; padding: 5px 10px; border-radius: 5px; display: none; }
    </style>
</head>
<body>
    <div id="loading">Calculating...</div>
    <div class="header"><h1>Radiation Therapy Dose Distribution Simulator</h1></div>
    <div class="main-content">
        <div class="canvas-container">
            <canvas id="heatmap" width="430" height="430"></canvas>
            <div id="tooltip" class="tooltip"></div>
        </div>
        <div class="controls">
            <h2>Controls</h2>
            <div class="control-group">
                <label>μ base value (<span id="mu_base_val">0.05</span> cm⁻¹)</label>
                <div class="slider-row"><input type="range" id="mu_base" min="0.01" max="0.15" step="0.01" value="0.05"></div>
            </div>
            <div class="control-group">
                <label>D₀ source energy (<span id="d0_val">1000</span>)</label>
                <div class="slider-row"><input type="range" id="d0" min="100" max="2000" step="10" value="1000"></div>
                <div style="font-size:0.8rem; color:#666;">Max Dose: <span id="max_dose_val">0</span></div>
            </div>
            <div class="control-group">
                <label>Active Beams</label>
                <div class="beam-buttons">
                    <button class="beam-btn" data-angle="0">0°</button>
                    <button class="beam-btn" data-angle="45">45°</button>
                    <button class="beam-btn active" data-angle="90">90°</button>
                    <button class="beam-btn" data-angle="135">135°</button>
                    <button class="beam-btn" data-angle="180">180°</button>
                    <button class="beam-btn" data-angle="270">270°</button>
                </div>
            </div>
            <div class="control-group">
                <label>Upper Half Tissue</label>
                <select id="upper_tissue">
                    <option value="base">Base (from slider)</option>
                    <option value="soft" selected>Soft tissue (0.05)</option>
                    <option value="lung">Lung (0.02)</option>
                    <option value="bone">Bone (0.12)</option>
                </select>
            </div>
            <div class="control-group">
                <label>Lower Half Tissue</label>
                <select id="lower_tissue">
                    <option value="base">Base (from slider)</option>
                    <option value="soft" selected>Soft tissue (0.05)</option>
                    <option value="lung">Lung (0.02)</option>
                    <option value="bone">Bone (0.12)</option>
                </select>
            </div>
            <button id="reset_btn" class="reset-btn">Reset to Report Baseline</button>
        </div>
    </div>
    <div class="charts-container">
        <div class="chart-box"><h3>Central-Axis Depth-Dose</h3><canvas id="chart1" class="chart-canvas"></canvas></div>
        <div class="chart-box"><h3>Lateral Dose Profile</h3><canvas id="chart2" class="chart-canvas"></canvas></div>
    </div>
    <div class="reference-bar">D(r,x) = D₀ · (1/r²) · e^(−μx) | μ_lung≈0.02, μ_tissue≈0.05, μ_bone≈0.12 | Contours: 30%, 50%, 70%, 90%</div>

    <script>
        const GRID_SIZE = 200;
        let dose_percent = new Float32Array(GRID_SIZE * GRID_SIZE);
        
        const lut = new Uint8ClampedArray(1001 * 4);
        const stops = [{v:0,r:0,g:0,b:139},{v:30,r:0,g:255,b:255},{v:50,r:0,g:255,b:0},{v:70,r:255,g:255,b:0},{v:90,r:255,g:165,b:0},{v:100,r:255,g:0,b:0}];
        for(let i=0;i<=1000;i++){
            let val = i/10; let r=0,g=0,b=0;
            for(let c=0;c<5;c++){
                if(val>=stops[c].v && val<=stops[c+1].v){
                    let t=(val-stops[c].v)/(stops[c+1].v-stops[c].v);
                    r=stops[c].r+t*(stops[c+1].r-stops[c].r); g=stops[c].g+t*(stops[c+1].g-stops[c].g); b=stops[c].b+t*(stops[c+1].b-stops[c].b); break;
                }
            }
            lut[i*4]=r; lut[i*4+1]=g; lut[i*4+2]=b; lut[i*4+3]=255;
        }

        async function updateSimulation() {
            document.getElementById('loading').style.display = 'block';
            const activeBeams = Array.from(document.querySelectorAll('.beam-btn.active')).map(b => parseInt(b.dataset.angle));
            const payload = {
                mu_base: parseFloat(document.getElementById('mu_base').value),
                d0: parseFloat(document.getElementById('d0').value),
                upper_tissue: document.getElementById('upper_tissue').value,
                lower_tissue: document.getElementById('lower_tissue').value,
                active_beams: activeBeams
            };
            
            document.getElementById('mu_base_val').innerText = payload.mu_base.toFixed(2);
            document.getElementById('d0_val').innerText = payload.d0;

            try {
                const response = await fetch('/simulate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await response.json();
                dose_percent = new Float32Array(data.dose);
                document.getElementById('max_dose_val').innerText = Math.round(data.max_dose);
                render();
            } catch (err) { console.error(err); }
            document.getElementById('loading').style.display = 'none';
        }

        const offscreen = document.createElement('canvas'); offscreen.width = 200; offscreen.height = 200;
        const offCtx = offscreen.getContext('2d');
        const imgData = offCtx.createImageData(200, 200);

        function render() {
            for(let i=0; i<40000; i++) {
                let v = dose_percent[i];
                let idx = Math.min(1000, Math.max(0, Math.round(v * 10)));
                imgData.data[i*4]=lut[idx*4]; imgData.data[i*4+1]=lut[idx*4+1]; imgData.data[i*4+2]=lut[idx*4+2]; imgData.data[i*4+3]=255;
            }
            offCtx.putImageData(imgData, 0, 0);
            const ctx = document.getElementById('heatmap').getContext('2d');
            ctx.fillStyle = '#080808'; ctx.fillRect(0,0,430,430);
            
            ctx.fillStyle = '#fff'; ctx.font = '12px sans-serif'; ctx.textAlign = 'center';
            for(let i=0; i<=20; i+=5) { 
                let x = 30 + (i/20)*400; ctx.fillText(i, x, 15); ctx.fillRect(x-0.5, 25, 1, 5); 
            }
            ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
            for(let i=0; i<=20; i+=5) { 
                let y = 30 + (i/20)*400; ctx.fillText(i, 20, y); ctx.fillRect(25, y-0.5, 5, 1); 
            }
            
            ctx.imageSmoothingEnabled = false; ctx.drawImage(offscreen, 30, 30, 400, 400);
            
            drawContours(ctx);
            drawCharts();
        }

        function drawContours(ctx) {
            ctx.save(); ctx.translate(31, 31);
            const thresholds = [30, 50, 70, 90];
            const colors = ['cyan', '#00ff00', 'yellow', 'orange'];
            thresholds.forEach((T, idx) => {
                ctx.strokeStyle = colors[idx]; ctx.setLineDash([4,4]); ctx.beginPath();
                for(let y=0; y<199; y++) {
                    for(let x=0; x<199; x++) {
                        let v00=dose_percent[y*200+x], v10=dose_percent[y*200+x+1], v01=dose_percent[(y+1)*200+x], v11=dose_percent[(y+1)*200+x+1];
                        let mask = (v00>=T?1:0)|(v10>=T?2:0)|(v11>=T?4:0)|(v01>=T?8:0);
                        if(mask===0 || mask===15) continue;
                        let pts = [{x:x+0.5,y:y},{x:x+1,y:y+0.5},{x:x+0.5,y:y+1},{x:x,y:y+0.5}];
                        if(mask===1 || mask===14) { ctx.moveTo(pts[0].x*2,pts[0].y*2); ctx.lineTo(pts[3].x*2,pts[3].y*2); }
                        if(mask===2 || mask===13) { ctx.moveTo(pts[0].x*2,pts[0].y*2); ctx.lineTo(pts[1].x*2,pts[1].y*2); }
                    }
                }
                ctx.stroke();
            });
            ctx.restore();
        }

        function drawCharts() {
            const dData = [], lData = [];
            for(let i=0; i<200; i++) { dData.push(dose_percent[i*200+100]); lData.push(dose_percent[100*200+i]); }
            plotChart('chart1', dData, 'cyan', 'Depth (cm)');
            plotChart('chart2', lData, 'orange', 'Lateral (cm)');
        }

        function plotChart(id, data, color, label) {
            const canvas = document.getElementById(id); const ctx = canvas.getContext('2d');
            canvas.width = 400; canvas.height = 250;
            ctx.clearRect(0,0,400,250); ctx.strokeStyle='#555'; ctx.strokeRect(40,30,340,180);
            ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth=2;
            data.forEach((v, i) => {
                let x = 40 + (i/199)*340; let y = 210 - (v/100)*180;
                if(i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
            });
            ctx.stroke();
            ctx.fillStyle='#aaa'; ctx.font='10px sans-serif'; ctx.fillText(label, 200, 230);
        }

        document.getElementById('heatmap').addEventListener('mousemove', (e) => {
            const rect = e.target.getBoundingClientRect();
            const x = (e.clientX - rect.left) * (430/rect.width) - 30;
            const y = (e.clientY - rect.top) * (430/rect.height) - 30;
            if(x>=0 && x<400 && y>=0 && y<400) {
                const gx = Math.floor(x/2); const gy = Math.floor(y/2);
                const dose = dose_percent[gy*200+gx];
                const tt = document.getElementById('tooltip');
                tt.style.display = 'block'; tt.style.left = e.clientX + 'px'; tt.style.top = e.clientY + 'px';
                tt.innerHTML = `Dose: ${Math.round(dose)}%<br>Pos: ${(gx*0.1).toFixed(1)}, ${(gy*0.1).toFixed(1)} cm`;
            } else { document.getElementById('tooltip').style.display='none'; }
        });

        document.querySelectorAll('.beam-btn').forEach(btn => btn.onclick = (e) => { e.target.classList.toggle('active'); updateSimulation(); });
        document.getElementById('mu_base').onchange = updateSimulation;
        document.getElementById('d0').onchange = updateSimulation;
        document.getElementById('upper_tissue').onchange = updateSimulation;
        document.getElementById('lower_tissue').onchange = updateSimulation;
        document.getElementById('reset_btn').onclick = () => {
            document.getElementById('mu_base').value = 0.05; document.getElementById('d0').value = 1000;
            document.getElementById('upper_tissue').value = 'soft'; document.getElementById('lower_tissue').value = 'soft';
            document.querySelectorAll('.beam-btn').forEach(b => b.classList.toggle('active', b.dataset.angle==='90'));
            updateSimulation();
        };

        window.onload = updateSimulation;
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/simulate', methods=['POST'])
def simulate():
    data = request.json
    mu_base = float(data.get('mu_base', 0.05))
    d0 = float(data.get('d0', 1000))
    upper_tissue = data.get('upper_tissue', 'soft')
    lower_tissue = data.get('lower_tissue', 'soft')
    active_beams = data.get('active_beams', [90])
    
    dose_grid, max_val = run_dose_calc(mu_base, d0, upper_tissue, lower_tissue, active_beams)
    
    return jsonify({
        'dose': dose_grid.flatten().tolist(),
        'max_dose': float(max_val)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5001)

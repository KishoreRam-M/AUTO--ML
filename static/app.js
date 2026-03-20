const API_BASE = '';
let pollInterval = null;
let analysisResults = null;

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initUpload();
    initChat();
});

function initNavigation() {
    const tabs = document.querySelectorAll('.nav-tab');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const page = tab.dataset.page;
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
            document.getElementById(`page-${page}`).classList.add('active');
        });
    });
}

function navigateTo(page) {
    document.querySelectorAll('.nav-tab').forEach(t => {
        t.classList.remove('active');
        if (t.dataset.page === page) t.classList.add('active');
    });
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.getElementById(`page-${page}`).classList.add('active');
}

function initUpload() {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('drag-over');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('drag-over');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        if (file) uploadFile(file);
    });

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) uploadFile(file);
    });
}

async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    const progressContainer = document.getElementById('progressContainer');
    progressContainer.classList.add('active');

    try {
        const response = await fetch(`${API_BASE}/api/upload`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const error = await response.json();
            alert(error.detail || 'Upload failed');
            return;
        }

        const data = await response.json();
        initStageList(data.stages);
        startPolling();
    } catch (error) {
        alert('Connection error: ' + error.message);
    }
}

function initStageList(stages) {
    const list = document.getElementById('stageList');
    list.innerHTML = stages.map(s =>
        `<div class="stage-item" data-stage="${s.id}">
            <span class="stage-dot"></span>
            <span>${s.name}</span>
        </div>`
    ).join('');
}

function startPolling() {
    if (pollInterval) clearInterval(pollInterval);
    pollInterval = setInterval(checkStatus, 800);
}

async function checkStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/status`);
        const status = await response.json();

        updateProgress(status);

        if (status.status === 'complete') {
            clearInterval(pollInterval);
            pollInterval = null;
            await loadResults();
        } else if (status.status === 'error') {
            clearInterval(pollInterval);
            pollInterval = null;
            document.getElementById('progressStage').textContent = 'Error: ' + (status.error || 'Unknown error');
        }
    } catch (e) {
        console.error('Status poll error:', e);
    }
}

function updateProgress(status) {
    const bar = document.getElementById('progressBar');
    const stage = document.getElementById('progressStage');
    const pct = document.getElementById('progressPct');

    bar.style.width = status.progress + '%';
    stage.textContent = formatStageName(status.current_stage);
    pct.textContent = status.progress + '%';

    const stageItems = document.querySelectorAll('.stage-item');
    stageItems.forEach(item => {
        const sid = item.dataset.stage;
        item.classList.remove('completed', 'active');
        if (status.stages_completed.includes(sid)) {
            item.classList.add('completed');
        } else if (sid === status.current_stage) {
            item.classList.add('active');
        }
    });
}

function formatStageName(id) {
    const names = {
        upload: 'Parsing Dataset...',
        context: 'Inferring Business Context...',
        audit: 'Running Deep Data Audit...',
        preprocessing: 'Intelligent Preprocessing...',
        eda: 'Generating Visualizations...',
        features: 'Engineering Features...',
        automl: 'Training ML Models...',
        evaluation: 'Evaluating Models...',
        explainability: 'Building Explanations...',
        anomaly: 'Detecting Anomalies...',
        strategy: 'Generating Strategy...',
        complete: 'Analysis Complete!',
    };
    return names[id] || id;
}

async function loadResults() {
    try {
        const response = await fetch(`${API_BASE}/api/results`);
        analysisResults = await response.json();
        renderAllPages(analysisResults.results);
        navigateTo('dashboard');
    } catch (e) {
        console.error('Failed to load results:', e);
    }
}

function renderAllPages(r) {
    renderDashboard(r);
    renderDataIntel(r);
    renderEDA(r);
    renderModels(r);
    renderChampion(r);
    renderStrategy(r);
}

function renderDashboard(r) {
    const ctx = r.context || {};
    const audit = r.audit || {};
    const automl = r.automl || {};
    const champion = automl.champion || {};
    const quality = audit.data_quality_score || {};
    const structure = audit.structure || {};

    document.getElementById('dashboardStats').innerHTML = `
        <div class="card">
            <div class="stat-value">${(structure.rows || 0).toLocaleString()}</div>
            <div class="stat-label">ROWS ANALYZED</div>
        </div>
        <div class="card">
            <div class="stat-value">${structure.columns || 0}</div>
            <div class="stat-label">FEATURES</div>
        </div>
        <div class="card">
            <div class="stat-value">${quality.overall || 0}<span style="font-size:14px">/100</span></div>
            <div class="stat-label">DATA QUALITY</div>
        </div>
        <div class="card">
            <div class="stat-value">${champion.cv_score ? (champion.cv_score * (champion.cv_score < 1 ? 100 : 1)).toFixed(1) : '—'}<span style="font-size:14px">${champion.cv_score && champion.cv_score < 1 ? '%' : ''}</span></div>
            <div class="stat-label">CHAMPION SCORE</div>
        </div>
    `;

    const industry = ctx.industry || {};
    document.getElementById('dashboardContext').innerHTML = `
        <div class="card-header">
            <div class="card-icon cyan">🏢</div>
            <div>
                <div class="card-title">Business Context</div>
                <div class="card-subtitle">Auto-detected from data signals</div>
            </div>
        </div>
        <div style="margin-bottom:12px">
            <span class="tag cyan">${industry.industry || 'General'}</span>
            <span class="tag purple" style="margin-left:6px">${industry.confidence || 0}% confidence</span>
        </div>
        <p style="font-size:12px;color:var(--text-secondary);margin-bottom:8px">
            <strong>Target:</strong> ${ctx.target_column || 'N/A'} 
            <span class="tag blue" style="margin-left:6px">${(ctx.problem_type || '').replace(/_/g, ' ')}</span>
        </p>
        <p style="font-size:12px;color:var(--text-secondary);margin-bottom:8px">
            <strong>Evidence:</strong> ${(industry.evidence || []).join(', ') || 'N/A'}
        </p>
        <div style="margin-top:12px">
            <p style="font-size:11px;color:var(--text-muted);margin-bottom:6px;font-weight:600">BUSINESS QUESTIONS THIS DATA CAN ANSWER:</p>
            ${(ctx.business_questions || []).map((q, i) =>
                `<p style="font-size:12px;color:var(--text-secondary);margin-bottom:4px">${i+1}. ${q}</p>`
            ).join('')}
        </div>
    `;

    document.getElementById('dashboardQuality').innerHTML = `
        <div class="card-header">
            <div class="card-icon green">✅</div>
            <div>
                <div class="card-title">Data Quality Score</div>
                <div class="card-subtitle">Multi-dimensional quality assessment</div>
            </div>
        </div>
        <div class="quality-gauge" style="margin-bottom:16px">
            <div class="gauge-circle">${quality.overall || 0}</div>
            <div class="gauge-label">Overall Readiness</div>
        </div>
        ${renderMetricBar('Completeness', quality.completeness || 0)}
        ${renderMetricBar('Consistency', quality.consistency || 0)}
        ${renderMetricBar('Accuracy', quality.accuracy || 0)}
        ${renderMetricBar('Uniqueness', quality.uniqueness || 0)}
    `;

    const xai = r.explainability || {};
    const board = xai.board_explanation || {};
    document.getElementById('dashboardExecutiveBrief').innerHTML = `
        <div class="card-header">
            <div class="card-icon purple">📋</div>
            <div>
                <div class="card-title">Executive Brief</div>
                <div class="card-subtitle">The single page a CEO needs</div>
            </div>
        </div>
        <p style="font-size:13px;color:var(--text-secondary);line-height:1.8">
            ${board.executive_summary || 'Complete the analysis to see the executive brief.'}
        </p>
        <div style="margin-top:16px;display:flex;gap:8px;flex-wrap:wrap">
            <span class="tag cyan">Champion: ${champion.model || 'N/A'}</span>
            <span class="tag green">Quality: ${quality.overall || 0}/100</span>
            <span class="tag purple">Industry: ${industry.industry || 'General'}</span>
        </div>
    `;
}

function renderMetricBar(label, value) {
    const color = value >= 80 ? 'var(--accent-green)' : value >= 60 ? 'var(--accent-orange)' : 'var(--accent-red)';
    return `
        <div class="metric-bar">
            <div class="metric-bar-label">${label}</div>
            <div class="metric-bar-track">
                <div class="metric-bar-fill" style="width:${value}%;background:${color}"></div>
            </div>
            <div class="metric-bar-value" style="color:${color}">${value}</div>
        </div>
    `;
}

function renderDataIntel(r) {
    const audit = r.audit || {};
    const quality = audit.data_quality_score || {};

    document.getElementById('qualityGauges').innerHTML = ['completeness', 'consistency', 'accuracy', 'uniqueness'].map(dim => `
        <div class="card" style="text-align:center">
            <div class="quality-gauge">
                <div class="gauge-circle">${quality[dim] || 0}</div>
                <div class="gauge-label">${dim}</div>
            </div>
        </div>
    `).join('');

    const profiles = audit.column_profiles || [];
    const roles = audit.column_roles || [];
    const roleMap = {};
    roles.forEach(r => roleMap[r.column] = r.role);

    document.getElementById('columnProfileTable').innerHTML = `
        <div class="card-header">
            <div class="card-icon blue">📊</div>
            <div>
                <div class="card-title">Column Intelligence Profile</div>
                <div class="card-subtitle">${profiles.length} columns analyzed</div>
            </div>
        </div>
        <div style="overflow-x:auto">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Column</th>
                        <th>Type</th>
                        <th>Missing %</th>
                        <th>Unique</th>
                        <th>ML Role</th>
                        <th>Quality</th>
                    </tr>
                </thead>
                <tbody>
                    ${profiles.map(p => {
                        const q = (audit.column_quality || []).find(c => c.column === p.name) || {};
                        return `<tr>
                            <td style="color:var(--text-primary);font-weight:500">${p.name}</td>
                            <td>${p.dtype}</td>
                            <td class="${p.missing_pct > 10 ? 'highlight' : ''}" style="${p.missing_pct > 10 ? 'color:var(--accent-red)' : ''}">${p.missing_pct}%</td>
                            <td>${p.unique_count}</td>
                            <td><span class="tag ${roleMap[p.name] === 'Target' ? 'cyan' : roleMap[p.name] === 'Feature' ? 'blue' : 'red'}">${roleMap[p.name] || 'Feature'}</span></td>
                            <td class="highlight">${q.overall || '—'}</td>
                        </tr>`;
                    }).join('')}
                </tbody>
            </table>
        </div>
    `;

    const warnings = audit.leakage_warnings || [];
    document.getElementById('leakageWarnings').innerHTML = `
        <div class="card-header">
            <div class="card-icon red">🔒</div>
            <div>
                <div class="card-title">Leakage & Integrity Check</div>
                <div class="card-subtitle">${warnings.length} warning(s) detected</div>
            </div>
        </div>
        ${warnings.length === 0 
            ? '<p style="font-size:13px;color:var(--accent-green)">✅ No leakage or integrity issues detected.</p>'
            : warnings.map(w => `
                <div class="risk-item">
                    <div class="risk-dot ${w.severity === 'critical' ? 'high' : 'medium'}"></div>
                    <div class="risk-content">
                        <h5>${w.column} — ${w.type.replace(/_/g, ' ')}</h5>
                        <p>${w.message}</p>
                    </div>
                </div>
            `).join('')}
    `;

    const signals = audit.signal_strength || [];
    document.getElementById('signalStrength').innerHTML = `
        <div class="card-header">
            <div class="card-icon orange">📡</div>
            <div>
                <div class="card-title">Business Signal Strength</div>
                <div class="card-subtitle">Pre-ML predictive value assessment</div>
            </div>
        </div>
        ${signals.map(s => `
            <div class="metric-bar">
                <div class="metric-bar-label">${s.feature}</div>
                <div class="metric-bar-track">
                    <div class="metric-bar-fill" style="width:${Math.min(100, s.score * 100)}%"></div>
                </div>
                <div class="metric-bar-value">
                    <span class="tag ${s.strength === 'HIGH' ? 'green' : s.strength === 'MEDIUM' ? 'orange' : 'red'}">${s.strength}</span>
                </div>
            </div>
        `).join('')}
    `;

    const prep = r.preprocessing || {};
    const log = prep.decision_log || [];
    document.getElementById('preprocessingLog').innerHTML = `
        <div class="card-header">
            <div class="card-icon purple">⚙️</div>
            <div>
                <div class="card-title">Preprocessing Decision Ledger</div>
                <div class="card-subtitle">${log.length} decisions made autonomously</div>
            </div>
        </div>
        <div style="overflow-x:auto">
            <table class="data-table">
                <thead>
                    <tr><th>Feature</th><th>Problem</th><th>Strategy</th><th>Reason</th></tr>
                </thead>
                <tbody>
                    ${log.map(l => `
                        <tr>
                            <td style="color:var(--text-primary);font-weight:500">${l.feature}</td>
                            <td>${l.problem}</td>
                            <td><span class="tag cyan">${l.strategy}</span></td>
                            <td>${l.reason}</td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        </div>
    `;
}

function renderEDA(r) {
    const charts = r.eda || [];
    const container = document.getElementById('edaCharts');

    if (charts.length === 0) {
        container.innerHTML = '<div class="empty-state"><div class="empty-icon">📈</div><h3>No charts available</h3><p>Upload a dataset to generate visualizations</p></div>';
        return;
    }

    container.innerHTML = charts.map((c, i) => `
        <div class="chart-card mb-20">
            <div class="chart-header">
                <div class="chart-headline">📊 ${c.title}</div>
                <div class="chart-description">🎯 ${c.headline}</div>
            </div>
            <div class="chart-body" id="edaChart${i}"></div>
            <div class="chart-footer">
                <div class="footer-item"><span class="footer-label">WHY:</span> ${c.why_it_matters}</div>
                <div class="footer-item"><span class="footer-label">ACTION:</span> ${c.action}</div>
            </div>
        </div>
    `).join('');

    charts.forEach((c, i) => {
        if (c.chart) {
            const chartData = c.chart;
            const layout = {
                ...chartData.layout,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { family: 'Inter', color: '#8888aa', size: 11 },
                margin: { t: 30, r: 20, b: 40, l: 50 },
                autosize: true,
            };
            Plotly.newPlot(`edaChart${i}`, chartData.data, layout, { responsive: true, displayModeBar: false });
        }
    });
}

function renderModels(r) {
    const automl = r.automl || {};
    const evaluation = r.evaluation || {};
    const leaderboard = evaluation.scored_leaderboard || automl.leaderboard || [];
    const champion = automl.champion || {};

    document.getElementById('modelLeaderboard').innerHTML = `
        <div class="card-header">
            <div class="card-icon cyan">🏆</div>
            <div>
                <div class="card-title">Model Competition Leaderboard</div>
                <div class="card-subtitle">${leaderboard.length} models trained and evaluated</div>
            </div>
        </div>
        ${leaderboard.map((m, i) => `
            <div class="leaderboard-row ${m.model === champion.model ? 'champion' : ''}">
                <div class="leaderboard-rank">${m.model === champion.model ? '🏆' : i + 1}</div>
                <div class="leaderboard-name">${m.model} ${m.status !== 'success' ? '<span class="tag red">FAILED</span>' : ''}</div>
                <div class="leaderboard-score">${m.cv_score?.toFixed(4) || '—'}</div>
                <div class="leaderboard-meta">±${m.cv_std?.toFixed(4) || '—'}</div>
                <div class="leaderboard-meta">${m.train_time || 0}s</div>
                ${m.business_value_score ? `<div class="leaderboard-meta"><span class="tag cyan">BVS: ${m.business_value_score}</span></div>` : ''}
            </div>
        `).join('')}
    `;

    const ensemble = automl.ensemble || {};
    document.getElementById('ensembleInfo').innerHTML = `
        <div class="card-header">
            <div class="card-icon purple">🔗</div>
            <div>
                <div class="card-title">Ensemble Architecture</div>
                <div class="card-subtitle">Combined model intelligence</div>
            </div>
        </div>
        ${ensemble.result
            ? `<p style="font-size:13px;color:var(--text-primary);margin-bottom:8px"><strong>Voting Ensemble</strong></p>
               <p style="font-size:12px;color:var(--text-secondary);margin-bottom:8px">CV Score: <span class="highlight">${ensemble.result.cv_score?.toFixed(4)}</span></p>
               <p style="font-size:12px;color:var(--text-secondary);margin-bottom:8px">Components:</p>
               ${(ensemble.result.components || []).map(c => `<span class="tag blue" style="margin-right:4px;margin-bottom:4px;display:inline-block">${c}</span>`).join('')}`
            : `<p style="font-size:12px;color:var(--text-muted)">${ensemble.error || 'Not available'}</p>`}
    `;

    const hpo = automl.hpo || {};
    document.getElementById('hpoInfo').innerHTML = `
        <div class="card-header">
            <div class="card-icon orange">🎯</div>
            <div>
                <div class="card-title">Hyperparameter Optimization</div>
                <div class="card-subtitle">Bayesian optimization via Optuna</div>
            </div>
        </div>
        ${hpo && hpo.optimized_score
            ? `<p style="font-size:12px;color:var(--text-secondary);margin-bottom:6px">Model: <strong>${hpo.model_name}</strong></p>
               <p style="font-size:12px;color:var(--text-secondary);margin-bottom:6px">Default: ${hpo.default_score?.toFixed(4)} → Optimized: <span class="highlight">${hpo.optimized_score?.toFixed(4)}</span></p>
               <p style="font-size:12px;color:var(--text-secondary);margin-bottom:6px">Gain: <span class="tag green">+${hpo.gain_pct?.toFixed(2)}%</span></p>
               <p style="font-size:12px;color:var(--text-secondary)">Trials: ${hpo.n_trials}</p>`
            : '<p style="font-size:12px;color:var(--text-muted)">HPO results not available</p>'}
    `;

    const features = r.features || {};
    const scorecard = features.feature_scorecard || [];
    document.getElementById('featureScorecard').innerHTML = `
        <div class="card-header">
            <div class="card-icon green">🧠</div>
            <div>
                <div class="card-title">Feature Intelligence Scorecard</div>
                <div class="card-subtitle">${features.total_features_after || 0} features after engineering</div>
            </div>
        </div>
        <div style="overflow-x:auto">
            <table class="data-table">
                <thead><tr><th>Feature</th><th>MI Score</th><th>Normalized</th><th>Decision</th></tr></thead>
                <tbody>
                    ${scorecard.map(f => `
                        <tr>
                            <td style="color:var(--text-primary);font-weight:500">${f.feature}</td>
                            <td class="highlight">${f.mi_score?.toFixed(4)}</td>
                            <td>${f.normalized?.toFixed(4)}</td>
                            <td><span class="tag ${f.decision === 'KEEP' ? 'green' : 'red'}">${f.decision}</span></td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        </div>
    `;
}

function renderChampion(r) {
    const automl = r.automl || {};
    const evaluation = r.evaluation || {};
    const champion = automl.champion || {};
    const metrics = evaluation.champion_metrics || {};
    const xai = r.explainability || {};

    document.getElementById('championBanner').innerHTML = `
        <div class="champion-banner">
            <div class="champion-trophy">🏆</div>
            <div class="champion-info">
                <h3>Champion: ${champion.model || 'N/A'}</h3>
                <div class="champion-score">
                    CV Score: ${champion.cv_score?.toFixed(4) || '—'} ± ${champion.cv_std?.toFixed(4) || '—'}
                    &nbsp; | &nbsp; Method: ${xai.method || 'N/A'}
                </div>
            </div>
        </div>
    `;

    const translations = metrics.business_translations || {};
    document.getElementById('championMetrics').innerHTML = `
        <div class="card-header">
            <div class="card-icon cyan">📈</div>
            <div>
                <div class="card-title">Business-Calibrated Metrics</div>
                <div class="card-subtitle">Every number translated to business impact</div>
            </div>
        </div>
        ${Object.entries(translations).map(([metric, translation]) => `
            <div style="margin-bottom:12px;padding:10px;border-radius:8px;background:rgba(255,255,255,0.02)">
                <div style="font-size:12px;font-weight:600;color:var(--accent-cyan);margin-bottom:2px;text-transform:uppercase">${metric}</div>
                <div style="font-size:20px;font-weight:700;font-family:'JetBrains Mono',monospace;color:var(--text-primary);margin-bottom:4px">${metrics[metric] || '—'}</div>
                <div style="font-size:11px;color:var(--text-secondary)">${translation}</div>
            </div>
        `).join('')}
    `;

    const board = xai.board_explanation || {};
    const factors = board.top_factors || [];
    document.getElementById('boardExplanation').innerHTML = `
        <div class="card-header">
            <div class="card-icon purple">🎯</div>
            <div>
                <div class="card-title">Board-Level Explanation</div>
                <div class="card-subtitle">For the C-Suite — no technical knowledge assumed</div>
            </div>
        </div>
        <p style="font-size:13px;color:var(--text-secondary);margin-bottom:16px;line-height:1.7">${board.executive_summary || ''}</p>
        ${factors.map(f => `
            ${renderMetricBar(f.factor, f.impact_pct)}
            <p style="font-size:11px;color:var(--text-muted);margin-bottom:12px;margin-left:112px">${f.meaning}</p>
        `).join('')}
    `;

    const impChart = xai.importance_chart || {};
    if (impChart.chart) {
        document.getElementById('importanceChart').innerHTML = `
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-headline">📊 ${impChart.title || 'Feature Importance'}</div>
                    <div class="chart-description">🎯 ${impChart.headline || ''}</div>
                </div>
                <div class="chart-body" id="importancePlot"></div>
                <div class="chart-footer">
                    <div class="footer-item"><span class="footer-label">WHY:</span> ${impChart.why_it_matters || ''}</div>
                    <div class="footer-item"><span class="footer-label">ACTION:</span> ${impChart.action || ''}</div>
                </div>
            </div>
        `;
        const layout = {
            ...impChart.chart.layout,
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { family: 'Inter', color: '#8888aa', size: 11 },
            margin: { t: 20, r: 20, b: 40, l: 120 },
            autosize: true,
        };
        Plotly.newPlot('importancePlot', impChart.chart.data, layout, { responsive: true, displayModeBar: false });
    }

    const anomaly = r.anomaly || {};
    const clf = anomaly.classification || {};
    document.getElementById('anomalyReport').innerHTML = `
        <div class="card-header">
            <div class="card-icon red">🔍</div>
            <div>
                <div class="card-title">Anomaly & Risk Intelligence</div>
                <div class="card-subtitle">Multi-layered anomaly detection results</div>
            </div>
        </div>
        <div class="grid-3" style="margin-bottom:16px">
            <div style="text-align:center">
                <div class="stat-value" style="font-size:20px">${anomaly.isolation_forest?.count || 0}</div>
                <div class="stat-label">Isolation Forest</div>
            </div>
            <div style="text-align:center">
                <div class="stat-value" style="font-size:20px">${anomaly.local_outlier_factor?.count || 0}</div>
                <div class="stat-label">LOF Anomalies</div>
            </div>
            <div style="text-align:center">
                <div class="stat-value" style="font-size:20px"><span class="tag ${clf.risk_level === 'HIGH' ? 'red' : clf.risk_level === 'MEDIUM' ? 'orange' : 'green'}">${clf.risk_level || 'N/A'}</span></div>
                <div class="stat-label">Risk Level</div>
            </div>
        </div>
        <p style="font-size:12px;color:var(--text-secondary)">${clf.recommendation || ''}</p>
    `;
}

function renderStrategy(r) {
    const strategy = r.strategy || {};

    const drivers = strategy.drivers || [];
    document.getElementById('driverHierarchy').innerHTML = `
        <div class="card-header">
            <div class="card-icon cyan">📊</div>
            <div>
                <div class="card-title">Driver Hierarchy — What Moves the Needle</div>
                <div class="card-subtitle">Top controllable factors ranked by impact</div>
            </div>
        </div>
        ${drivers.map(d => `
            <div class="metric-bar">
                <div class="metric-bar-label" style="width:140px">#${d.rank} ${d.feature}</div>
                <div class="metric-bar-track">
                    <div class="metric-bar-fill" style="width:${d.impact_pct}%"></div>
                </div>
                <div class="metric-bar-value">${d.impact_pct}%</div>
            </div>
            <p style="font-size:11px;color:var(--text-muted);margin-bottom:12px;margin-left:152px">⚡ ${d.action}</p>
        `).join('')}
    `;

    const segments = strategy.segments || [];
    document.getElementById('segmentAnalysis').innerHTML = `
        <div class="card-header">
            <div class="card-icon purple">👥</div>
            <div>
                <div class="card-title">Entity Intelligence Segmentation</div>
                <div class="card-subtitle">Strategic archetypes with recommended actions</div>
            </div>
        </div>
        <div style="overflow-x:auto">
            <table class="data-table">
                <thead><tr><th>Segment</th><th>Size</th><th>Target Rate</th><th>Strategy</th></tr></thead>
                <tbody>
                    ${segments.map(s => `
                        <tr>
                            <td style="color:var(--text-primary);font-weight:500">${s.name}</td>
                            <td>${s.size_pct}%</td>
                            <td><span class="tag blue">${s.target_rate}</span></td>
                            <td><span class="tag cyan">${s.strategy}</span></td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        </div>
    `;

    const risks = strategy.risk_register || [];
    document.getElementById('riskRegister').innerHTML = `
        <div class="card-header">
            <div class="card-icon red">⚠️</div>
            <div>
                <div class="card-title">Business Risk Register</div>
                <div class="card-subtitle">${risks.length} risks identified with mitigations</div>
            </div>
        </div>
        ${risks.map(r => `
            <div class="risk-item">
                <div class="risk-dot ${r.probability?.toLowerCase() || 'medium'}"></div>
                <div class="risk-content">
                    <h5>${r.risk} <span class="tag ${r.probability === 'HIGH' ? 'red' : r.probability === 'MEDIUM' ? 'orange' : 'green'}">${r.probability}</span></h5>
                    <p>${r.impact}</p>
                    <div class="mitigation">→ ${r.mitigation}</div>
                </div>
            </div>
        `).join('')}
    `;

    const recs = strategy.recommendations || {};
    const horizons = [
        { key: 'horizon_1', title: '🚀 HORIZON 1 — Execute Now (0–30 days)', color: 'var(--accent-cyan)' },
        { key: 'horizon_2', title: '📋 HORIZON 2 — Plan & Pilot (1–6 months)', color: 'var(--accent-purple)' },
        { key: 'horizon_3', title: '🔮 HORIZON 3 — Transform (6+ months)', color: 'var(--accent-blue)' },
    ];

    document.getElementById('recommendations').innerHTML = horizons.map(h => `
        <div class="mb-20">
            <div class="horizon-title" style="color:${h.color}">${h.title}</div>
            ${(recs[h.key] || []).map(rec => `
                <div class="rec-card mb-16">
                    <h4>${rec.what}</h4>
                    <div class="rec-field"><span class="rec-field-label">WHY:</span><span class="rec-field-value">${rec.why}</span></div>
                    <div class="rec-field"><span class="rec-field-label">HOW:</span><span class="rec-field-value">${rec.how}</span></div>
                    <div class="rec-field"><span class="rec-field-label">OWNER:</span><span class="rec-field-value">${rec.owner}</span></div>
                    <div class="rec-field"><span class="rec-field-label">TIMELINE:</span><span class="rec-field-value">${rec.timeline}</span></div>
                    <div class="rec-field"><span class="rec-field-label">OUTCOME:</span><span class="rec-field-value">${rec.outcome}</span></div>
                    <div class="rec-field"><span class="rec-field-label">METRIC:</span><span class="rec-field-value">${rec.metric}</span></div>
                    <div class="rec-field"><span class="rec-field-label">RISK:</span><span class="rec-field-value">${rec.risk}</span></div>
                </div>
            `).join('')}
        </div>
    `).join('');

    const blueprint = strategy.production_blueprint || {};
    const packaging = blueprint.model_packaging || {};
    const monitoring = blueprint.monitoring || {};
    document.getElementById('productionBlueprint').innerHTML = `
        <div class="card-header">
            <div class="card-icon green">🏗️</div>
            <div>
                <div class="card-title">Production Deployment Blueprint</div>
                <div class="card-subtitle">MLOps architecture for production deployment</div>
            </div>
        </div>
        <div class="grid-2">
            <div>
                <p style="font-size:12px;font-weight:600;color:var(--accent-cyan);margin-bottom:8px">MODEL PACKAGING</p>
                <p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">Format: ${packaging.format || 'N/A'}</p>
                <p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">SLA: ${packaging.performance_sla || 'N/A'}</p>
                <p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">Architecture: ${blueprint.serving_architecture || 'N/A'}</p>
            </div>
            <div>
                <p style="font-size:12px;font-weight:600;color:var(--accent-cyan);margin-bottom:8px">MONITORING STACK</p>
                <p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">Data Drift: ${monitoring.data_drift || 'N/A'}</p>
                <p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">Concept Drift: ${monitoring.concept_drift || 'N/A'}</p>
                <p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">Business: ${monitoring.business_metrics || 'N/A'}</p>
            </div>
        </div>
        <div style="margin-top:16px">
            <p style="font-size:12px;font-weight:600;color:var(--accent-cyan);margin-bottom:8px">RETRAINING TRIGGERS</p>
            ${(blueprint.retraining_triggers || []).map(t =>
                `<p style="font-size:11px;color:var(--text-secondary);margin-bottom:4px">• ${t}</p>`
            ).join('')}
            <p style="font-size:11px;color:var(--accent-orange);margin-top:8px">Rollback: ${blueprint.rollback_protocol || 'N/A'}</p>
        </div>
    `;
}

function initChat() {
    const input = document.getElementById('chatInput');
    const btn = document.getElementById('chatSendBtn');

    btn.addEventListener('click', sendChat);
    input.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendChat();
    });
}

async function sendChat() {
    const input = document.getElementById('chatInput');
    const messages = document.getElementById('chatMessages');
    const question = input.value.trim();

    if (!question) return;

    messages.innerHTML += `
        <div class="chat-message user">
            <div class="chat-avatar">U</div>
            <div class="chat-bubble">${escapeHtml(question)}</div>
        </div>
    `;
    input.value = '';
    messages.scrollTop = messages.scrollHeight;

    try {
        const response = await fetch(`${API_BASE}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question }),
        });
        const data = await response.json();

        messages.innerHTML += `
            <div class="chat-message assistant">
                <div class="chat-avatar">B</div>
                <div class="chat-bubble">${formatMarkdown(data.answer)}</div>
            </div>
        `;
    } catch (e) {
        messages.innerHTML += `
            <div class="chat-message assistant">
                <div class="chat-avatar">B</div>
                <div class="chat-bubble" style="color:var(--accent-red)">Connection error. Please check if the server is running.</div>
            </div>
        `;
    }

    messages.scrollTop = messages.scrollHeight;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatMarkdown(text) {
    if (!text) return '';
    return text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>');
}

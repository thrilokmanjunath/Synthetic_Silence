document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('analyze-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    const loadingOverlay = document.getElementById('loading-overlay');
    const resultsPanel = document.getElementById('results-panel');
    const loadingText = document.getElementById('loading-text');

    const loadingStages = [
        "Initializing SAE models...",
        "Extracting atomic verifiable claims...",
        "Harvesting external evidence from OpenAlex...",
        "Calculating topological isolation...",
        "Detecting mathematical knowledge voids..."
    ];

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const prompt = document.getElementById('prompt').value;
        const response = document.getElementById('response').value;

        // UI State: Loading
        analyzeBtn.disabled = true;
        resultsPanel.style.display = 'none';
        loadingOverlay.style.display = 'block';
        resultsPanel.innerHTML = '';
        
        // Cycle loading text for dynamic feel
        let stageIdx = 0;
        const interval = setInterval(() => {
            stageIdx = (stageIdx + 1) % loadingStages.length;
            loadingText.innerText = loadingStages[stageIdx];
        }, 3000);

        try {
            const apiRes = await fetch('/api/v1/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt, response, model_name: 'test-model' })
            });
            
            if (!apiRes.ok) throw new Error('API request failed');
            
            const data = await apiRes.json();
            renderResults(data);
            
        } catch (error) {
            console.error(error);
            resultsPanel.innerHTML = `<div class="void-alert" style="border-left-color: var(--primary-color)"><div class="void-title"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Error</div><div class="void-desc">Check backend console. Did you set GEMINI_API_KEY?</div></div>`;
            resultsPanel.style.display = 'flex';
        } finally {
            clearInterval(interval);
            loadingOverlay.style.display = 'none';
            analyzeBtn.disabled = false;
        }
    });

    function renderResults(data) {
        if (!data.claims || data.claims.length === 0) {
            resultsPanel.innerHTML = `<p style="color: var(--text-secondary)">No verifiable claims extracted.</p>`;
            resultsPanel.style.display = 'flex';
            return;
        }

        const template = document.getElementById('claim-template');
        
        data.claims.forEach(claim => {
            const clone = template.content.cloneNode(true);
            
            clone.querySelector('.claim-type').textContent = claim.claim_type;
            clone.querySelector('.claim-text').textContent = claim.text;
            
            // Render Evidence
            const evContainer = clone.querySelector('.evidence-list');
            if (claim.evidence && claim.evidence.length > 0) {
                claim.evidence.forEach(ev => {
                    const el = document.createElement('div');
                    el.className = 'evidence-item';
                    el.innerHTML = `
                        ${ev.snippet.substring(0, 100)}...
                        <a href="${ev.url || '#'}" target="_blank"><i class="fa-solid fa-external-link-alt"></i> Source</a>
                    `;
                    evContainer.appendChild(el);
                });
            } else {
                evContainer.innerHTML = '<p style="color: var(--text-secondary); font-size: 0.8rem;">No literature found.</p>';
            }

            // Render Void
            const voidContainer = clone.querySelector('.void-section');
            if (claim.knowledge_void) {
                voidContainer.innerHTML = `
                    <h5><i class="fa-solid fa-biohazard"></i> Knowledge Void Detected</h5>
                    <div class="void-alert">
                        <div class="void-title"><i class="fa-solid fa-radiation"></i> Mathematical Hallucination</div>
                        <div class="void-desc">${claim.knowledge_void.void_description}</div>
                        <div class="void-metrics">
                            <span>MSE: ${claim.knowledge_void.sae_reconstruction_error.toFixed(4)}</span>
                            <span>Isolation: ${claim.knowledge_void.isolation_score.toFixed(4)}</span>
                        </div>
                    </div>
                `;
            } else {
                voidContainer.innerHTML = `
                    <h5><i class="fa-solid fa-check-circle"></i> Verification Status</h5>
                    <div class="evidence-item" style="border-left-color: var(--success-color); background: rgba(16, 185, 129, 0.1);">
                        <strong>Verified.</strong> No topological void detected. Claim successfully reconstructed from reality manifold.
                    </div>
                `;
            }

            resultsPanel.appendChild(clone);
        });

        resultsPanel.style.display = 'flex';
        // Add a slight fade-in animation
        resultsPanel.style.animation = 'fadeIn 0.5s ease forwards';
    }
});

const API_BASE = '';

class AgentFramework {
    constructor() {
        this.agents = [];
        this.pipelines = [];
        this.runs = [];
        this.monitoring = null;
        this.tools = [];
        this.canvasNodes = [];
        this.selectedNode = null;
    }

    async init() {
        await this.loadAgents();
        await this.loadPipelines();
        await this.loadTools();
        await this.loadMonitoring();
        this.setupEventListeners();
        this.initializePipelineCanvas();
    }

    async loadAgents() {
        try {
            const response = await fetch(`${API_BASE}/api/agents`);
            const data = await response.json();
            this.agents = data.agents || [];
            this.renderAgents();
        } catch (error) {
            console.error('Failed to load agents:', error);
        }
    }

    renderAgents() {
        const container = document.getElementById('agents-grid');
        if (!container) return;

        container.innerHTML = this.agents.map(agent => `
            <div class="agent-card" data-id="${agent.id}">
                <h3>${agent.name}</h3>
                <div class="agent-role">${agent.role}</div>
                <div class="agent-instructions">${this.truncate(agent.instructions, 100)}</div>
                <div class="agent-model">Model: ${agent.model || 'default'}</div>
                <div class="agent-actions">
                    <button class="btn-secondary edit-agent-btn" data-id="${agent.id}">Edit</button>
                    <button class="btn-secondary delete-agent-btn" data-id="${agent.id}">Delete</button>
                </div>
            </div>
        `).join('');

        container.querySelectorAll('.edit-agent-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.openAgentModal(parseInt(btn.dataset.id));
            });
        });

        container.querySelectorAll('.delete-agent-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.deleteAgent(parseInt(btn.dataset.id));
            });
        });
    }

    truncate(text, length) {
        if (!text) return '';
        return text.length > length ? text.substring(0, length) + '...' : text;
    }

    async loadTools() {
        try {
            const response = await fetch(`${API_BASE}/api/tools`);
            const data = await response.json();
            this.tools = data.tools || [];
            this.renderToolsCheckboxes();
        } catch (error) {
            console.error('Failed to load tools:', error);
            this.tools = ['bash', 'python', 'file_read', 'file_write', 'search'];
            this.renderToolsCheckboxes();
        }
    }

    renderToolsCheckboxes() {
        const container = document.getElementById('agent-tools');
        if (!container) return;

        container.innerHTML = this.tools.map(tool => `
            <label class="tool-checkbox">
                <input type="checkbox" name="tools" value="${tool}">
                ${tool}
            </label>
        `).join('');
    }

    async loadPipelines() {
        try {
            const response = await fetch(`${API_BASE}/api/agents/pipelines`);
            const data = await response.json();
            this.pipelines = data.pipelines || [];
            this.renderPipelines();
        } catch (error) {
            console.error('Failed to load pipelines:', error);
        }
    }

    renderPipelines() {
        const container = document.getElementById('pipelines-list');
        if (!container) return;

        container.innerHTML = this.pipelines.map(pipeline => `
            <div class="pipeline-item" data-id="${pipeline.id}">
                <h4>${pipeline.name}</h4>
                <p>${pipeline.description || 'No description'}</p>
                <div class="pipeline-stats">
                    ${this.getPipelineStepsCount(pipeline)} steps
                </div>
            </div>
        `).join('');

        container.querySelectorAll('.pipeline-item').forEach(item => {
            item.addEventListener('click', () => {
                this.loadPipelineIntoCanvas(parseInt(item.dataset.id));
            });
        });
    }

    getPipelineStepsCount(pipeline) {
        const definition = pipeline.definition || {};
        return definition.steps?.length || 0;
    }

    loadPipelineIntoCanvas(pipelineId) {
        const pipeline = this.pipelines.find(p => p.id === pipelineId);
        if (!pipeline) return;

        const canvas = document.getElementById('pipeline-canvas');
        if (!canvas) return;

        canvas.innerHTML = '';

        const definition = pipeline.definition || {};
        const nodes = definition.nodes || [];
        const edges = definition.edges || [];

        nodes.forEach(node => {
            this.createCanvasNode(node, canvas);
        });

        this.drawEdges(edges, canvas);
    }

    createCanvasNode(nodeData, canvas) {
        const node = document.createElement('div');
        node.className = `canvas-node ${nodeData.type || 'agent'}`;
        node.style.left = `${nodeData.position?.x || 100}px`;
        node.style.top = `${nodeData.position?.y || 100}px`;
        node.innerHTML = `
            <div class="node-icon">${this.getNodeIcon(nodeData.type)}</div>
            <div class="node-title">${nodeData.name || nodeData.id}</div>
            <div class="node-type">${nodeData.type || 'agent'}</div>
        `;
        node.dataset.nodeId = nodeData.id;
        node.draggable = true;

        node.addEventListener('dragstart', (e) => {
            e.dataTransfer.setData('nodeId', nodeData.id);
        });

        node.addEventListener('click', () => {
            this.selectNode(nodeData.id);
        });

        canvas.appendChild(node);
    }

    getNodeIcon(type) {
        const icons = {
            agent: '🤖',
            tool: '🔧',
            condition: '⚡',
            input: '📥',
            output: '📤'
        };
        return icons[type] || '📦';
    }

    drawEdges(edges, canvas) {
        edges.forEach(edge => {
            const fromNode = canvas.querySelector(`[data-node-id="${edge.from}"]`);
            const toNode = canvas.querySelector(`[data-node-id="${edge.to}"]`);

            if (fromNode && toNode) {
                const fromRect = fromNode.getBoundingClientRect();
                const toRect = toNode.getBoundingClientRect();
                const canvasRect = canvas.getBoundingClientRect();

                const x1 = fromRect.left + fromRect.width / 2 - canvasRect.left;
                const y1 = fromRect.top + fromRect.height / 2 - canvasRect.top;
                const x2 = toRect.left + toRect.width / 2 - canvasRect.left;
                const y2 = toRect.top + toRect.height / 2 - canvasRect.top;

                const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
                svg.style.position = 'absolute';
                svg.style.left = '0';
                svg.style.top = '0';
                svg.style.width = '100%';
                svg.style.height = '100%';
                svg.style.pointerEvents = 'none';

                const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
                line.setAttribute('x1', x1);
                line.setAttribute('y1', y1);
                line.setAttribute('x2', x2);
                line.setAttribute('y2', y2);
                line.setAttribute('stroke', '#6366f1');
                line.setAttribute('stroke-width', '2');

                if (edge.label) {
                    const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
                    text.setAttribute('x', (x1 + x2) / 2);
                    text.setAttribute('y', (y1 + y2) / 2 - 10);
                    text.setAttribute('fill', '#a1a1aa');
                    text.setAttribute('font-size', '12');
                    text.textContent = edge.label;
                    svg.appendChild(text);
                }

                svg.appendChild(line);
                canvas.appendChild(svg);
            }
        });
    }

    initializePipelineCanvas() {
        const canvas = document.getElementById('pipeline-canvas');
        if (!canvas) return;

        const nodeTemplates = document.querySelectorAll('.node-template');
        nodeTemplates.forEach(template => {
            template.addEventListener('dragstart', (e) => {
                e.dataTransfer.setData('nodeType', template.dataset.type);
            });
        });

        canvas.addEventListener('dragover', (e) => {
            e.preventDefault();
        });

        canvas.addEventListener('drop', (e) => {
            e.preventDefault();
            const nodeType = e.dataTransfer.getData('nodeType');
            const nodeId = e.dataTransfer.getData('nodeId');

            if (nodeType) {
                const rect = canvas.getBoundingClientRect();
                const x = e.clientX - rect.left - 50;
                const y = e.clientY - rect.top - 25;

                this.addNodeToCanvas({
                    id: `node_${Date.now()}`,
                    type: nodeType,
                    name: `${nodeType} node`,
                    position: { x, y }
                }, canvas);
            }
        });

        canvas.addEventListener('mousedown', (e) => {
            if (e.target === canvas) {
                this.deselectNode();
            }
        });
    }

    addNodeToCanvas(nodeData, canvas) {
        this.createCanvasNode(nodeData, canvas);
    }

    selectNode(nodeId) {
        this.selectedNode = nodeId;
        document.querySelectorAll('.canvas-node').forEach(n => n.classList.remove('selected'));
        document.querySelector(`[data-node-id="${nodeId}"]`)?.classList.add('selected');
        this.showNodeProperties(nodeId);
    }

    deselectNode() {
        this.selectedNode = null;
        document.querySelectorAll('.canvas-node').forEach(n => n.classList.remove('selected'));
        this.clearPropertiesPanel();
    }

    showNodeProperties(nodeId) {
        const container = document.getElementById('pipeline-properties-content');
        if (!container) return;

        container.innerHTML = `
            <div class="property-group">
                <label>Node ID</label>
                <input type="text" id="prop-node-id" value="${nodeId}" readonly>
            </div>
            <div class="property-group">
                <label>Name</label>
                <input type="text" id="prop-node-name" value="">
            </div>
            <div class="property-group">
                <label>Type</label>
                <select id="prop-node-type">
                    <option value="agent">Agent</option>
                    <option value="tool">Tool</option>
                    <option value="condition">Condition</option>
                    <option value="input">Input</option>
                    <option value="output">Output</option>
                </select>
            </div>
            <div class="property-group">
                <label>Instructions</label>
                <textarea id="prop-node-instructions" rows="3"></textarea>
            </div>
            <div class="property-group">
                <label>Model</label>
                <select id="prop-node-model"></select>
            </div>
        `;

        const modelSelect = document.getElementById('prop-node-model');
        if (modelSelect && window.app) {
            modelSelect.innerHTML = window.app.models.map(m => 
                `<option value="${m}">${m}</option>`
            ).join('');
        }
    }

    clearPropertiesPanel() {
        const container = document.getElementById('pipeline-properties-content');
        if (container) {
            container.innerHTML = '<p class="placeholder-text">Select a node to edit properties</p>';
        }
    }

    async loadMonitoring() {
        try {
            const response = await fetch(`${API_BASE}/api/monitoring`);
            this.monitoring = await response.json();
            this.renderMonitoring();
        } catch (error) {
            console.error('Failed to load monitoring:', error);
        }
    }

    renderMonitoring() {
        if (!this.monitoring) return;

        const overview = this.monitoring.overview || {};
        
        document.getElementById('stat-total-runs').textContent = overview.total_runs || 0;
        document.getElementById('stat-active-runs').textContent = overview.active_runs || 0;
        document.getElementById('stat-success-rate').textContent = 
            `${(overview.success_rate || 0).toFixed(1)}%`;
        document.getElementById('stat-avg-duration').textContent = 
            `${Math.round(overview.avg_duration_ms || 0)}ms`;

        const modelsStatus = document.getElementById('models-status');
        if (modelsStatus) {
            const models = this.monitoring.available_models || {};
            modelsStatus.innerHTML = Object.entries(models).map(([role, model]) => `
                <div class="model-item">
                    <span class="model-role">${role.toUpperCase()}</span>
                    <span class="model-name">${model}</span>
                </div>
            `).join('');
        }

        const runsList = document.getElementById('recent-runs-list');
        if (runsList) {
            const runs = this.monitoring.recent_runs || [];
            runsList.innerHTML = runs.map(run => `
                <div class="run-item" data-id="${run.id}">
                    <div class="run-header">
                        <span class="run-id">Run #${run.id}</span>
                        <span class="run-status ${run.status}">${run.status}</span>
                    </div>
                    <div class="run-time">${this.formatDateTime(run.started_at)}</div>
                </div>
            `).join('');

            runsList.querySelectorAll('.run-item').forEach(item => {
                item.addEventListener('click', () => {
                    this.showRunDetails(parseInt(item.dataset.id));
                });
            });
        }
    }

    formatDateTime(dateStr) {
        if (!dateStr) return '';
        const date = new Date(dateStr);
        return date.toLocaleString();
    }

    async showRunDetails(runId) {
        try {
            const response = await fetch(`${API_BASE}/api/runs/${runId}`);
            const run = await response.json();
            
            const content = document.getElementById('run-details-content');
            if (content) {
                content.innerHTML = `
                    <div class="run-summary">
                        <h3>Run #${run.id}</h3>
                        <p><strong>Status:</strong> <span class="run-status ${run.status}">${run.status}</span></p>
                        <p><strong>Started:</strong> ${this.formatDateTime(run.started_at)}</p>
                        <p><strong>Finished:</strong> ${this.formatDateTime(run.finished_at)}</p>
                        ${run.error_message ? `<p class="error-message"><strong>Error:</strong> ${run.error_message}</p>` : ''}
                    </div>
                    <div class="run-metrics">
                        <h3>Metrics</h3>
                        ${this.renderMetrics(run.metrics)}
                    </div>
                    <div class="run-logs">
                        <h3>Logs</h3>
                        ${this.renderLogs(run.logs)}
                    </div>
                `;
            }

            document.getElementById('run-details-modal').classList.add('active');
        } catch (error) {
            console.error('Failed to load run details:', error);
        }
    }

    renderMetrics(metrics) {
        if (!metrics) return '<p>No metrics available</p>';
        
        return `
            <div class="metrics-grid">
                <div class="metric-item">
                    <span class="metric-label">Total Steps</span>
                    <span class="metric-value">${metrics.total_steps || 0}</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Successful</span>
                    <span class="metric-value">${metrics.successful_steps || 0}</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Failed</span>
                    <span class="metric-value">${metrics.failed_steps || 0}</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Total Tokens</span>
                    <span class="metric-value">${metrics.total_tokens || 0}</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Duration</span>
                    <span class="metric-value">${Math.round(metrics.total_duration_ms || 0)}ms</span>
                </div>
            </div>
        `;
    }

    renderLogs(logs) {
        if (!logs || logs.length === 0) return '<p>No logs available</p>';
        
        return logs.map(log => `
            <div class="log-entry">
                <div class="log-timestamp">${this.formatDateTime(log.timestamp)}</div>
                <div class="log-event">${log.event}</div>
                ${log.model ? `<div class="log-model">Model: ${log.model}</div>` : ''}
            </div>
        `).join('');
    }

    setupEventListeners() {
        const createAgentBtn = document.getElementById('create-agent-btn');
        const createPipelineBtn = document.getElementById('create-pipeline-btn');
        const saveAgentBtn = document.getElementById('save-agent-btn');
        const savePipelineBtn = document.getElementById('save-pipeline-btn');
        const refreshMonitoringBtn = document.getElementById('refresh-monitoring-btn');
        const addPipelineStepBtn = document.getElementById('add-pipeline-step-btn');

        if (createAgentBtn) {
            createAgentBtn.addEventListener('click', () => this.openAgentModal());
        }

        if (createPipelineBtn) {
            createPipelineBtn.addEventListener('click', () => this.openPipelineModal());
        }

        if (saveAgentBtn) {
            saveAgentBtn.addEventListener('click', () => this.saveAgent());
        }

        if (savePipelineBtn) {
            savePipelineBtn.addEventListener('click', () => this.savePipeline());
        }

        if (refreshMonitoringBtn) {
            refreshMonitoringBtn.addEventListener('click', () => this.loadMonitoring());
        }

        if (addPipelineStepBtn) {
            addPipelineStepBtn.addEventListener('click', () => this.addPipelineStep());
        }
    }

    openAgentModal(agentId = null) {
        const modal = document.getElementById('agent-modal');
        const title = document.getElementById('agent-modal-title');
        
        if (!modal) return;

        document.getElementById('agent-id').value = agentId || '';
        document.getElementById('agent-name').value = '';
        document.getElementById('agent-role').value = 'brain';
        document.getElementById('agent-instructions').value = '';

        const modelSelect = document.getElementById('agent-model');
        if (modelSelect && window.app) {
            modelSelect.innerHTML = window.app.models.map(m => 
                `<option value="${m}">${m}</option>`
            ).join('');
        }

        document.querySelectorAll('#agent-tools input[type="checkbox"]').forEach(cb => {
            cb.checked = false;
        });

        if (agentId) {
            const agent = this.agents.find(a => a.id === agentId);
            if (agent) {
                title.textContent = 'Edit Agent';
                document.getElementById('agent-name').value = agent.name;
                document.getElementById('agent-role').value = agent.role;
                document.getElementById('agent-instructions').value = agent.instructions || '';
                document.getElementById('agent-model').value = agent.model || '';

                if (agent.tools) {
                    agent.tools.forEach(tool => {
                        const checkbox = document.querySelector(`#agent-tools input[value="${tool}"]`);
                        if (checkbox) checkbox.checked = true;
                    });
                }
            }
        } else {
            title.textContent = 'Create Agent';
        }

        modal.classList.add('active');
    }

    async saveAgent() {
        const agentId = document.getElementById('agent-id').value;
        const agentData = {
            name: document.getElementById('agent-name').value,
            role: document.getElementById('agent-role').value,
            instructions: document.getElementById('agent-instructions').value,
            model: document.getElementById('agent-model').value,
            tools: Array.from(document.querySelectorAll('#agent-tools input:checked')).map(cb => cb.value)
        };

        try {
            if (agentId) {
                await fetch(`${API_BASE}/api/agents/${agentId}`, {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(agentData)
                });
            } else {
                await fetch(`${API_BASE}/api/agents`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(agentData)
                });
            }

            await this.loadAgents();
            document.getElementById('agent-modal').classList.remove('active');
        } catch (error) {
            console.error('Failed to save agent:', error);
        }
    }

    async deleteAgent(agentId) {
        if (!confirm('Are you sure you want to delete this agent?')) return;

        try {
            await fetch(`${API_BASE}/api/agents/${agentId}`, {
                method: 'DELETE'
            });
            await this.loadAgents();
        } catch (error) {
            console.error('Failed to delete agent:', error);
        }
    }

    openPipelineModal(pipelineId = null) {
        const modal = document.getElementById('pipeline-modal');
        const title = document.getElementById('pipeline-modal-title');
        
        if (!modal) return;

        document.getElementById('pipeline-id').value = pipelineId || '';
        document.getElementById('pipeline-name').value = '';
        document.getElementById('pipeline-description').value = '';
        document.getElementById('pipeline-steps').innerHTML = '';

        if (pipelineId) {
            const pipeline = this.pipelines.find(p => p.id === pipelineId);
            if (pipeline) {
                title.textContent = 'Edit Pipeline';
                document.getElementById('pipeline-name').value = pipeline.name;
                document.getElementById('pipeline-description').value = pipeline.description || '';

                const steps = pipeline.definition?.steps || [];
                steps.forEach(step => this.addPipelineStep(step));
            }
        } else {
            title.textContent = 'Create Pipeline';
        }

        modal.classList.add('active');
    }

    addPipelineStep(stepData = null) {
        const container = document.getElementById('pipeline-steps');
        const stepIndex = container.children.length;

        const stepHtml = `
            <div class="pipeline-step-item" data-index="${stepIndex}">
                <h4>Step ${stepIndex + 1}</h4>
                <input type="text" class="step-id" placeholder="Step ID" value="${stepData?.id || ''}">
                <input type="text" class="step-name" placeholder="Name" value="${stepData?.name || ''}">
                <select class="step-role">
                    <option value="brain" ${stepData?.role === 'brain' ? 'selected' : ''}>Brain</option>
                    <option value="coder" ${stepData?.role === 'coder' ? 'selected' : ''}>Coding</option>
                    <option value="vision" ${stepData?.role === 'vision' ? 'selected' : ''}>Vision</option>
                </select>
                <textarea class="step-instructions" rows="2" placeholder="Instructions">${stepData?.instructions || ''}</textarea>
                <button class="remove-step">Remove</button>
            </div>
        `;

        const temp = document.createElement('div');
        temp.innerHTML = stepHtml;
        const stepEl = temp.firstElementChild;
        stepEl.querySelector('.remove-step').addEventListener('click', () => {
            stepEl.remove();
        });

        container.appendChild(stepEl);
    }

    async savePipeline() {
        const pipelineId = document.getElementById('pipeline-id').value;
        const stepItems = document.querySelectorAll('.pipeline-step-item');

        const steps = [];
        stepItems.forEach((item, index) => {
            steps.push({
                id: item.querySelector('.step-id').value || `step_${index + 1}`,
                name: item.querySelector('.step-name').value || `Step ${index + 1}`,
                role: item.querySelector('.step-role').value,
                instructions: item.querySelector('.step-instructions').value,
                tools: []
            });
        });

        const definition = {
            steps: steps,
            nodes: steps.map((step, i) => ({
                id: step.id,
                type: step.role === 'coder' ? 'agent' : step.role,
                name: step.name,
                position: { x: 100 + i * 200, y: 150 }
            })),
            edges: steps.slice(0, -1).map((step, i) => ({
                from: step.id,
                to: steps[i + 1].id,
                label: 'next'
            }))
        };

        const pipelineData = {
            name: document.getElementById('pipeline-name').value,
            description: document.getElementById('pipeline-description').value,
            definition: definition
        };

        try {
            if (pipelineId) {
                await fetch(`${API_BASE}/api/agents/pipelines/${pipelineId}`, {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(pipelineData)
                });
            } else {
                await fetch(`${API_BASE}/api/agents/pipelines`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(pipelineData)
                });
            }

            await this.loadPipelines();
            document.getElementById('pipeline-modal').classList.remove('active');
        } catch (error) {
            console.error('Failed to save pipeline:', error);
        }
    }

    async runPipeline(pipelineId, inputData = '') {
        try {
            const response = await fetch(`${API_BASE}/api/pipelines/run`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ pipeline_id: pipelineId, input_data: inputData })
            });
            const result = await response.json();
            await this.loadMonitoring();
            return result;
        } catch (error) {
            console.error('Failed to run pipeline:', error);
            throw error;
        }
    }
}

const agentFramework = new AgentFramework();
document.addEventListener('DOMContentLoaded', () => agentFramework.init());

export default AgentFramework;
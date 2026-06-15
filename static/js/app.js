const API_BASE = '';

class App {
    constructor() {
        this.conversations = [];
        this.currentConversation = null;
        this.messages = [];
        this.settings = {};
        this.models = [];
        this.isStreaming = false;
    }

    async init() {
        await this.loadSettings();
        await this.loadModels();
        await this.loadConversations();
        this.setupEventListeners();
        this.setupTabNavigation();
        this.setupModalManager();
    }

    async loadSettings() {
        try {
            const response = await fetch(`${API_BASE}/api/settings`);
            this.settings = await response.json();
        } catch (error) {
            console.error('Failed to load settings:', error);
        }
    }

    async loadModels() {
        try {
            const response = await fetch(`${API_BASE}/api/models`);
            const data = await response.json();
            this.models = data.models || [];
            this.updateModelSelects();
        } catch (error) {
            console.error('Failed to load models:', error);
        }
    }

    updateModelSelects() {
        const selects = [
            'setting-default-model',
            'setting-brain-model',
            'setting-coding-model',
            'setting-vision-model',
            'agent-model'
        ];

        selects.forEach(selectId => {
            const select = document.getElementById(selectId);
            if (select) {
                const currentValue = select.value;
                select.innerHTML = this.models.map(m => 
                    `<option value="${m}">${m}</option>`
                ).join('');
                if (currentValue && this.models.includes(currentValue)) {
                    select.value = currentValue;
                }
            }
        });
    }

    async loadConversations() {
        try {
            const response = await fetch(`${API_BASE}/api/conversations`);
            const data = await response.json();
            this.conversations = data.conversations || [];
            this.renderConversationsList();
        } catch (error) {
            console.error('Failed to load conversations:', error);
        }
    }

    renderConversationsList() {
        const container = document.getElementById('conversations-list');
        if (!container) return;

        container.innerHTML = this.conversations.map(conv => `
            <div class="conversation-item ${conv.id === this.currentConversation ? 'active' : ''}" 
                 data-id="${conv.id}">
                <div class="conversation-title">${conv.title || 'New Chat'}</div>
                <div class="conversation-date">${this.formatDate(conv.updated_at)}</div>
            </div>
        `).join('');

        container.querySelectorAll('.conversation-item').forEach(item => {
            item.addEventListener('click', () => {
                this.selectConversation(parseInt(item.dataset.id));
            });
        });
    }

    formatDate(dateStr) {
        if (!dateStr) return '';
        const date = new Date(dateStr);
        return date.toLocaleDateString();
    }

    async selectConversation(id) {
        this.currentConversation = id;
        try {
            const response = await fetch(`${API_BASE}/api/conversations/${id}`);
            const conversation = await response.json();
            this.messages = conversation.messages || [];
            this.renderMessages();
            this.renderConversationsList();
        } catch (error) {
            console.error('Failed to load conversation:', error);
        }
    }

    renderMessages() {
        const container = document.getElementById('chat-messages');
        if (!container) return;

        container.innerHTML = this.messages.map(msg => `
            <div class="message ${msg.role}">
                <div class="message-content">${this.escapeHtml(msg.content)}</div>
            </div>
        `).join('');

        container.scrollTop = container.scrollHeight;
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    async createNewConversation() {
        try {
            const response = await fetch(`${API_BASE}/api/conversations`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title: 'New Chat' })
            });
            const conversation = await response.json();
            this.conversations.unshift(conversation);
            this.currentConversation = conversation.id;
            this.messages = [];
            this.renderConversationsList();
            this.renderMessages();
        } catch (error) {
            console.error('Failed to create conversation:', error);
        }
    }

    async sendMessage(content) {
        if (!content.trim() || this.isStreaming) return;

        if (!this.currentConversation) {
            await this.createNewConversation();
        }

        this.messages.push({ role: 'user', content });
        this.renderMessages();

        const input = document.getElementById('chat-input');
        input.value = '';
        input.style.height = 'auto';

        const assistantMsg = document.createElement('div');
        assistantMsg.className = 'message assistant';
        assistantMsg.innerHTML = '<div class="message-content"></div>';
        document.getElementById('chat-messages').appendChild(assistantMsg);
        const msgContent = assistantMsg.querySelector('.message-content');

        this.isStreaming = true;

        try {
            const response = await fetch(`${API_BASE}/api/chat/stream`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message: content,
                    conversation_id: this.currentConversation,
                    model: this.settings.default_model
                })
            });

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let fullResponse = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                const text = decoder.decode(value);
                const lines = text.split('\n');

                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        try {
                            const data = JSON.parse(line.slice(6));
                            if (data.chunk) {
                                fullResponse += data.chunk;
                                msgContent.textContent = fullResponse;
                                document.getElementById('chat-messages').scrollTop = 
                                    document.getElementById('chat-messages').scrollHeight;
                            }
                        } catch (e) {}
                    }
                }
            }

            this.messages.push({ role: 'assistant', content: fullResponse });
            await this.saveConversation();

        } catch (error) {
            console.error('Failed to send message:', error);
            msgContent.textContent = 'Error: Failed to get response';
        }

        this.isStreaming = false;
    }

    async saveConversation() {
        if (!this.currentConversation) return;

        try {
            await fetch(`${API_BASE}/api/conversations/${this.currentConversation}`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ messages: this.messages })
            });
        } catch (error) {
            console.error('Failed to save conversation:', error);
        }
    }

    setupEventListeners() {
        const chatInput = document.getElementById('chat-input');
        const sendBtn = document.getElementById('send-btn');
        const newChatBtn = document.getElementById('new-chat-btn');
        const settingsBtn = document.getElementById('settings-btn');

        if (chatInput) {
            chatInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    this.sendMessage(chatInput.value);
                }
            });

            chatInput.addEventListener('input', () => {
                chatInput.style.height = 'auto';
                chatInput.style.height = Math.min(chatInput.scrollHeight, 200) + 'px';
            });
        }

        if (sendBtn) {
            sendBtn.addEventListener('click', () => {
                this.sendMessage(chatInput.value);
            });
        }

        if (newChatBtn) {
            newChatBtn.addEventListener('click', () => this.createNewConversation());
        }

        if (settingsBtn) {
            settingsBtn.addEventListener('click', () => {
                document.getElementById('settings-modal').classList.add('active');
            });
        }

        this.setupSettingsListeners();
    }

    setupSettingsListeners() {
        const saveBtn = document.getElementById('save-settings-btn');
        if (saveBtn) {
            saveBtn.addEventListener('click', () => this.saveSettings());
        }

        const settingsTabs = document.querySelectorAll('.settings-tab');
        settingsTabs.forEach(tab => {
            tab.addEventListener('click', () => {
                const tabName = tab.dataset.settingsTab;
                document.querySelectorAll('.settings-tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.settings-panel').forEach(p => p.classList.remove('active'));
                tab.classList.add('active');
                document.getElementById(`${tabName}-settings`).classList.add('active');
            });
        });
    }

    async saveSettings() {
        const updates = {};

        const fields = [
            'theme', 'font-size', 'stream',
            'default-model', 'brain-model', 'coding-model', 'vision-model',
            'ollama-url', 'monitoring-enabled', 'log-level', 'max-tokens'
        ];

        fields.forEach(field => {
            const input = document.getElementById(`setting-${field.replace(/([A-Z])/g, '-$1').toLowerCase()}`);
            if (input) {
                if (input.type === 'checkbox') {
                    updates[field] = input.checked;
                } else {
                    updates[field] = input.value;
                }
            }
        });

        try {
            await fetch(`${API_BASE}/api/settings`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updates)
            });

            await this.loadSettings();
            document.getElementById('settings-modal').classList.remove('active');
        } catch (error) {
            console.error('Failed to save settings:', error);
        }
    }

    setupTabNavigation() {
        const tabs = document.querySelectorAll('.nav-tab, .tool-item');
        tabs.forEach(tab => {
            tab.addEventListener('click', () => {
                const tabName = tab.dataset.tab;
                if (!tabName) return;
                
                document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                
                // If it's a nav-tab, add active class
                if (tab.classList.contains('nav-tab')) {
                    tab.classList.add('active');
                } else {
                    // Find the corresponding nav-tab and make it active
                    const navTab = document.querySelector(`.nav-tab[data-tab="${tabName}"]`);
                    if (navTab) navTab.classList.add('active');
                }
                
                const targetSection = document.getElementById(`${tabName}-section`);
                if (targetSection) targetSection.classList.add('active');
            });
        });
    }

    setupModalManager() {
        document.querySelectorAll('.modal-close').forEach(btn => {
            btn.addEventListener('click', () => {
                btn.closest('.modal').classList.remove('active');
            });
        });

        document.querySelectorAll('.modal').forEach(modal => {
            modal.addEventListener('click', (e) => {
                if (e.target === modal) {
                    modal.classList.remove('active');
                }
            });
        });
    }
}

const app = new App();
document.addEventListener('DOMContentLoaded', () => app.init());

export default App;
/**
 * Frontend JavaScript for RAG Input Prediction App
 */

// Configuration
const API_BASE_URL = window.location.origin + '/api';
const MAX_DISPLAY_TEXTS = 20;

// State
let savedTexts = [];
let currentText = '';

// DOM Elements
const textInput = document.getElementById('textInput');
const predictBtn = document.getElementById('predictBtn');
const saveBtn = document.getElementById('saveBtn');
const useContextCheckbox = document.getElementById('useContext');
const loadingIndicator = document.getElementById('loadingIndicator');
const suggestionsPanel = document.getElementById('suggestionsPanel');
const suggestionsList = document.getElementById('suggestionsList');
const contextPanel = document.getElementById('contextPanel');
const contextList = document.getElementById('contextList');
const messageArea = document.getElementById('messageArea');
const savedTextsList = document.getElementById('historyList');
const totalTextsEl = document.getElementById('totalTexts');
const indexSizeEl = document.getElementById('indexSize');

// Initialize app
async function init() {
    console.log('Initializing app...');

    // Load stats
    await loadStats();

    // Load saved texts from database
    await loadSavedTexts();

    // Setup event listeners
    setupEventListeners();

    console.log('App initialized');
}

// Setup event listeners
function setupEventListeners() {
    predictBtn.addEventListener('click', handlePredict);
    saveBtn.addEventListener('click', handleSave);

    textInput.addEventListener('input', () => {
        const hasText = textInput.value.trim().length > 0;
        predictBtn.disabled = !hasText;
    });

    // Enable real-time prediction (optional - debounced)
    let debounceTimer;
    textInput.addEventListener('input', () => {
        clearTimeout(debounceTimer);
        const text = textInput.value.trim();

        if (text.length > 5) {
            debounceTimer = setTimeout(() => {
                // Auto-predict after 1 second of no typing
                // handlePredict();
            }, 1000);
        }
    });
}

// Load statistics
async function loadStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/stats`);
        const data = await response.json();

        totalTextsEl.textContent = data.total_texts;
        indexSizeEl.textContent = data.index_size;
    } catch (error) {
        console.error('Failed to load stats:', error);
    }
}

// Handle predict button click
async function handlePredict() {
    const text = textInput.value.trim();

    if (!text) {
        showMessage('テキストを入力してください', 'error');
        return;
    }

    // Show loading
    setLoading(true);
    hideSuggestions();
    hideContext();
    hideMessage();

    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text: text,
                num_suggestions: 3,
                use_context: useContextCheckbox.checked
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        // Display suggestions
        displaySuggestions(data.suggestions);

        // Display context if available
        if (data.context_used && data.context_used.length > 0) {
            displayContext(data.context_used);
        }

        // Enable save button
        saveBtn.disabled = false;

    } catch (error) {
        console.error('Prediction failed:', error);
        showMessage('予測に失敗しました: ' + error.message, 'error');
    } finally {
        setLoading(false);
    }
}

// Handle save button click
async function handleSave() {
    const text = textInput.value.trim();

    if (!text) {
        showMessage('保存するテキストがありません', 'error');
        return;
    }

    try {
        const response = await fetch(`${API_BASE_URL}/save`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text: text
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        showMessage('✅ ' + data.message, 'success');

        // Reload stats and saved texts
        await loadStats();
        await loadSavedTexts();

        // Clear input
        textInput.value = '';
        saveBtn.disabled = true;
        hideSuggestions();
        hideContext();

    } catch (error) {
        console.error('Save failed:', error);
        showMessage('保存に失敗しました: ' + error.message, 'error');
    }
}

// Display suggestions
function displaySuggestions(suggestions) {
    if (!suggestions || suggestions.length === 0) {
        showMessage('予測候補が生成できませんでした', 'error');
        return;
    }

    suggestionsList.innerHTML = '';

    suggestions.forEach((suggestion, index) => {
        const item = document.createElement('div');
        item.className = 'suggestion-item';
        item.innerHTML = `
            <span class="suggestion-number">${index + 1}</span>
            <span class="suggestion-text">${escapeHtml(suggestion)}</span>
        `;

        // Click to use suggestion
        item.addEventListener('click', () => {
            textInput.value = suggestion;
            saveBtn.disabled = false;
            showMessage('候補を適用しました。必要に応じて編集して保存してください。', 'success');
        });

        suggestionsList.appendChild(item);
    });

    suggestionsPanel.style.display = 'block';
}

// Display context
function displayContext(contexts) {
    if (!contexts || contexts.length === 0) {
        return;
    }

    contextList.innerHTML = '';

    contexts.forEach(context => {
        const item = document.createElement('div');
        item.className = 'context-item';
        item.textContent = context;
        contextList.appendChild(item);
    });

    contextPanel.style.display = 'block';
}

// Load saved texts from database
async function loadSavedTexts() {
    try {
        const response = await fetch(`${API_BASE_URL}/texts`);
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        savedTexts = data.texts;

        // Display saved texts
        displaySavedTexts();
    } catch (error) {
        console.error('Failed to load saved texts:', error);
    }
}

// Display saved texts
function displaySavedTexts() {
    if (!savedTexts || savedTexts.length === 0) {
        savedTextsList.innerHTML = '<p class="empty-state">まだ保存された文章がありません</p>';
        return;
    }

    savedTextsList.innerHTML = '';

    // Limit display to MAX_DISPLAY_TEXTS
    const textsToDisplay = savedTexts.slice(0, MAX_DISPLAY_TEXTS);

    textsToDisplay.forEach((item) => {
        const textItem = document.createElement('div');
        textItem.className = 'history-item';
        textItem.innerHTML = `
            <div style="font-weight: 600; margin-bottom: 5px;">${escapeHtml(item.text)}</div>
            <div style="font-size: 0.85rem; color: #666;">
                ID: ${item.id}
            </div>
        `;

        // Click to load text into input
        textItem.addEventListener('click', () => {
            textInput.value = item.text;
            saveBtn.disabled = false;
            showMessage('保存済み文章を読み込みました', 'success');
        });

        textItem.style.cursor = 'pointer';
        savedTextsList.appendChild(textItem);
    });

    // Show total count if there are more texts
    if (savedTexts.length > MAX_DISPLAY_TEXTS) {
        const moreInfo = document.createElement('p');
        moreInfo.className = 'empty-state';
        moreInfo.textContent = `他 ${savedTexts.length - MAX_DISPLAY_TEXTS} 件の保存済み文章`;
        savedTextsList.appendChild(moreInfo);
    }
}

// UI Helper functions
function setLoading(isLoading) {
    loadingIndicator.style.display = isLoading ? 'flex' : 'none';
    predictBtn.disabled = isLoading;
    saveBtn.disabled = isLoading;
}

function hideSuggestions() {
    suggestionsPanel.style.display = 'none';
}

function hideContext() {
    contextPanel.style.display = 'none';
}

function showMessage(message, type = 'success') {
    messageArea.textContent = message;
    messageArea.className = `message-area ${type}`;
    messageArea.style.display = 'block';

    // Auto-hide after 5 seconds
    setTimeout(() => {
        hideMessage();
    }, 5000);
}

function hideMessage() {
    messageArea.style.display = 'none';
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Initialize app when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}

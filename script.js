// Elementos do DOM
const textInput = document.getElementById('textInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultContainer = document.getElementById('resultContainer');
const errorContainer = document.getElementById('errorContainer');

// URL da API
const API_URL = 'http://127.0.0.1:8000/predict';

// Evento de clique no botão
analyzeBtn.addEventListener('click', analyzeSentiment);

// Permitir análise com Enter (Ctrl+Enter para quebrar linha)
textInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.ctrlKey) {
        analyzeSentiment();
    }
});

async function analyzeSentiment() {
    const text = textInput.value.trim();
    
    // Validação de entrada
    if (!text) {
        showError('Por favor, digite um texto para análise.');
        return;
    }
    
    // Ocultar mensagens anteriores
    hideMessages();
    
    // Mudar estado do botão
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Analisando...';
    analyzeBtn.classList.add('loading');
    
    try {
        // Fazer requisição para a API
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: text })
        });
        
        if (!response.ok) {
            throw new Error(`Erro HTTP: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Exibir resultado
        displayResult(data);
        
    } catch (error) {
        console.error('Erro:', error);
        
        // Mensagens de erro específicas
        if (error.message.includes('Failed to fetch') || error.message === 'NetworkError when attempting to fetch resource.') {
            showError('Não foi possível conectar à API. Verifique se o servidor está rodando em http://127.0.0.1:8000');
        } else {
            showError(`Erro ao analisar o texto: ${error.message}`);
        }
    } finally {
        // Restaurar estado do botão
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = 'Analisar';
        analyzeBtn.classList.remove('loading');
    }
}

function displayResult(data) {
    const { label, confidence, class_id } = data;
    
    // Formatar confiança em porcentagem
    const confidencePercent = (confidence * 100).toFixed(1);
    
    // Determinar a classe CSS baseada no label
    let cssClass = '';
    let labelText = label;
    
    if (label === 'Hate Speech') {
        cssClass = 'hate-speech';
        labelText = '🚨 Discurso de Ódio';
    } else if (label === 'Offensive Language') {
        cssClass = 'offensive-language';
        labelText = '⚠️ Linguagem Ofensiva';
    } else if (label === 'Neutral') {
        cssClass = 'neutral';
        labelText = '✅ Neutro';
    }
    
    // Atualizar o conteúdo
    resultContainer.className = `result-container ${cssClass}`;
    resultContainer.querySelector('.result-label').textContent = labelText;
    resultContainer.querySelector('.result-confidence').textContent = `Confiança: ${confidencePercent}%`;
    
    // Mostrar resultado
    resultContainer.classList.remove('hidden');
}

function showError(message) {
    errorContainer.querySelector('.error-message').textContent = message;
    errorContainer.classList.remove('hidden');
}

function hideMessages() {
    resultContainer.classList.add('hidden');
    errorContainer.classList.add('hidden');
}

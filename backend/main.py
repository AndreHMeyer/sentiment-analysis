import re
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import logging

# Configuração de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Inicializar FastAPI
app = FastAPI(
    title="Hate Speech Detection API",
    description="API para detecção de discurso de ódio usando modelo BERT",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite todas as origens
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos os métodos (GET, POST, etc)
    allow_headers=["*"],  # Permite todos os headers
)

# Mapeamento das classes
CLASS_LABELS = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neutral"
}

# Modelo e Tokenizer
model = None
tokenizer = None
device = None

# Schema de entrada
class TextInput(BaseModel):
    text: str

# Schema de saída
class PredictionOutput(BaseModel):
    label: str
    confidence: float
    class_id: int


def clean_text(text: str) -> str:
    """
    Função de limpeza de texto (pré-processamento).
    Remove URLs, menções, hashtags e normaliza o texto.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+', '', text)
    text = re.sub(r'\#', '', text)
    text = re.sub(r'&amp;', 'and', text)
    return text


@app.on_event("startup")
async def load_model():
    """
    Carrega o modelo e tokenizer na inicialização do servidor.
    Usa GPU se disponível, caso contrário usa CPU.
    """
    global model, tokenizer, device
    
    try:
        logger.info("Carregando modelo...")
        
        # Definir dispositivo (GPU ou CPU)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Dispositivo selecionado: {device}")
        
        # Caminho do modelo
        model_path = "./nome_do_modelo"  # Substitua pelo caminho correto do modelo
        
        # Carregar tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        logger.info("Tokenizer carregado com sucesso!")
        
        # Carregar modelo
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.to(device)
        model.eval()  # Modo de avaliação (desabilita dropout, etc)
        logger.info("Modelo carregado com sucesso!")
        
    except Exception as e:
        logger.error(f"Erro ao carregar modelo: {str(e)}")
        raise


@app.get("/")
async def root():
    """
    Endpoint raiz para verificar se a API está funcionando.
    """
    return {
        "message": "Hate Speech Detection API está online!",
        "status": "running",
        "device": str(device),
        "model_loaded": model is not None
    }


@app.get("/health")
async def health_check():
    """
    Endpoint de health check.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "device": str(device)
    }


@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: TextInput):
    """
    Endpoint principal de predição.
    Recebe um texto e retorna a classificação (Hate Speech, Offensive Language ou Neutral).
    """
    try:
        # Validar entrada
        if not input_data.text or not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Texto vazio não é permitido")
        
        # Limpar o texto
        cleaned_text = clean_text(input_data.text)
        logger.info(f"Texto original: {input_data.text[:50]}...")
        logger.info(f"Texto limpo: {cleaned_text[:50]}...")
        
        # Tokenizar o texto
        inputs = tokenizer(
            cleaned_text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Mover inputs para o mesmo dispositivo do modelo
        inputs = {key: val.to(device) for key, val in inputs.items()}
        
        # Fazer predição sem calcular gradientes
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Aplicar softmax para obter probabilidades
            probabilities = torch.softmax(logits, dim=-1)
            
            # Obter a classe predita e a confiança
            confidence, predicted_class = torch.max(probabilities, dim=-1)
            
            # Converter para valores Python
            class_id = predicted_class.item()
            confidence_value = confidence.item()
            label = CLASS_LABELS[class_id]
        
        logger.info(f"Predição: {label} (confiança: {confidence_value:.4f})")
        
        # Retornar resultado
        return PredictionOutput(
            label=label,
            confidence=confidence_value,
            class_id=class_id
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro ao processar a requisição: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

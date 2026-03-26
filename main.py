import os
import torch
import numpy as np
from flask import Flask, request, jsonify
from decord import VideoReader, cpu
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification

app = Flask(__name__)

# Configurações
UPLOAD_FOLDER = 'uploads'
MODEL_PATH = "./modelo_libras_final"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Carregar modelo e processador globalmente para evitar lentidão em cada requisição
print("Carregando modelo...")
processor = VideoMAEImageProcessor.from_pretrained(MODEL_PATH)
model = VideoMAEForVideoClassification.from_pretrained(MODEL_PATH)
model.eval() # Modo de inferência

def process_video_frames(video_path):
    """Extrai 16 frames do vídeo de forma uniforme."""
    container = VideoReader(video_path, ctx=cpu(0))
    indices = np.linspace(0, len(container) - 1, 16).astype(int)
    frames = [container[i].asnumpy() for i in indices]
    return frames


@app.route('/')
def home():
    
    return "Flask rodando"

@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({"error": "Nenhum vídeo enviado"}), 400
    
    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({"error": "Nome de arquivo inválido"}), 400

    # Salva temporariamente o vídeo enviado
    video_path = os.path.join(UPLOAD_FOLDER, video_file.filename)
    video_file.save(video_path)

    try:
        # 1. Processar frames
        frames = process_video_frames(video_path)
        
        # 2. Preparar Tensores
        inputs = processor(list(frames), return_tensors="pt")

        # 3. Inferência
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            predicted_label_id = logits.argmax(-1).item()

        # 4. Resultado
        sinal_detectado = model.config.id2label[predicted_label_id]
        
        return jsonify({
            "status": "success",
            "sinal": sinal_detectado.upper(),
            "label_id": predicted_label_id
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
    finally:
        # Remove o arquivo após o processamento para não encher o disco
        if os.path.exists(video_path):
            os.remove(video_path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
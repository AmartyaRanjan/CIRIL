import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from app.core.config import Config
import time

class ASREngine:
    def __init__(self):
        self.models = {}
        self.processors = {}
        # Pre-load default model (Hindi)
        self.models = {}
        self.processors = {}
        
        # Pre-load core models (Hindi & English) to save startup time/RAM 
        # Others will be loaded on demand if memory permits or swapped
        # For now, let's load just Hi and En initially
        self.load_model("hi", Config.LANG_MODELS["hi"])
        self.load_model("en", Config.LANG_MODELS["en"]) 

    def load_model(self, lang, model_id):
        print(f"Loading ASR Model for {lang}: {model_id}...")
        try:
            processor = Wav2Vec2Processor.from_pretrained(model_id)
            model = Wav2Vec2ForCTC.from_pretrained(model_id)
            
            # Quantization
            model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            model.eval()
            
            self.models[lang] = model
            self.processors[lang] = processor
            print(f"Loaded {lang}.")
        except Exception as e:
            print(f"Error loading {lang}: {e}")

    def transcribe(self, audio_input, lang="hi"):
        """
        Transcribes audio. 
        Args:
            audio_input: float32 numpy array
            lang: 'hi' or 'en' (or whatever maps to loaded models)
        """
        if len(audio_input) == 0:
            return ""
        
        # Fallback to 'hi' if lang not found
        # Lazy Loading Logic
        if lang not in self.models:
            print(f"Language '{lang}' model not in memory.")
            if lang in Config.LANG_MODELS:
                print(f"Loading '{lang}' model dynamically...")
                self.load_model(lang, Config.LANG_MODELS[lang])
            else:
                print(f"Language '{lang}' not supported in Config. Using default.")
                lang = Config.DEFAULT_LANG

        processor = self.processors[lang]
        model = self.models[lang]
        
        inputs = processor(audio_input, sampling_rate=Config.SAMPLE_RATE, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            logits = model(inputs.input_values).logits
        
        predicted_ids = torch.argmax(logits, dim=-1)
        
        # Calculate confidence (avg logit of predicted tokens)
        # Note: simplistic confidence measure
        probs = torch.nn.functional.softmax(logits, dim=-1)
        conf_scores = torch.max(probs, dim=-1).values
        avg_conf = torch.mean(conf_scores).item()

        transcription = processor.batch_decode(predicted_ids)[0]
        # Debug raw
        # print(f"DEBUG: Raw: '{transcription}'")

        # Fix Spacing for Indic models (often use | as space)
        # If the string contains |, we treat | as space and remove other spaces
        # If it doesn't, it might be space-separated chars (common in some tokenizers)
        
        cleaned = transcription.replace("<s>", "").replace("</s>", "")
        if "|" in cleaned:
             # 'k|a|m|a|l' -> 'kamal' ? No, usually 'word|word'
             # If it's character based with | as space: 'word | word'
             # Let's assume standard Vakyansh: 
             cleaned = cleaned.replace(" ", "") # Remove char spacing if any
             cleaned = cleaned.replace("|", " ") # Replace boundary with space
        else:
             # If no pipes, it might be raw chars. 
             # Check if it looks like spaced chars: "क र न ा"
             # Heuristic: if avg word length is 1, join it?
             # For now, let's just strip and normalize.
             cleaned = " ".join(cleaned.split())

        return cleaned.lower(), avg_conf

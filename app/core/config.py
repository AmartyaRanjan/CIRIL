import os

class Config:
    # Audio Settings
    SAMPLE_RATE = 16000
    CHUNK_SIZE = 512  # 32ms
    VAD_THRESHOLD = 0.5
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    
    # Model IDs (HuggingFace)
    LID_MODEL_ID = "speechbrain/lang-id-voxlingua107-ecapa"
    
    # Language Code Mapping (speechbrain return -> HF model ID)
    # Available mapped languages
    LANG_MODELS = {
        "hi": "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
        "en": "facebook/wav2vec2-large-960h-lv60-self", # Upgraded to Large (Self-Training) for better accuracy
        "bn": "Harveenchadha/vakyansh-wav2vec2-bengali-bnm-200", 
        "gu": "Harveenchadha/vakyansh-wav2vec2-gujarati-gnm-100", 
        "mr": "Harveenchadha/vakyansh-wav2vec2-marathi-mrm-100", 
        "kn": "Harveenchadha/vakyansh-wav2vec2-kannada-knm-560", 
        "te": "Harveenchadha/vakyansh-wav2vec2-telugu-tem-100", 
        "ta": "Harveenchadha/vakyansh-wav2vec2-tamil-tam-250", 
        "ml": "Harveenchadha/vakyansh-wav2vec2-malayalam-mlm-8",
        "as": "Harveenchadha/vakyansh-wav2vec2-assamese-asm-8",
        "hi-en": "ujs/hinglish-asr", # Hinglish
        # "or": "Harveenchadha/vakyansh-wav2vec2-odia-orm-100", # Odia (optional, not strictly requested but good to have)
    }
    
    # Fallback
    DEFAULT_LANG = "hi"
    
    # System
    CPU_THREADS = 4
    DEVICE = "cpu"

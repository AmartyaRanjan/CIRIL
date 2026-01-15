import os
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from app.core.config import Config
from app.model.lid import LanguageID

def download_all():
    print("------------------------------------------------")
    print("       Initializing Bulk Model Download         ")
    print("------------------------------------------------")
    
    # 1. Download LID
    print(f"\n[1/11] Checking LID Model: {Config.LID_MODEL_ID}")
    try:
        lid = LanguageID()
        print("   -> OK")
    except Exception as e:
        print(f"   -> FAILED: {e}")

    # 2. Download ASR Models
    total = len(Config.LANG_MODELS)
    for i, (lang, model_id) in enumerate(Config.LANG_MODELS.items()):
        print(f"\n[{i+2}/{total+1}] Checking ASR Model for '{lang}': {model_id}")
        try:
            print("   -> Downloading/Loading Processor...")
            processor = Wav2Vec2Processor.from_pretrained(model_id)
            print("   -> Downloading/Loading Model...")
            model = Wav2Vec2ForCTC.from_pretrained(model_id)
            print("   -> OK")
        except Exception as e:
            print(f"   -> FAILED: {e}")
            
    print("\n------------------------------------------------")
    print("              Download Complete                 ")
    print("------------------------------------------------")

if __name__ == "__main__":
    download_all()

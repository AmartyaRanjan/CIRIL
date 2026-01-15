import torch
import torchaudio

# Monkeypatch for torchaudio >= 2.1 compatibility with older SpeechBrain versions
if not hasattr(torchaudio, "list_audio_backends"):
    def _list_audio_backends():
        return ["soundfile"] # Assume soundfile is available
    torchaudio.list_audio_backends = _list_audio_backends
from speechbrain.inference.classifiers import EncoderClassifier
from app.core.config import Config
import os

class LanguageID:
    def __init__(self):
        self.model_id = Config.LID_MODEL_ID
        print(f"Loading LID Model: {self.model_id}...")
        # Savedir to cache model
        save_dir = os.path.join(Config.MODELS_DIR, "lid_model")
        
        try:
            self.classifier = EncoderClassifier.from_hparams(
                source=self.model_id, 
                savedir=save_dir,
                run_opts={"device": Config.DEVICE}
            )
            print("LID Model loaded.")
        except Exception as e:
            print(f"Failed to load LID model: {e}")
            self.classifier = None

    def detect(self, audio_array):
        """
        Detect language from audio array (float32).
        Returns: language label (e.g., 'hi', 'en')
        """
        if self.classifier is None:
            return "unknown"
            
        # Convert numpy to torch
        signal = torch.tensor(audio_array).float()
        # Add batch dim
        signal = signal.unsqueeze(0)
        
        # Classify
        prediction = self.classifier.classify_batch(signal)
        # prediction[3] is a list of best hypotheses
        lang_label = prediction[3][0]
        
        return lang_label

if __name__ == "__main__":
    lid = LanguageID()
    # Dummy audio
    dummy = torch.randn(16000 * 3).numpy()
    print(f"Detected: {lid.detect(dummy)}")

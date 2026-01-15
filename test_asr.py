from app.model.asr import ASREngine
import numpy as np
import time

def test_asr():
    print("Initializing ASR Engine...")
    start_time = time.time()
    asr = ASREngine()
    print(f"Initialization took {time.time() - start_time:.2f}s")

    # Generate dummy audio (silence/noise) just to check forward pass
    # 3 seconds of random noise
    audio = np.random.uniform(-0.5, 0.5, 16000 * 3).astype(np.float32)
    
    print("Running inference...")
    start_time = time.time()
    text = asr.transcribe(audio)
    duration = time.time() - start_time
    
    print(f"Inference took {duration:.2f}s for 3s of audio.")
    print(f"Result (likely garbage for noise): {text}")

if __name__ == "__main__":
    test_asr()

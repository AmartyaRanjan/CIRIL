import torch
import numpy as np

class VADDetector:
    def __init__(self, threshold=0.5, sampling_rate=16000):
        self.model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                           model='silero_vad',
                                           force_reload=False,
                                           onnx=False) # Start with Torch for simplicity, can switch to ONNX
        
        self.get_speech_timestamps, _, self.read_audio, _, _ = utils
        self.threshold = threshold
        self.sampling_rate = sampling_rate
        self.model.eval()

    def detect(self, audio_chunk):
        """
        Detects if speech is present in the chunk.
        Args:
            audio_chunk (np.ndarray): Tensor or numpy array of audio.
        Returns:
            float: probability of speech
        """
        if isinstance(audio_chunk, np.ndarray):
            audio_chunk = torch.tensor(audio_chunk, dtype=torch.float32)
        
        # Audio must be shaped (1, N) or (N,)
        if len(audio_chunk.shape) == 1:
            audio_chunk = audio_chunk.unsqueeze(0)

        with torch.no_grad():
            speech_prob = self.model(audio_chunk, self.sampling_rate).item()
        
        return speech_prob

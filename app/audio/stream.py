import sounddevice as sd
import numpy as np
import queue
import sys
from app.core.config import Config

class AudioStream:
    def __init__(self):
        self.rate = Config.SAMPLE_RATE
        self.chunk_size = Config.CHUNK_SIZE
        self.queue = queue.Queue()
        self.active = False
        self.stream = None

    def callback(self, indata, frames, time, status):
        """This is called (from a separate thread) for each audio block."""
        if status:
            print(status, file=sys.stderr)
        self.queue.put(indata.copy())

    def start(self):
        self.active = True
        self.stream = sd.InputStream(samplerate=self.rate,
                                     channels=1,
                                     blocksize=self.chunk_size,
                                     callback=self.callback)
        self.stream.start()

    def stop(self):
        self.active = False
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def generator(self):
        while self.active:
            try:
                # Get all available chunks to reduce latency
                chunk = self.queue.get(timeout=1.0)
                yield chunk.flatten()
            except queue.Empty:
                pass

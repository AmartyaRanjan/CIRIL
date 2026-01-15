# CIRIL: Real-Time Indic Speech-to-Text

CIRIL is a real-time, multi-lingual Speech-to-Text (STT) system optimized for CPU usage. It supports English and 9+ Indic languages including Hindi, Bengali, Gujarati, Marathi, and more.

## Features
- **Real-Time Transcription**: Low-latency streaming ASR.
- **Wake Word Activation**: Starts listening only when you say **"Hello Dextora"**.
- **Multi-Lingual Support**: Automatically detects and switches between languages.
- **CPU Optimized**: Runs efficiently on standard CPUs without requiring a GPU.

## Supported Languages
- 🇺🇸 English
- 🇮🇳 Hindi (and Hinglish)
- 🇧🇩 Bengali
- 🦁 Gujarati
- 🚩 Marathi
- 🥥 Kannada
- 🌶️ Telugu
- 🛕 Tamil
- 🌴 Malayalam
- ☕ Assamese

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/CIRIL.git
    cd CIRIL
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: You may need to install [PyTorch](https://pytorch.org/get-started/locally/) manually depending on your OS.*

4.  **Download Models:**
    Run the download script to fetch all necessary models from Hugging Face.
    ```bash
    python download_models.py
    ```

## Usage

Run the main application:
```bash
python main.py
```

### Controls
- **Wake Up**: Say **"Hello Dextora"** to start transcribing.
- **Stop**: Press `Ctrl+C` to exit.

The system will wait for **4 seconds** of silence before processing your speech to ensure full sentences are captured.

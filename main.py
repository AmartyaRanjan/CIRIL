import sys
import time
import numpy as np
import colorama
from colorama import Fore, Style
from app.audio.stream import AudioStream
from app.audio.vad import VADDetector
from app.model.asr import ASREngine
from app.model.lid import LanguageID
from app.core.config import Config

def main():
    colorama.init()
    print(Fore.CYAN + "Initializing Real-time Indic STT (Multi-lingual)..." + Style.RESET_ALL)
    
    # Init modules
    try:
        vad = VADDetector(threshold=Config.VAD_THRESHOLD)
        print("Initializing models (this may take a moment)...")
        asr = ASREngine() 
        lid = LanguageID()
        stream = AudioStream()
    except Exception as e:
        print(Fore.RED + f"Error initializing modules: {e}" + Style.RESET_ALL)
        return

    print(Fore.GREEN + "System Ready! Speak in Hindi or English." + Style.RESET_ALL)
    print(Fore.YELLOW + "Press Ctrl+C to exit." + Style.RESET_ALL)

    stream.start()
    
    # State
    buffer = []
    is_speech = False
    silence_frames = 0
    MAX_SILENCE_FRAMES = int(4.0 * Config.SAMPLE_RATE / Config.CHUNK_SIZE) 
    
    # [MODIFIED] Lowered minimum speech duration to 0.2s to capture short commands (Hello, Yes, No)
    # 0.2 * 16000 / 512 ~= 6 chunks
    MIN_SPEECH_FRAMES = int(0.2 * Config.SAMPLE_RATE / Config.CHUNK_SIZE)

    # State for context-aware bias
    last_confirmed_lang = None
    
    # [NEW] Wake Word State
    is_awake = False

    try:
        # Iterate directly over the generator, which yields chunks as they arrive
        for chunk in stream.generator():
            # chunk is float32 array
            speech_prob = vad.detect(chunk)
            
            if speech_prob > Config.VAD_THRESHOLD:
                if not is_speech:
                    if is_awake:
                        print(Fore.GREEN + "🔴 Listening..." + Style.RESET_ALL, end="\r")
                    else:
                        print(Fore.BLACK + Style.DIM + "Listening (Waiting for wake word)..." + Style.RESET_ALL, end="\r")
                    is_speech = True
                
                silence_frames = 0
                buffer.append(chunk)
            else:
                if is_speech:
                    silence_frames += 1
                    buffer.append(chunk) # Keep context
                    
                    if silence_frames > MAX_SILENCE_FRAMES:
                        # End of utterance
                        is_speech = False
                        if is_awake:
                            print(Fore.BLUE + "Processing...          " + Style.RESET_ALL, end="\r")
                        
                        full_audio = np.concatenate(buffer)
                        buffer = []
                        
                        if len(full_audio) > MIN_SPEECH_FRAMES * Config.CHUNK_SIZE:
                            # [MODIFIED] Padding for short audio
                            # Wav2Vec2 often needs ~1s of audio to work reliably due to receptive field.
                            # If audio is < 1.0s, pad with silence.
                            audio_len_sec = len(full_audio) / Config.SAMPLE_RATE
                            if audio_len_sec < 1.0:
                                pad_len = int((1.0 - audio_len_sec) * Config.SAMPLE_RATE)
                                padding = np.zeros(pad_len, dtype=np.float32)
                                full_audio = np.concatenate([full_audio, padding])

                            # 1. Detect Language on the audio
                            lid_audio = full_audio[:16000*3] 
                            lang_code = lid.detect(lid_audio)
                            
                            # Language Mapping Logic
                            target_lang = Config.DEFAULT_LANG
                            
                            # Language code cleaning
                            if ":" in lang_code:
                                lang_code = lang_code.split(":")[0].strip()
                            
                            # Direct lookups
                            if lang_code in Config.LANG_MODELS:
                                target_lang = lang_code
                            elif lang_code == "ur": target_lang = "hi"
                            elif lang_code == "nn": target_lang = "en"
                            
                            # 2. Multi-Model Inference Strategy
                            results = []
                            candidates = Config.LANG_MODELS.keys()
                            
                            best_transcription = ""
                            best_lang = ""
                            best_conf = -1.0
                            
                            for lang_key in candidates:
                                txt, conf = asr.transcribe(full_audio, lang=lang_key)
                                if txt.strip():
                                    # Confidence Tuning
                                    final_conf = conf
                                    
                                    # [MODIFIED] Context-Aware Bias for Short Utterances
                                    if audio_len_sec < 2.0 and last_confirmed_lang == lang_key:
                                        final_conf = conf * 1.15 # 15% boost for continuity
                                    
                                    # Slight boost for English (legacy)
                                    if lang_key == "en":
                                         final_conf = final_conf * 1.05 
                                    
                                    # Print debug info
                                    results.append(f"{lang_key}:{final_conf:.2f}")

                                    if final_conf > best_conf:
                                        best_conf = final_conf
                                        best_lang = lang_key
                                        best_transcription = txt
                            
                            # Display Icons
                            icons = {
                                "hi": "🇮🇳", "en": "🇺🇸", "bn": "🇧🇩", 
                                "gu": "🦁", "mr": "🚩", "kn": "🥥",
                                "te": "🌶️", "ta": "🛕", "ml": "🌴",
                                "as": "☕", "hi-en": "🇮🇳🇺🇸"
                            }
                            display_icon = icons.get(best_lang, "🌐")

                            if best_transcription.strip():
                                # [MODIFIED] Wake Word Logic
                                transcription_lower = best_transcription.lower()
                                wake_words = ["hello dextora", "hello dextra", "hello dexter", "start dextora", "dextora"]
                                
                                found_wakeup = any(w in transcription_lower for w in wake_words)

                                if not is_awake:
                                    if found_wakeup:
                                        is_awake = True
                                        print(Fore.MAGENTA + Style.BRIGHT + "✨ WAKE WORD DETECTED: 'Hello Dextora' ✨" + Style.RESET_ALL)
                                        last_confirmed_lang = best_lang
                                        debug_str = " | ".join(results)
                                        print(Fore.WHITE + Style.BRIGHT + f"[{display_icon} {best_lang} ({best_conf:.2f})] {best_transcription}   " + Fore.BLACK + Style.DIM + f"[{debug_str}]" + Style.RESET_ALL)
                                    else:
                                        pass
                                else:
                                    # [MODIFIED] Update state
                                    last_confirmed_lang = best_lang

                                    # Show debug scores in the log
                                    debug_str = " | ".join(results)
                                    print(Fore.WHITE + Style.BRIGHT + f"[{display_icon} {best_lang} ({best_conf:.2f})] {best_transcription}   " + Fore.BLACK + Style.DIM + f"[{debug_str}]" + Style.RESET_ALL)
                            else:
                                pass
                        else:
                            if is_awake:
                                print(Fore.YELLOW + "Input too short.       " + Style.RESET_ALL, end="\r")
    
    except KeyboardInterrupt:
        print(Fore.RED + "\nStopping..." + Style.RESET_ALL)
    finally:
        stream.stop()

if __name__ == "__main__":
    main()

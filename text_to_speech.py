"""
Text-to-Speech (TTS) Module
Supports Hindi, English, Urdu, and Telugu
Uses Coqui TTS for multilingual text-to-speech
"""

import torch
import torchaudio
import numpy as np
from config import MODELS, LANGUAGE_CODES, DEFAULT_LANGUAGE, AUDIO_CONFIG

class TextToSpeech:
    def __init__(self, model_name=None, device=None):
        """
        Initialize the Text-to-Speech model
        
        Args:
            model_name: Model name (default: from config)
            device: Device to run on (default: auto)
        """
        self.model_name = model_name or MODELS["tts"]["model_name"]
        self.device = device or MODELS["tts"]["device"]
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.language = DEFAULT_LANGUAGE
        self.sample_rate = AUDIO_CONFIG["sample_rate"]
        self.use_coqui = True  # Use Coqui TTS as primary
        self.tts_engine = None
        
    def load_model(self):
        """Load the TTS model"""
        if self.tts_engine is not None:
            return  # Already loaded
            
        print(f"Loading Coqui TTS model {self.model_name}...")
        
        # Load Coqui TTS (primary method)
        try:
            from TTS.api import TTS
            self.tts_engine = TTS(model_name=self.model_name)
            self.use_coqui = True
            print(f"Coqui TTS model ({self.model_name}) loaded successfully!")
        except ImportError:
            print("Error: Coqui TTS not installed. Please install it: pip install TTS")
            raise
        except Exception as e:
            print(f"Error loading Coqui TTS model: {e}")
            raise
        
    def synthesize(self, text, language=None, output_path=None, speaker_id=None):
        """
        Synthesize speech from text
        
        Args:
            text: Text to convert to speech
            language: Language code (hi, en, ur, te)
            output_path: Path to save audio file (optional)
            speaker_id: Speaker ID for voice cloning (optional)
            
        Returns:
            Audio data as numpy array
        """
        if self.tts_engine is None:
            self.load_model()
            
        if language:
            self.language = language
        
        # Generate speech using Coqui TTS
        try:
            # Map language codes to Coqui TTS language codes
            coqui_lang_map = {
                "hi": "hi",  # Hindi
                "en": "en",  # English
                "ur": "ur",  # Urdu (may need to check if supported)
                "te": "te"   # Telugu
            }
            coqui_lang = coqui_lang_map.get(self.language, "en")
            
            if output_path:
                # Save to file
                self.tts_engine.tts_to_file(
                    text=text,
                    file_path=output_path,
                    language=coqui_lang
                )
                # Load and return audio
                audio, sr = torchaudio.load(output_path)
                return audio.numpy(), sr
            else:
                # Generate audio array
                wav = self.tts_engine.tts(text=text, language=coqui_lang)
                return np.array(wav), self.sample_rate
                
        except Exception as e:
            print(f"Error during synthesis: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def speak(self, text, language=None, save_path=None):
        """
        Simple interface to convert text to speech
        
        Args:
            text: Text to speak
            language: Language code
            save_path: Path to save audio (optional)
            
        Returns:
            Audio data
        """
        return self.synthesize(text, language=language, output_path=save_path)
    
    def set_language(self, language_code):
        """Set the language for TTS"""
        self.language = language_code


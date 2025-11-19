"""
Speech-to-Text (SST) Module
Supports Hindi, English, Urdu, and Telugu
Uses OpenAI Whisper for multilingual speech recognition
"""

import torch
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from config import MODELS, LANGUAGE_CODES, DEFAULT_LANGUAGE, AUDIO_CONFIG

class SpeechToText:
    def __init__(self, model_name=None, device=None):
        """
        Initialize the Speech-to-Text model
        
        Args:
            model_name: HuggingFace model name (default: from config)
            device: Device to run on (default: auto)
        """
        self.model_name = model_name or MODELS["stt"]["model_name"]
        self.device = device or MODELS["stt"]["device"]
        self.model = None
        self.processor = None
        self.language = DEFAULT_LANGUAGE
        self.sample_rate = AUDIO_CONFIG["sample_rate"]
        
    def load_model(self):
        """Load the STT model and processor"""
        if self.model is not None:
            return  # Already loaded
            
        print(f"Loading Whisper STT model {self.model_name}...")
        
        # Load OpenAI Whisper model
        try:
            # Determine device
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            self.processor = WhisperProcessor.from_pretrained(self.model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            self.model.to(self.device)
            print(f"Whisper STT model ({self.model_name}) loaded successfully on {self.device}!")
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            raise
        
    def transcribe_audio(self, audio_path, language=None):
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio file
            language: Language code (hi, en, ur, te) - None for auto-detect
            
        Returns:
            Transcribed text
        """
        if self.model is None or self.processor is None:
            self.load_model()
            
        # Load audio file with fallback for torchcodec issues
        try:
            waveform, sample_rate = torchaudio.load(audio_path)
        except Exception as e:
            # Fallback: use soundfile if torchaudio fails
            try:
                import soundfile as sf
                waveform_array, sample_rate = sf.read(audio_path)
                waveform = torch.tensor(waveform_array).unsqueeze(0)
                if len(waveform.shape) == 1:
                    waveform = waveform.unsqueeze(0)
                print(f"Loaded audio using soundfile fallback")
            except Exception as e2:
                print(f"Error loading audio: {e}")
                print(f"Fallback also failed: {e2}")
                raise
        
        # Resample if needed
        if sample_rate != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.sample_rate)
            waveform = resampler(waveform)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Process audio with Whisper
        # Whisper expects 16kHz audio
        audio_array = waveform.squeeze().numpy()
        
        # Map language codes to Whisper language codes
        whisper_lang_map = {
            "hi": "hindi",
            "en": "english",
            "ur": "urdu",
            "te": "telugu"
        }
        whisper_lang = whisper_lang_map.get(language or self.language, None)
        
        # Prepare inputs
        inputs = self.processor(
            audio_array,
            sampling_rate=self.sample_rate,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate transcription
        with torch.no_grad():
            if whisper_lang:
                # Force language if specified
                forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                    language=whisper_lang,
                    task="transcribe"
                )
                generated_ids = self.model.generate(
                    **inputs,
                    forced_decoder_ids=forced_decoder_ids
                )
            else:
                # Auto-detect language
                generated_ids = self.model.generate(**inputs)
        
        # Decode transcription
        transcription = self.processor.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )[0]
        
        return transcription
    
    def transcribe_from_array(self, audio_array, sample_rate=None, language=None):
        """
        Transcribe audio from numpy array or tensor
        
        Args:
            audio_array: Audio data as numpy array or tensor
            sample_rate: Sample rate of audio
            language: Language code
            
        Returns:
            Transcribed text
        """
        if self.model is None or self.processor is None:
            self.load_model()
            
        if sample_rate is None:
            sample_rate = self.sample_rate
            
        # Convert to tensor if needed
        if not isinstance(audio_array, torch.Tensor):
            audio_array = torch.tensor(audio_array)
        
        # Resample if needed
        if sample_rate != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.sample_rate)
            audio_array = resampler(audio_array)
        
        # Process audio
        audio_np = audio_array.squeeze().numpy() if len(audio_array.shape) > 1 else audio_array.numpy()
        
        # Map language codes to Whisper language codes
        whisper_lang_map = {
            "hi": "hindi",
            "en": "english",
            "ur": "urdu",
            "te": "telugu"
        }
        whisper_lang = whisper_lang_map.get(language or self.language, None)
        
        # Prepare inputs
        inputs = self.processor(
            audio_np,
            sampling_rate=self.sample_rate,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate transcription
        with torch.no_grad():
            if whisper_lang:
                # Force language if specified
                forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                    language=whisper_lang,
                    task="transcribe"
                )
                generated_ids = self.model.generate(
                    **inputs,
                    forced_decoder_ids=forced_decoder_ids
                )
            else:
                # Auto-detect language
                generated_ids = self.model.generate(**inputs)
        
        # Decode transcription
        transcription = self.processor.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )[0]
        
        return transcription
    
    def set_language(self, language_code):
        """Set the language for transcription"""
        self.language = language_code


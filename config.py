"""
Configuration file for the Offline AI Agent
Supports Hindi (priority), English, Urdu, and Telugu
"""

# Language codes mapping
LANGUAGE_CODES = {
    "hindi": "hi",
    "english": "en",
    "urdu": "ur",
    "telugu": "te"
}

# Language names for display
LANGUAGE_NAMES = {
    "hi": "Hindi",
    "en": "English",
    "ur": "Urdu",
    "te": "Telugu"
}

# Greetings in different languages
GREETINGS = {
    "hi": "नमस्ते! मैं आपकी क्या सहायता कर सकती हूं?",
    "en": "Hello! How can I help you?",
    "ur": "السلام علیکم! میں آپ کی کیا مدد کر سکتا ہوں؟",
    "te": "నమస్కారం! నేను మీకు ఎలా సహాయం చేయగలను?"
}

# Default language (Hindi as priority)
DEFAULT_LANGUAGE = "hi"

# Lightweight mode: Set to True to skip LLM loading (saves ~10-15GB)
# Use this if you only need STT and TTS functionality
LIGHTWEIGHT_MODE = False  # Set to True to disable LLM

# Model configurations
# LIGHTWEIGHT MODELS - Optimized for limited storage and RAM
MODELS = {
    "llm": {
        # Using smaller model - you can switch to "sarvamai/sarvam-1" if you have more space
        "sarvam": "sarvamai/sarvam-1",  # Keep this for now, or use smaller alternative
        "device": "auto",  # auto, cpu, cuda
        "torch_dtype": "float16"  # float16 for GPU, float32 for CPU
    },
    "stt": {
        # Using OpenAI Whisper for multilingual speech recognition (Hindi, Telugu, Urdu, English)
        "model_name": "openai/whisper-base",  # Whisper ASR - publicly available, multilingual
        # Alternatives: "openai/whisper-small" (better quality, larger), "openai/whisper-tiny" (faster, smaller)
        "device": "auto"
    },
    "tts": {
        # Using Coqui TTS for multilingual text-to-speech (Hindi, Telugu, Urdu, English)
        "model_name": "tts_models/multilingual/multi-dataset/xtts_v2",  # Coqui TTS - publicly available, multilingual
        "device": "auto"
    }
}

# Model size information (approximate)
MODEL_SIZES = {
    "llm": {
        "sarvamai/sarvam-1": "~10-15GB",
        "alternative": "Consider using API or cloud for LLM if space is limited"
    },
    "stt": {
        "openai/whisper-tiny": "~150MB",
        "openai/whisper-base": "~290MB",
        "openai/whisper-small": "~500MB"
    },
    "tts": {
        "tts_models/multilingual/multi-dataset/xtts_v2": "~1-2GB",
        "microsoft/speecht5_tts": "~500MB"
    }
}

# Generation parameters for LLM
GENERATION_CONFIG = {
    "max_new_tokens": 512,
    "do_sample": True,
    "top_p": 0.9,
    "temperature": 0.7,
    "repetition_penalty": 1.1
}

# Audio settings
AUDIO_CONFIG = {
    "sample_rate": 16000,
    "channels": 1,
    "format": "wav"
}


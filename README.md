# Offline AI Agent - Sarvam AI & Indic-4

An offline AI agent that integrates Speech-to-Text (SST), Large Language Model (LLM), and Text-to-Speech (TTS) functionality for Hindi, English, Urdu, and Telugu languages. Hindi is the primary priority language.

## Features

- **Speech-to-Text (SST)**: Convert speech to text in Hindi, English, Urdu, and Telugu
- **Large Language Model (LLM)**: Using Sarvam AI models for text generation and conversation
- **Text-to-Speech (TTS)**: Convert text to speech in multiple languages
- **Offline Operation**: All models run locally without internet connection
- **Multi-language Support**: Hindi (priority), English, Urdu, Telugu

## Installation

1. **Create and activate virtual environment** (if not already done):
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Note**: The agent uses OpenAI Whisper (STT) and Coqui TTS (TTS) which are publicly available and support multiple languages including Hindi, English, Urdu, and Telugu.

## Usage

### 🎤 Voice Conversation Mode (RECOMMENDED)
This is the main mode - speak and get voice responses:
```bash
python agent.py voice
```
or simply:
```bash
python agent.py
```

**Features:**
1. Select language first (Hindi, English, Urdu, Telugu)
2. Agent greets you in selected language: "मैं आपकी क्या सहायता कर सकती हूं?"
3. Speak your question (5 seconds recording)
4. Agent processes: Speech → Text → LLM → Text → Speech
5. Hear the response in voice!

### Interactive Text Chat
```bash
python agent.py chat
```

### Process Audio File
```bash
python agent.py audio path/to/audio.wav
```

### Using in Python Code

```python
from agent import OfflineAIAgent

# Initialize agent
agent = OfflineAIAgent()

# Text chat
response = agent.chat_text("नमस्ते, आप कैसे हैं?")
print(response)

# Voice chat (audio file -> text -> LLM -> audio)
transcribed, response, audio_path = agent.chat_voice("input_audio.wav")

# Change language
agent.set_language("hindi")  # or "english", "urdu", "telugu"
```

## Project Structure

```
.
├── agent.py               # Main agent and entry point
├── llm_agent.py           # LLM module using Sarvam AI
├── speech_to_text.py      # SST module
├── text_to_speech.py      # TTS module
├── config.py              # Configuration settings
├── sarvam_local.py        # Original Sarvam test file
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Configuration

Edit `config.py` to customize:
- Model names and paths
- Language settings
- Generation parameters
- Audio settings

## Models Used

- **LLM**: `sarvamai/sarvam-1` - Sarvam AI open-weights model (~10-15GB) ⚠️ **LARGE**
- **STT**: `openai/whisper-base` - OpenAI Whisper ASR (~290MB) ✅ Publicly available, multilingual (Hindi, Telugu, Urdu, English)
- **TTS**: `tts_models/multilingual/multi-dataset/xtts_v2` - Coqui TTS (~1-2GB) ✅ Publicly available, multilingual (Hindi, Telugu, Urdu, English)

**Note**: For limited storage, consider:
- Using only STT + TTS (skip LLM): ~2-4GB total
- Using cloud/API for LLM instead of local model
- Enable lightweight mode in `config.py` to skip LLM

## Language Support

- **Hindi (hi)**: Primary language, full support
- **English (en)**: Full support
- **Urdu (ur)**: Full support
- **Telugu (te)**: Full support

## Notes

- **Storage Requirements**:
  - **Full mode** (STT + TTS + LLM): ~12-18GB
  - **Lightweight mode** (STT + TTS only): ~1.5-3GB ✅ **Recommended for limited storage**
  
- To enable lightweight mode (skip LLM), edit `config.py`:
  ```python
  LIGHTWEIGHT_MODE = True  # Disables LLM, saves ~10-15GB
  ```

- First run will download models
- GPU recommended for faster inference
- Models are cached locally after first download
- Audio files should be in WAV format, 16kHz sample rate

## Troubleshooting

1. **pyaudio installation error (Windows)**: 
   - **Method 1**: Direct install (requires Visual C++ Build Tools):
     ```bash
     pip install pyaudio
     ```
     If error, install: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   
   - **Method 2**: Download pre-built wheel:
     1. Visit: https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
     2. Download wheel matching your Python version (e.g., `PyAudio-0.2.11-cp313-cp313-win_amd64.whl`)
     3. Install: `pip install PyAudio-0.2.11-cp313-cp313-win_amd64.whl`
   
   - **Method 3**: Use conda (if available): `conda install pyaudio`
   
   - **Alternative**: Skip PyAudio and use text mode:
     ```bash
     python agent.py chat
     ```
     This still gives voice responses, but you type instead of speak.

2. **Out of memory**: Use smaller models or CPU mode, enable lightweight mode

3. **Model download fails**: Check internet connection for first download

4. **Audio issues**: Ensure audio files are in correct format (WAV, 16kHz)

5. **Microphone not working**: Check microphone permissions in Windows settings

## License

Check individual model licenses:
- Sarvam AI models: Check Sarvam AI license
- Whisper: MIT License
- Coqui TTS: MPL 2.0


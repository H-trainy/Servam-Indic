"""
Main Offline AI Agent
Integrates SST (Speech-to-Text), LLM, and TTS (Text-to-Speech)
Supports Hindi (priority), English, Urdu, and Telugu
"""

import os
import sys
import time
from speech_to_text import SpeechToText
from text_to_speech import TextToSpeech
from config import LANGUAGE_CODES, LANGUAGE_NAMES, DEFAULT_LANGUAGE, LIGHTWEIGHT_MODE, GREETINGS

class OfflineAIAgent:
    def __init__(self, lightweight_mode=None):
        """
        Initialize the Offline AI Agent with all components
        
        Args:
            lightweight_mode: If True, skip LLM loading (saves ~10-15GB). 
                             Defaults to LIGHTWEIGHT_MODE from config.
        """
        print("Initializing Offline AI Agent...")
        print("=" * 50)
        
        # Check lightweight mode
        self.lightweight = lightweight_mode if lightweight_mode is not None else LIGHTWEIGHT_MODE
        
        # Initialize components
        self.stt = SpeechToText()
        self.tts = TextToSpeech()
        
        # Initialize LLM only if not in lightweight mode
        if not self.lightweight:
            from llm_agent import LLMAgent
            self.llm = LLMAgent()
        else:
            self.llm = None
            print("⚠️  Lightweight mode: LLM disabled (saves ~10-15GB storage)")
        
        # Set default language (Hindi)
        self.current_language = DEFAULT_LANGUAGE
        print(f"Default language set to: {LANGUAGE_NAMES[DEFAULT_LANGUAGE]}")
        print("=" * 50)
        
    def set_language(self, language_name):
        """Set the language for all components"""
        if language_name.lower() in LANGUAGE_CODES:
            self.current_language = LANGUAGE_CODES[language_name.lower()]
            if self.llm:
                self.llm.set_language(self.current_language)
            self.stt.set_language(self.current_language)
            self.tts.set_language(self.current_language)
            print(f"Language changed to: {LANGUAGE_NAMES[self.current_language]}")
        else:
            print(f"Unknown language: {language_name}")
            print(f"Available languages: {', '.join(LANGUAGE_CODES.keys())}")
    
    def process_audio_input(self, audio_path):
        """Process audio input: STT -> LLM -> TTS"""
        print(f"\nProcessing audio: {audio_path}")
        print("-" * 50)
        
        # Step 1: Speech-to-Text
        print("Step 1: Converting speech to text...")
        transcribed_text = self.stt.transcribe_audio(
            audio_path, 
            language=self.current_language
        )
        print(f"Transcribed: {transcribed_text}")
        
        # Step 2: LLM Processing
        if self.llm:
            print("\nStep 2: Generating response with LLM...")
            response_text = self.llm.generate_response(
                transcribed_text,
                language=self.current_language
            )
            print(f"Response: {response_text}")
        else:
            print("\nStep 2: LLM disabled (lightweight mode)")
            response_text = f"[Transcribed: {transcribed_text}]"  # Echo back transcription
            print(f"Response: {response_text}")
        
        # Step 3: Text-to-Speech
        print("\nStep 3: Converting response to speech...")
        output_path = "response_audio.wav"
        self.tts.synthesize(
            response_text,
            language=self.current_language,
            output_path=output_path
        )
        print(f"Audio saved to: {output_path}")
        
        return output_path, transcribed_text, response_text
    
    def chat_text(self, user_input):
        """Text-based chat interface"""
        print(f"\nUser: {user_input}")
        if self.llm:
            response = self.llm.chat(user_input, language=self.current_language)
            print(f"AI: {response}")
        else:
            response = f"[LLM disabled - You said: {user_input}]"
            print(f"AI: {response}")
        return response
    
    def chat_voice(self, audio_path, generate_audio=True):
        """Voice-based chat interface"""
        # Transcribe
        transcribed_text = self.stt.transcribe_audio(
            audio_path,
            language=self.current_language
        )
        print(f"You said: {transcribed_text}")
        
        # Generate response
        if self.llm:
            response_text = self.llm.chat(
                transcribed_text,
                language=self.current_language
            )
            print(f"AI: {response_text}")
        else:
            response_text = f"[LLM disabled - You said: {transcribed_text}]"
            print(f"AI: {response_text}")
        
        # Generate audio if requested
        audio_path = None
        if generate_audio:
            audio_path = "response_audio.wav"
            self.tts.synthesize(
                response_text,
                language=self.current_language,
                output_path=audio_path
            )
            print(f"Audio response saved to: {audio_path}")
        
        return transcribed_text, response_text, audio_path
    
    def select_language(self):
        """Interactive language selection"""
        print("\n" + "=" * 50)
        print("Select Language / भाषा चुनें")
        print("=" * 50)
        print("1. Hindi (हिंदी)")
        print("2. English")
        print("3. Urdu (اردو)")
        print("4. Telugu (తెలుగు)")
        print("=" * 50)
        
        while True:
            try:
                choice = input("\nEnter your choice (1-4): ").strip()
                lang_map = {
                    "1": "hindi",
                    "2": "english",
                    "3": "urdu",
                    "4": "telugu"
                }
                if choice in lang_map:
                    self.set_language(lang_map[choice])
                    return
                else:
                    print("Invalid choice. Please enter 1, 2, 3, or 4.")
            except KeyboardInterrupt:
                print("\nExiting...")
                sys.exit(0)
    
    def speak_greeting(self):
        """Speak the greeting in selected language"""
        greeting = GREETINGS.get(self.current_language, GREETINGS["hi"])
        print(f"\n{greeting}")
        
        # Generate and play greeting audio
        try:
            greeting_audio = "greeting_audio.wav"
            self.tts.synthesize(
                greeting,
                language=self.current_language,
                output_path=greeting_audio
            )
            print(f"Playing greeting... (saved to {greeting_audio})")
            # Try to play audio if possible
            try:
                import winsound
                winsound.PlaySound(greeting_audio, winsound.SND_FILENAME)
            except:
                print("Note: Install a media player to auto-play audio files")
        except Exception as e:
            print(f"Could not generate greeting audio: {e}")
    
    def record_audio(self, duration=5, output_file="user_input.wav"):
        """
        Record audio from microphone
        
        Args:
            duration: Recording duration in seconds
            output_file: Output file path
            
        Returns:
            Path to recorded audio file or None if failed
        """
        try:
            import pyaudio
            import wave
            
            # Audio settings
            chunk = 1024
            sample_format = pyaudio.paInt16
            channels = 1
            sample_rate = 16000
            
            print(f"\n🎤 Recording for {duration} seconds... Speak now!")
            print("(Press Ctrl+C to stop early)")
            
            p = pyaudio.PyAudio()
            
            stream = p.open(
                format=sample_format,
                channels=channels,
                rate=sample_rate,
                frames_per_buffer=chunk,
                input=True
            )
            
            frames = []
            try:
                for _ in range(0, int(sample_rate / chunk * duration)):
                    data = stream.read(chunk)
                    frames.append(data)
            except KeyboardInterrupt:
                print("\nRecording stopped early.")
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            # Save audio
            wf = wave.open(output_file, 'wb')
            wf.setnchannels(channels)
            wf.setsampwidth(p.get_sample_size(sample_format))
            wf.setframerate(sample_rate)
            wf.writeframes(b''.join(frames))
            wf.close()
            
            print(f"✅ Audio saved to {output_file}")
            return output_file
            
        except ImportError:
            # Don't print here - handled in interactive_voice_chat
            return None
        except Exception as e:
            print(f"⚠️  Error recording audio: {e}")
            return None
    
    def interactive_voice_chat(self):
        """Interactive voice-based chat interface"""
        print("\n" + "=" * 50)
        print("🎤 Voice AI Agent - Voice Conversation Mode")
        print("=" * 50)
        
        # Check if pyaudio is available
        try:
            import pyaudio
            pyaudio_available = True
        except ImportError:
            pyaudio_available = False
            print("\n⚠️  PyAudio not installed. Microphone recording unavailable.")
            print("\nOptions:")
            print("1. Try installing PyAudio (may need Visual C++ Build Tools)")
            print("2. Use text mode instead (recommended): python agent.py chat")
            print("3. Use audio file mode: python agent.py audio <file.wav>")
            print("4. Continue with text input in voice mode")
            print("5. Exit")
            choice = input("\nEnter choice (1-5) or 'exit' to quit: ").strip().lower()
            
            if choice == "exit" or choice == "5":
                print("Exiting...")
                return
            elif choice == "1":
                print("\n" + "=" * 50)
                print("PyAudio Installation Instructions")
                print("=" * 50)
                print("\nMethod 1 (Easiest - if you have Visual C++ Build Tools):")
                print("  pip install pyaudio")
                print("\nMethod 2 (Download pre-built wheel):")
                print("  1. Visit: https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio")
                print("  2. Download PyAudio wheel for your Python version")
                print("  3. Install: pip install PyAudio-0.2.11-cp313-cp313-win_amd64.whl")
                print("\nMethod 3 (Using conda if available):")
                print("  conda install pyaudio")
                print("\nNote: If installation fails, use text mode (option 2) instead.")
                print("=" * 50)
                input("\nPress Enter after installing, or Ctrl+C to cancel...")
                # Check again
                try:
                    import pyaudio
                    print("✅ PyAudio installed successfully! Continuing...")
                    pyaudio_available = True
                except ImportError:
                    print("⚠️  PyAudio still not available. Switching to text mode...")
                    self.interactive_chat()
                    return
            elif choice == "2":
                print("\nSwitching to text mode...")
                self.interactive_chat()
                return
            elif choice == "3":
                audio_path = input("Enter path to audio file: ").strip()
                if os.path.exists(audio_path):
                    self.process_audio_input(audio_path)
                else:
                    print(f"File not found: {audio_path}")
                return
            elif choice == "4":
                print("\nContinuing in voice mode with text input fallback...")
                pyaudio_available = False  # Will use text input
        
        # Step 1: Language selection
        self.select_language()
        
        # Step 2: Speak greeting
        self.speak_greeting()
        
        print("\n" + "=" * 50)
        print("Voice Chat Started!")
        print("Instructions:")
        print("- Speak when prompted")
        print("- Say 'exit' or 'quit' to end")
        print("- Say 'change language' to switch language")
        print("- Type 'text' to switch to text input mode")
        print("=" * 50)
        
        consecutive_failures = 0
        max_failures = 3
        
        while True:
            try:
                # Record user audio
                audio_file = self.record_audio(duration=5)
                if not audio_file or not os.path.exists(audio_file):
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        print(f"\n⚠️  Failed to record audio {max_failures} times.")
                        print("Switching to text input mode...")
                        user_input = input(f"\n[{LANGUAGE_NAMES[self.current_language]}] Type your message (or 'exit' to quit): ").strip()
                        if not user_input or user_input.lower() == "exit":
                            break
                        transcribed_text = user_input
                    else:
                        print("⚠️  No audio recorded. Please try again.")
                        retry = input("Press Enter to retry, or type 'text' for text mode, 'exit' to quit: ").strip().lower()
                        if retry == "exit":
                            break
                        elif retry == "text":
                            # Switch to text mode for this turn
                            user_input = input(f"\n[{LANGUAGE_NAMES[self.current_language]}] Type your message: ").strip()
                            if not user_input:
                                continue
                            transcribed_text = user_input
                        else:
                            continue
                else:
                    consecutive_failures = 0  # Reset on success
                    # Transcribe
                    print("\n🔄 Processing your speech...")
                    transcribed_text = self.stt.transcribe_audio(
                        audio_file,
                        language=self.current_language
                    )
                    print(f"📝 You said: {transcribed_text}")
                
                # Check for exit commands
                if transcribed_text.lower() in ["exit", "quit", "बाहर", "रुको"]:
                    goodbye_msg = "Goodbye!" if self.current_language == "en" else "अलविदा!"
                    print(f"\n{goodbye_msg}")
                    break
                
                # Check for language change
                if "change language" in transcribed_text.lower() or "भाषा बदल" in transcribed_text.lower():
                    self.select_language()
                    self.speak_greeting()
                    continue
                
                # Check for text mode switch
                if transcribed_text.lower() == "text":
                    print("Switching to text input mode...")
                    self.interactive_chat()
                    return
                
                # Generate LLM response
                if self.llm:
                    print("🤖 Generating response...")
                    response_text = self.llm.chat(
                        transcribed_text,
                        language=self.current_language
                    )
                else:
                    response_text = f"I heard: {transcribed_text}"
                
                print(f"💬 AI: {response_text}")
                
                # Convert to speech
                print("🔊 Converting response to speech...")
                response_audio = "response_audio.wav"
                try:
                    self.tts.synthesize(
                        response_text,
                        language=self.current_language,
                        output_path=response_audio
                    )
                    print(f"✅ Response audio saved to {response_audio}")
                    
                    # Try to play audio
                    try:
                        import winsound
                        winsound.PlaySound(response_audio, winsound.SND_FILENAME)
                    except:
                        print("Note: Please play the audio file manually")
                except Exception as e:
                    print(f"⚠️  Could not generate audio: {e}")
                    print("Text response is available above.")
                
                print("\n" + "-" * 50)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()
                print("\nContinuing...")
    
    def interactive_chat(self):
        """Interactive text-based chat interface"""
        print("\n" + "=" * 50)
        print("Offline AI Agent - Interactive Chat")
        print("Type 'exit' or 'quit' to end")
        print("Type 'lang <language>' to change language")
        print("=" * 50)
        
        while True:
            try:
                user_input = input(f"\n[{LANGUAGE_NAMES[self.current_language]}] You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ["exit", "quit"]:
                    print("Goodbye!")
                    break
                
                if user_input.lower().startswith("lang "):
                    lang_name = user_input[5:].strip()
                    self.set_language(lang_name)
                    continue
                
                response = self.chat_text(user_input)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()


def main():
    """Main entry point"""
    print("=" * 50)
    print("Offline AI Agent - Sarvam AI & Indic-4")
    print("Supports: Hindi, English, Urdu, Telugu")
    print("=" * 50)
    
    # Initialize agent
    agent = OfflineAIAgent()
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "voice" or sys.argv[1] == "v":
            # Voice mode - main mode for voice interaction
            agent.interactive_voice_chat()
        elif sys.argv[1] == "chat" or sys.argv[1] == "text":
            # Text chat mode
            agent.interactive_chat()
        elif sys.argv[1] == "audio" and len(sys.argv) > 2:
            # Process audio file
            audio_path = sys.argv[2]
            if os.path.exists(audio_path):
                agent.process_audio_input(audio_path)
            else:
                print(f"Audio file not found: {audio_path}")
        else:
            print("Usage:")
            print("  python agent.py voice         - Voice conversation mode (RECOMMENDED)")
            print("  python agent.py chat          - Interactive text chat")
            print("  python agent.py audio <file>  - Process audio file")
    else:
        # Default: Voice mode
        agent.interactive_voice_chat()


if __name__ == "__main__":
    main()


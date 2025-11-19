"""
LLM Agent Module using Sarvam AI models
Handles text generation and conversation
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from config import MODELS, GENERATION_CONFIG, DEFAULT_LANGUAGE

class LLMAgent:
    def __init__(self, model_name=None, device=None):
        """
        Initialize the LLM Agent
        
        Args:
            model_name: HuggingFace model name (default: from config)
            device: Device to run on (default: auto)
        """
        self.model_name = model_name or MODELS["llm"]["sarvam"]
        self.device = device or MODELS["llm"]["device"]
        self.model = None
        self.tokenizer = None
        self.language = DEFAULT_LANGUAGE
        
    def load_model(self):
        """Load the LLM model and tokenizer"""
        if self.model is not None:
            return  # Already loaded
            
        print(f"Loading tokenizer for {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        print(f"Loading model {self.model_name} (this may take a while the first time)...")
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            device_map=self.device,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        print("Model loaded successfully!")
        
    def generate_response(self, prompt, language=None, **kwargs):
        """
        Generate a response from the LLM
        
        Args:
            prompt: Input text prompt
            language: Language code (hi, en, ur, te)
            **kwargs: Additional generation parameters
            
        Returns:
            Generated response text
        """
        if self.model is None or self.tokenizer is None:
            self.load_model()
            
        if language:
            self.language = language
            
        # Prepare input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # Merge generation config with kwargs
        gen_config = GENERATION_CONFIG.copy()
        gen_config.update(kwargs)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **gen_config
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the input prompt from response
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
            
        return response
    
    def chat(self, user_input, language=None):
        """
        Simple chat interface
        
        Args:
            user_input: User's input text
            language: Language code
            
        Returns:
            AI response
        """
        return self.generate_response(user_input, language=language)
    
    def set_language(self, language_code):
        """Set the language for the agent"""
        self.language = language_code


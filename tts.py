import time
import io
import wave
import torch

from piper import PiperVoice


class PiperTTSModel:
    def __init__(self, model_path = "models/piper/en/en_US-lessac-medium.onnx"):
        """
        Initialize Piper TTS model.
        
        Args:
            model_path: Path to the Piper ONNX model file
        """
        
        self.voice = PiperVoice.load(model_path, use_cuda=True if torch.cuda.is_available() else False)
    
    def text_to_speech(self, text: str) -> dict:
        """
        Generate speech audio from text and return a dictionary containing audio buffer, blendshapes, and processing time.
        
        Args:
            text: The text to convert to speech
            
        Returns:
            dict: Dictionary containing audio buffer, blendshapes (if enabled), and processing time
        """
        start_time = time.time()
        
        # Create a BytesIO buffer for in-memory WAV writing
        buffer = io.BytesIO()
        # Use Piper's synthesize_wav method to write directly to WAV format
        with wave.open(buffer, 'wb') as wav_file:
            self.voice.synthesize_wav(text, wav_file)
        
        # Get the WAV bytes from the buffer
        audio_buffer = buffer.getvalue()
        processing_time = time.time() - start_time
        
        return audio_buffer, processing_time

if __name__ == "__main__":
    tts_model = PiperTTSModel()
    audio_buffer, processing_time = tts_model.text_to_speech("Hello, how are you?")
    print(f"Processing time: {processing_time}")
    print(f"Audio buffer size: {len(audio_buffer)}")
    with wave.open("test.wav", "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(audio_buffer)
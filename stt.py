from faster_whisper import WhisperModel
import time
import io
import re
import numpy as np
import wave
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)
class STTModel:
    def __init__(self, model_name="base.en"):
        self.model = WhisperModel(model_name, device=DEVICE, compute_type="float16")
        # PCM parameters
        self.sample_rate = 16000  # Standard sample rate for Whisper
        self.channels = 1         # Mono audio
        self.sample_width = 2     # 16-bit audio (2 bytes per sample)
    
    def transcribe(self, audio_data) -> tuple[str, float]:
        """Transcribe audio data and return text with processing time.
        
        Args:
            audio_data: a BytesIO object containing audio data
        """
        start_time = time.time()
        segments, _ = self.model.transcribe(audio_data, language="en")
        transcribed_text = " ".join([seg.text for seg in segments])
        
        processing_time = time.time() - start_time
        return transcribed_text, processing_time 
    
    def join_audio_chunks(self, audio_chunks: list[bytes]) -> io.BytesIO:
        # Concatenate all chunks - using numpy's concatenate is already efficient
        audio_data = np.concatenate(audio_chunks)
        
        # Create BytesIO object directly with the audio data
        audio_io = io.BytesIO()
        # Write WAV header and data directly
        with wave.open(audio_io, 'wb') as wav_file:
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(self.sample_width)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_data.tobytes())
        audio_io.seek(0)
        return audio_io
    
    def clean_transcribed_text(self, transcribed_text: str) -> str:
        """Clean transcribed text by removing extra spaces and punctuation."""
        if not re.sub(r'[^a-zA-Z0-9]', '', transcribed_text).strip():
            return ""
        return transcribed_text.strip()


if __name__ == "__main__":
    stt_model = STTModel()
    # Pass the file path directly to the transcribe method
    transcribed_text, processing_time = stt_model.transcribe("test.wav")
    print(f"Transcribed text: {transcribed_text}")
    print(f"Processing time: {processing_time}")
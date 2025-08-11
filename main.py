from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import numpy as np
from stt import STTModel
from tts import PiperTTSModel
from llm import generate_response
import uvicorn

stt_model = None
tts_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global stt_model
    global tts_model
    stt_model = STTModel()
    tts_model = PiperTTSModel()
    yield  # Application runs here
    model = None  # Cleanup if needed

app = FastAPI(lifespan=lifespan)
# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/")
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket):
    await websocket.accept()
    SAMPLE_RATE = 16000
    TARGET_DURATION = 10
    TARGET_SAMPLES = SAMPLE_RATE * TARGET_DURATION

    try:
        audio_chunks = []
        total_samples = 0
        is_recording = False
        transcribed_text_pending_to_process = ""
        
        while True:
            try:
                chunk = await websocket.receive_bytes()

                if len(chunk) == 1:
                    control_byte = chunk[0]
                    if control_byte == 1:
                        is_recording = True
                    elif control_byte == 0:
                        is_recording = False

                if len(chunk) > 1:
                    int16_data = np.frombuffer(chunk, dtype=np.int16)
                    audio_chunks.append(int16_data)
                    total_samples += len(int16_data)

                if total_samples >= TARGET_SAMPLES or (not is_recording and total_samples > 0):
                    print("recording stopped")
                    audio_io = stt_model.join_audio_chunks(audio_chunks)
                    print("Joined audio chunks")
                    transcribed_text, stt_time = stt_model.transcribe(audio_io)
                    transcribed_text = stt_model.clean_transcribed_text(transcribed_text)
                    print("Trancription: ", transcribed_text)
                    if transcribed_text is None:
                        continue

                    transcribed_text_pending_to_process += transcribed_text.strip()

                    if not is_recording and transcribed_text_pending_to_process:
                        try:
                            async for response_text in generate_response(transcribed_text_pending_to_process):
                                print(response_text)
                                audio_buffer, processing_time = tts_model.text_to_speech(response_text)
                                await websocket.send_bytes(audio_buffer)
                                # sentences = tts_model.get_sentences(response_text)
                                # for sentence in sentences:
                                #     audio_buffer, processing_time = tts_model.text_to_speech(sentence)
                                #     await websocket.send_bytes(audio_buffer)

                        except Exception as e:
                            print(f"LLM generation error: {e}")
                            fallback_text = "I'm sorry, I couldn't process that request."
                            audio_buffer, processing_time = tts_model.text_to_speech(fallback_text)
                            await websocket.send_bytes(audio_buffer)

                    transcribed_text_pending_to_process = ""
                    audio_chunks = []
                    total_samples = 0

            except WebSocketDisconnect:
                break
            except Exception as e:
                print(f"got error in websocket:  {e}")
                continue

    except Exception as e:
        try:
            await websocket.close()
        except:
            pass
        raise e

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=9000, reload=False)

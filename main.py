# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.requests import Request
from contextlib import asynccontextmanager
import os
import io
import tempfile
import warnings
import asyncio
import logging
from typing import Optional, Dict, Any
import time
import json
from dataclasses import dataclass
import hashlib

# Configure logging for Windows compatibility
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("app.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("speaking_assistant")

# Remove emojis from log messages for Windows compatibility
class WindowsCompatibleFormatter(logging.Formatter):
    def format(self, record):
        # Replace emojis with text equivalents
        if hasattr(record, 'msg'):
            record.msg = record.msg.replace('✅', '[OK]').replace('❌', '[ERROR]').replace('⚠️', '[WARN]')
        return super().format(record)

# Apply the formatter to all handlers
for handler in logger.handlers:
    handler.setFormatter(WindowsCompatibleFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))

# Suppress warnings that might clutter output
warnings.filterwarnings("ignore")

# Configuration
class Config:
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    ALLOWED_AUDIO_TYPES = {'audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/ogg', 'audio/webm'}
    REQUEST_TIMEOUT = 30
    CACHE_TTL = 300  # 5 minutes

config = Config()

# Dependency imports with better error handling
dependencies_status = {}

try:
    import whisper
    WHISPER_AVAILABLE = True
    dependencies_status['whisper'] = 'available'
    logger.info("[OK] Whisper imported successfully")
except ImportError as e:
    logger.error(f"[ERROR] Whisper import failed: {e}")
    WHISPER_AVAILABLE = False
    dependencies_status['whisper'] = f'failed: {e}'
except Exception as e:
    logger.error(f"[ERROR] Whisper initialization error: {e}")
    WHISPER_AVAILABLE = False
    dependencies_status['whisper'] = f'failed: {e}'

try:
    import torch
    TORCH_AVAILABLE = True
    dependencies_status['torch'] = 'available'
    logger.info("[OK] PyTorch imported successfully")
except ImportError as e:
    TORCH_AVAILABLE = False
    dependencies_status['torch'] = 'unavailable'
    logger.warning("[WARN] PyTorch not available")

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
    dependencies_status['gtts'] = 'available'
    logger.info("[OK] gTTS imported successfully")
except ImportError as e:
    GTTS_AVAILABLE = False
    dependencies_status['gtts'] = 'unavailable'
    logger.warning("[WARN] gTTS not available")

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
    dependencies_status['pydub'] = 'available'
    logger.info("[OK] pydub imported successfully")
except ImportError as e:
    PYDUB_AVAILABLE = False
    dependencies_status['pydub'] = 'unavailable'
    logger.warning("[WARN] pydub not available")

try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
    dependencies_status['speech_recognition'] = 'available'
    logger.info("[OK] speech_recognition imported successfully")
except ImportError as e:
    SPEECH_RECOGNITION_AVAILABLE = False
    dependencies_status['speech_recognition'] = 'unavailable'
    logger.warning("[WARN] speech_recognition not available")

# Response cache
@dataclass
class CacheEntry:
    data: Any
    timestamp: float
    ttl: int

class ResponseCache:
    def __init__(self):
        self._cache: Dict[str, CacheEntry] = {}
    
    def get(self, key: str) -> Optional[Any]:
        if key not in self._cache:
            return None
        
        entry = self._cache[key]
        if time.time() - entry.timestamp > entry.ttl:
            del self._cache[key]
            return None
        
        return entry.data
    
    def set(self, key: str, data: Any, ttl: int = config.CACHE_TTL):
        self._cache[key] = CacheEntry(data=data, timestamp=time.time(), ttl=ttl)
    
    def clear_expired(self):
        current_time = time.time()
        expired_keys = [
            key for key, entry in self._cache.items() 
            if current_time - entry.timestamp > entry.ttl
        ]
        for key in expired_keys:
            del self._cache[key]

response_cache = ResponseCache()

# Global state
class AppState:
    def __init__(self):
        self.asr_model = None
        self.recognizer = None
        self.is_ready = False
        self.startup_time = None

app_state = AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await load_models()
    app_state.startup_time = time.time()
    
    # Background task for cache cleanup
    async def cache_cleanup():
        while True:
            await asyncio.sleep(60)  # Cleanup every minute
            response_cache.clear_expired()
    
    task = asyncio.create_task(cache_cleanup())
    
    yield  # App runs here
    
    # Shutdown
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    
    # Cleanup models
    if app_state.asr_model:
        if hasattr(app_state.asr_model, 'close'):
            app_state.asr_model.close()
        del app_state.asr_model
        app_state.asr_model = None
    
    logger.info("Application shutdown complete")

app = FastAPI(
    title="Speaking Assistant API",
    description="Advanced speech-to-text and text-to-speech API with conversation capabilities",
    version="2.0.0",
    lifespan=lifespan
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    try:
        return await asyncio.wait_for(call_next(request), timeout=config.REQUEST_TIMEOUT)
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=408,
            content={"detail": "Request timeout"}
        )

# Dependency for rate limiting (basic implementation)
async def get_rate_limiter():
    return True

async def load_models():
    """Load models asynchronously"""
    global app_state
    
    logger.info("Loading speech recognition models...")
    
    # Load Whisper if available
    if WHISPER_AVAILABLE:
        try:
            logger.info("Loading Whisper model...")
            # Use smaller model for faster loading
            model_name = "base"
            
            # Check for GPU availability
            gpu_available = False
            if TORCH_AVAILABLE:
                try:
                    gpu_available = torch.cuda.is_available()
                    if gpu_available:
                        logger.info("CUDA available, using GPU acceleration")
                    else:
                        logger.info("Using CPU for Whisper")
                except Exception as e:
                    logger.warning(f"GPU check failed: {e}")
            
            app_state.asr_model = whisper.load_model(model_name)
            logger.info(f"[OK] Whisper model '{model_name}' loaded successfully!")
        except Exception as e:
            logger.error(f"[ERROR] Whisper model loading failed: {e}")
            app_state.asr_model = None
    else:
        logger.warning("[WARN] Whisper not available")
        app_state.asr_model = None
    
    # Initialize speech_recognition fallback
    if SPEECH_RECOGNITION_AVAILABLE:
        try:
            app_state.recognizer = sr.Recognizer()
            # Configure recognizer settings
            app_state.recognizer.energy_threshold = 300
            app_state.recognizer.dynamic_energy_threshold = True
            logger.info("[OK] SpeechRecognition initialized with optimized settings!")
        except Exception as e:
            logger.error(f"[ERROR] SpeechRecognition initialization failed: {e}")
            app_state.recognizer = None
    else:
        logger.warning("[WARN] SpeechRecognition not available")
        app_state.recognizer = None
    
    app_state.is_ready = True

def validate_audio_file(content: bytes, filename: str) -> Dict[str, Any]:
    """Validate audio file before processing"""
    validation_result = {
        "is_valid": True,
        "errors": [],
        "file_size": len(content),
        "file_type": filename.split('.')[-1].lower() if '.' in filename else "unknown"
    }
    
    # Check file size
    if len(content) > config.MAX_FILE_SIZE:
        validation_result["is_valid"] = False
        validation_result["errors"].append(f"File size exceeds limit of {config.MAX_FILE_SIZE} bytes")
    
    # Check if file is empty
    if len(content) == 0:
        validation_result["is_valid"] = False
        validation_result["errors"].append("File is empty")
    
    # Basic audio format validation
    if len(content) < 100:
        validation_result["is_valid"] = False
        validation_result["errors"].append("File appears to be too small for audio content")
    
    return validation_result

def generate_cache_key(endpoint: str, data: Any) -> str:
    """Generate cache key from endpoint and data"""
    data_str = json.dumps(data, sort_keys=True) if isinstance(data, dict) else str(data)
    return hashlib.md5(f"{endpoint}:{data_str}".encode()).hexdigest()

@app.get("/")
async def root():
    """Root endpoint with comprehensive status information"""
    uptime = time.time() - app_state.startup_time if app_state.startup_time else 0
    
    return {
        "message": "Speaking Assistant API is running!",
        "version": "2.0.0",
        "status": "healthy" if app_state.is_ready else "starting",
        "uptime_seconds": uptime,
        "models": {
            "whisper_available": WHISPER_AVAILABLE and app_state.asr_model is not None,
            "speech_recognition_available": SPEECH_RECOGNITION_AVAILABLE and app_state.recognizer is not None,
            "text_to_speech_available": GTTS_AVAILABLE,
            "audio_processing_available": PYDUB_AVAILABLE
        },
        "dependencies": dependencies_status,
        "timestamp": time.time()
    }

@app.post("/speech-to-text")
async def speech_to_text(
    audio: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    rate_limiter: bool = Depends(get_rate_limiter)
):
    """Convert speech to text using available methods with enhanced validation"""
    
    # Validate file type
    if audio.content_type not in config.ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio type. Allowed types: {config.ALLOWED_AUDIO_TYPES}"
        )
    
    try:
        # Read and validate audio file
        content = await audio.read()
        validation = validate_audio_file(content, audio.filename)
        
        if not validation["is_valid"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio file: {', '.join(validation['errors'])}"
            )
        
        # Generate cache key for identical requests
        cache_key = generate_cache_key("speech-to-text", {
            "content_hash": hashlib.md5(content).hexdigest(),
            "filename": audio.filename
        })
        
        # Check cache
        cached_result = response_cache.get(cache_key)
        if cached_result:
            logger.info("Serving speech-to-text from cache")
            return cached_result
        
        # Process audio
        result = await process_audio_transcription(content, audio.filename)
        
        # Cache successful results
        if result.get("text") and result.get("text") != "No speech detected":
            response_cache.set(cache_key, result)
        
        return result
    
    except asyncio.TimeoutError:
        raise HTTPException(status_code=408, detail="Audio processing timeout")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Speech-to-text processing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

async def process_audio_transcription(content: bytes, filename: str) -> Dict[str, Any]:
    """Process audio transcription with fallback methods"""
    methods_tried = []
    errors = []
    
    # Method 1: Whisper
    if app_state.asr_model is not None:
        try:
            result = await _transcribe_with_whisper(content, filename)
            methods_tried.append("whisper")
            if result["text"] and result["text"] != "No speech detected":
                result["methods_tried"] = methods_tried
                return result
        except Exception as e:
            errors.append(f"whisper: {str(e)}")
            methods_tried.append("whisper(failed)")
    
    # Method 2: SpeechRecognition
    if app_state.recognizer is not None:
        try:
            result = await _transcribe_with_speech_recognition(content, filename)
            methods_tried.append("speech_recognition")
            if result["text"] and "could not understand" not in result["text"].lower():
                result["methods_tried"] = methods_tried
                return result
        except Exception as e:
            errors.append(f"speech_recognition: {str(e)}")
            methods_tried.append("speech_recognition(failed)")
    
    # All methods failed
    raise HTTPException(
        status_code=500,
        detail={
            "message": "All speech recognition methods failed",
            "methods_tried": methods_tried,
            "errors": errors
        }
    )

async def _transcribe_with_whisper(content: bytes, filename: str) -> Dict[str, Any]:
    """Transcribe using Whisper with enhanced error handling"""
    temp_path = None
    try:
        # Create temporary file with proper extension
        file_ext = '.wav'  # Default extension
        if filename.lower().endswith(('.mp3', '.m4a', '.ogg')):
            file_ext = os.path.splitext(filename)[1]
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Transcribe with configurable parameters
        result = app_state.asr_model.transcribe(
            temp_path,
            fp16=False,  # Disable FP16 to avoid potential issues
            language='en'
        )
        
        transcription = result["text"].strip()
        confidence = result.get("confidence", 0.0)
        
        if not transcription:
            transcription = "No speech detected"
        
        return {
            "text": transcription,
            "method": "whisper",
            "confidence": confidence,
            "language": result.get("language", "en"),
            "duration": result.get("duration", 0)
        }
    
    except Exception as e:
        logger.error(f"Whisper transcription error: {e}")
        raise
    finally:
        # Cleanup temporary file
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file {temp_path}: {e}")

async def _transcribe_with_speech_recognition(content: bytes, filename: str) -> Dict[str, Any]:
    """Transcribe using speech_recognition library with enhanced features"""
    temp_path = None
    try:
        # Save audio to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Use speech_recognition with multiple fallbacks
        with sr.AudioFile(temp_path) as source:
            # Adjust for ambient noise
            app_state.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = app_state.recognizer.record(source)
            
            try:
                text = app_state.recognizer.recognize_google(audio_data)
                return {
                    "text": text,
                    "method": "speech_recognition",
                    "confidence": 0.5,
                    "language": "en"
                }
            except sr.UnknownValueError:
                return {
                    "text": "Could not understand audio",
                    "method": "speech_recognition",
                    "confidence": 0.0,
                    "language": "en"
                }
            except sr.RequestError as e:
                raise Exception(f"Speech recognition service error: {e}")
    
    except Exception as e:
        logger.error(f"SpeechRecognition error: {e}")
        raise
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file {temp_path}: {e}")

@app.post("/text-to-speech")
async def text_to_speech(
    request: dict,
    background_tasks: BackgroundTasks = None,
    rate_limiter: bool = Depends(get_rate_limiter)
):
    """Convert text to speech with enhanced features"""
    try:
        text = request.get("text", "").strip()
        language = request.get("language", "en")
        slow = request.get("slow", False)
        
        if not text:
            raise HTTPException(status_code=400, detail="Text is required")
        
        # Validate text length
        if len(text) > 1000:
            raise HTTPException(status_code=400, detail="Text too long (max 1000 characters)")
        
        # Generate cache key
        cache_key = generate_cache_key("text-to-speech", {
            "text": text,
            "language": language,
            "slow": slow
        })
        
        # Check cache
        cached_result = response_cache.get(cache_key)
        if cached_result:
            logger.info("Serving text-to-speech from cache")
            return cached_result
        
        if not GTTS_AVAILABLE:
            raise HTTPException(status_code=503, detail="Text-to-speech service unavailable")
        
        # Generate speech
        tts = gTTS(text=text, lang=language, slow=slow)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        result = {
            "audio_content": audio_buffer.getvalue().hex(),
            "text": text,
            "language": language,
            "slow": slow,
            "audio_size_bytes": len(audio_buffer.getvalue()),
            "message": "Audio generated successfully"
        }
        
        # Cache result
        response_cache.set(cache_key, result, ttl=3600)
        
        return result
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Text-to-speech error: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating speech: {str(e)}")

@app.post("/generate-response")
async def generate_response(request: dict):
    """Generate a conversational response"""
    try:
        user_input = request.get("user_input", "").strip()
        
        if not user_input:
            return {"response": "I didn't hear anything. Could you please speak again?"}
        
        # Enhanced response logic
        user_input_lower = user_input.lower()
        
        # Basic conversation patterns
        if any(word in user_input_lower for word in ["hello", "hi", "hey", "greetings"]):
            response = "Hello! I'm your speaking assistant. How can I help you practice today?"
        elif any(word in user_input_lower for word in ["how are you", "how do you do"]):
            response = "I'm doing great! I'm here to help you improve your speaking skills. What would you like to talk about?"
        elif any(word in user_input_lower for word in ["thank you", "thanks"]):
            response = "You're welcome! I'm happy to help you practice."
        elif any(word in user_input_lower for word in ["bye", "goodbye", "see you"]):
            response = "Goodbye! Keep practicing and you'll keep improving!"
        elif "?" in user_input:
            response = "That's an interesting question! What are your thoughts on this topic?"
        elif len(user_input.split()) < 3:
            response = "Could you please elaborate a bit more? I'd love to hear your full thoughts."
        else:
            # Generic engaging response
            responses = [
                "That's really interesting! Tell me more about that.",
                "I appreciate you sharing that. How did that make you feel?",
                "That's a great point! What else would you like to discuss?",
                "Thank you for sharing. Could you expand on that idea?",
                "I understand what you're saying. What are your thoughts on related topics?"
            ]
            import random
            response = random.choice(responses)
        
        return {"response": response}
    
    except Exception as e:
        logger.error(f"Response generation error: {e}")
        return {"response": "I encountered an error. Could you please try again?"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "whisper_available": app_state.asr_model is not None,
        "speech_recognition_available": app_state.recognizer is not None,
        "dependencies": dependencies_status
    }

@app.get("/cache/status")
async def cache_status():
    """Get cache statistics"""
    return {
        "cache_size": len(response_cache._cache),
        "cache_ttl": config.CACHE_TTL
    }

@app.post("/cache/clear")
async def clear_cache():
    """Clear response cache"""
    response_cache._cache.clear()
    return {"message": "Cache cleared successfully"}

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "path": request.url.path,
            "method": request.method
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "path": request.url.path,
            "method": request.method
        }
    )

if __name__ == "__main__":
    import uvicorn
    
    # Production configuration
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True,
        timeout_keep_alive=5,
        limit_max_requests=1000
    )
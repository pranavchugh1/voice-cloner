import os
import modal

# ------------------------------------------------------------------
# 🔑 AUTHENTICATION (Load from .env or environment)
# ------------------------------------------------------------------
# Create a .env file with: MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, HF_TOKEN
from dotenv import load_dotenv
load_dotenv()

MODAL_TOKEN_ID = os.environ.get("MODAL_TOKEN_ID", "")
MODAL_TOKEN_SECRET = os.environ.get("MODAL_TOKEN_SECRET", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# ------------------------------------------------------------------
# ⚙️ OPTIMAL SETTINGS FOR REALISTIC VOICE CLONING
# ------------------------------------------------------------------
INFERENCE_CONFIG = {
    "nfe_step": 32,          # Number of function evaluations (32 = high quality)
    "cfg_strength": 2.0,     # Classifier-free guidance (2.0 = natural)
    "speed": 1.0,            # Speech speed (1.0 = normal)
    "sway_sampling_coef": -1.0,  # Sway sampling for better quality
    "seed": -1,              # Random seed (-1 = random)
}

# ------------------------------------------------------------------
# 📦 IMAGE DEFINITION - LATEST F5-TTS FROM PIP
# ------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "espeak-ng", "libsndfile1")
    .pip_install(
        "torch==2.4.0+cu124",
        "torchaudio==2.4.0+cu124",
        "--extra-index-url=https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "f5-tts",  # Latest stable version from PyPI
        "soundfile",
        "numpy<2.0",
        "transformers",
        "accelerate",
        "librosa",
        "einops",
        "vocos",
        "pydub",
        "cached_path",
        "huggingface_hub",
        "tqdm",
    )
)

app = modal.App("f5-tts-cloner-v2", image=image)

# Volume to cache model weights
model_cache = modal.Volume.from_name("f5-tts-models-v2", create_if_missing=True)
CACHE_DIR = "/cache/huggingface"

# ------------------------------------------------------------------
# 💾 CPU MODEL DOWNLOADER
# ------------------------------------------------------------------
@app.function(
    volumes={"/cache": model_cache},
    cpu=2.0,
    timeout=600,
)
def download_models():
    """Downloads models using CPU container to save GPU costs."""
    import os
    os.environ["HF_HOME"] = CACHE_DIR
    from huggingface_hub import hf_hub_download

    print("📦 Checking models in persistent volume...")

    # Download F5-TTS model
    f5_path = os.path.join(CACHE_DIR, "hub/models--SWivid--F5-TTS")
    if not os.path.exists(f5_path):
        print("⬇️  Downloading F5-TTS model...")
        hf_hub_download(
            repo_id="SWivid/F5-TTS",
            filename="F5TTS_Base/model_1200000.safetensors",
            cache_dir=CACHE_DIR,
            local_files_only=False,
        )
        print("✅ F5-TTS model downloaded!")
    else:
        print("✅ F5-TTS model already cached.")

    # Download Vocos vocoder
    vocos_path = os.path.join(CACHE_DIR, "hub/models--charactr--vocos-mel-24khz")
    if not os.path.exists(vocos_path):
        print("⬇️  Downloading Vocos vocoder...")
        hf_hub_download(
            repo_id="charactr/vocos-mel-24khz",
            filename="pytorch_model.bin",
            cache_dir=CACHE_DIR,
            local_files_only=False,
        )
        print("✅ Vocos vocoder downloaded!")
    else:
        print("✅ Vocos vocoder already cached.")

    print("✨ All models ready!")

# ------------------------------------------------------------------
# 🧠 GPU INFERENCE CLASS - COMPLETE REWRITE WITH LATEST API
# ------------------------------------------------------------------
@app.cls(
    gpu="A10G",
    scaledown_window=300,
    volumes={"/cache": model_cache},
)
class F5TTS:
    def __init__(self):
        self.model = None
        self.vocoder = None
        self.device = None

    @modal.enter()
    def load_model(self):
        """Load model into GPU memory when container starts."""
        import torch
        import os
        os.environ["HF_HOME"] = CACHE_DIR

        from huggingface_hub import hf_hub_download
        from f5_tts.infer.utils_infer import load_vocoder, load_model
        from f5_tts.model import DiT

        print("🔄 Loading F5-TTS model...")

        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🖥️  Using device: {self.device}")

        # Load vocoder
        print("🔄 Loading vocoder...")
        self.vocoder = load_vocoder(
            vocoder_name="vocos",
            is_local=False,
            local_path="",
            device=self.device,
        )
        print("✅ Vocoder loaded")

        # Get model checkpoint path
        ckpt_path = hf_hub_download(
            repo_id="SWivid/F5-TTS",
            filename="F5TTS_Base/model_1200000.safetensors",
            cache_dir=CACHE_DIR,
            local_files_only=True,
        )
        print(f"📁 Model checkpoint: {ckpt_path}")

        # Model configuration for F5TTS_Base
        model_cfg = dict(
            dim=1024,
            depth=22,
            heads=16,
            ff_mult=2,
            text_dim=512,
            conv_layers=4,
        )

        # Load model with explicit device
        print("🔄 Loading DiT model...")
        self.model = load_model(
            model_cls=DiT,
            model_cfg=model_cfg,
            ckpt_path=ckpt_path,
            mel_spec_type="vocos",
            vocab_file="",
            ode_method="euler",
            use_ema=True,
            device=self.device,
        )

        # Ensure eval mode
        self.model.eval()
        print("✅ Model loaded and ready!")

    @modal.method()
    def generate_voice(
        self,
        text: str,
        reference_audio_bytes: bytes,
        reference_text: str = "",
        nfe_step: int = 32,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        sway_sampling_coef: float = -1.0,
        seed: int = -1,
    ) -> bytes:
        """Generate speech in the cloned voice."""
        import tempfile
        import io
        import torch
        import soundfile as sf
        import numpy as np

        from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text

        print(f"🎙️ Generating: '{text[:50]}...' " if len(text) > 50 else f"🎙️ Generating: '{text}'")

        # Set seed if specified
        if seed >= 0:
            torch.manual_seed(seed)
            np.random.seed(seed)

        # Save reference audio to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as ref_file:
            ref_file.write(reference_audio_bytes)
            ref_path = ref_file.name

        try:
            # Preprocess reference audio
            print("🔄 Preprocessing reference audio...")
            ref_audio, ref_text = preprocess_ref_audio_text(ref_path, reference_text)
            print(f"📝 Reference text: '{ref_text[:50]}...'" if len(ref_text) > 50 else f"📝 Reference text: '{ref_text}'")

            # Run inference
            print("🔄 Running inference...")

            # The latest infer_process signature
            audio, final_sample_rate, spectrogram = infer_process(
                ref_audio=ref_audio,
                ref_text=ref_text,
                gen_text=text,
                model_obj=self.model,
                vocoder=self.vocoder,
                mel_spec_type="vocos",
                speed=speed,
                nfe_step=nfe_step,
                cfg_strength=cfg_strength,
                sway_sampling_coef=sway_sampling_coef,
                device=self.device,
            )

            # Process output
            if isinstance(audio, torch.Tensor):
                audio = audio.cpu().numpy()

            # Ensure correct dtype and range
            audio = audio.astype(np.float32)
            audio = np.clip(audio, -1.0, 1.0)

            # Save to bytes
            buffer = io.BytesIO()
            sf.write(buffer, audio, final_sample_rate, format="WAV", subtype="PCM_16")
            buffer.seek(0)

            duration = len(audio) / final_sample_rate
            print(f"✅ Generated {duration:.2f}s of audio")

            return buffer.read()

        finally:
            # Cleanup
            import os
            if os.path.exists(ref_path):
                os.unlink(ref_path)

    @modal.method()
    def generate_long_text(
        self,
        text: str,
        reference_audio_bytes: bytes,
        reference_text: str = "",
        max_chars_per_chunk: int = 200,
        **kwargs
    ) -> bytes:
        """Generate speech for longer texts by splitting into chunks."""
        import io
        from pydub import AudioSegment

        # Split text
        chunks = self._split_text(text, max_chars_per_chunk)
        print(f"📄 Processing {len(chunks)} text chunks...")

        # Generate audio for each chunk
        audio_segments = []
        for i, chunk in enumerate(chunks):
            print(f"   [{i+1}/{len(chunks)}] {chunk[:30]}...")
            audio_bytes = self.generate_voice.local(
                chunk,
                reference_audio_bytes,
                reference_text,
                **kwargs
            )
            audio_segments.append(AudioSegment.from_wav(io.BytesIO(audio_bytes)))

        # Concatenate
        combined = audio_segments[0]
        for segment in audio_segments[1:]:
            combined += segment

        # Export
        buffer = io.BytesIO()
        combined.export(buffer, format="wav")
        buffer.seek(0)
        return buffer.read()

    def _split_text(self, text: str, max_chars: int) -> list:
        """Split text into chunks at sentence boundaries."""
        import re

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= max_chars:
                current_chunk += (" " if current_chunk else "") + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks if chunks else [text]


# ------------------------------------------------------------------
# 🏃 LOCAL ENTRYPOINT
# ------------------------------------------------------------------
@app.local_entrypoint()
def main(
    text: str = "मैं आज भी फेंके हुए पैसे नहीं उठाता। रिश्ते में तो हम तुम्हारे बाप लगते हैं, नाम है शहंशाह।",
    reference: str = "reference_voice.wav",
    output: str = "output_voice_new.wav",
    ref_text: str = "",
):
    """Clone a voice and generate speech."""
    import os

    print("=" * 60)
    print("🎤 F5-TTS Voice Cloner on Modal (NEW VERSION)")
    print("=" * 60)

    # Check reference audio exists
    if not os.path.exists(reference):
        print(f"\n❌ Error: Reference audio not found: '{reference}'")
        print("\n📋 Instructions:")
        print("   1. Place a WAV file named 'reference_voice.wav' in this folder")
        print("   2. Use 15-30 seconds of clear speech for best results")
        print("   3. Run this script again")
        return

    # STEP 1: Download models on CPU
    print(f"\n💾 Step 1: Ensuring models are downloaded...")
    download_models.remote()

    # Read reference audio
    print(f"\n📂 Loading reference: {reference}")
    with open(reference, "rb") as f:
        ref_bytes = f.read()

    file_size_mb = len(ref_bytes) / (1024 * 1024)
    print(f"   File size: {file_size_mb:.2f} MB")

    # Display settings
    print(f"\n⚙️  Inference Settings:")
    print(f"   • NFE Steps: {INFERENCE_CONFIG['nfe_step']}")
    print(f"   • CFG Strength: {INFERENCE_CONFIG['cfg_strength']}")
    print(f"   • Speed: {INFERENCE_CONFIG['speed']}x")

    print(f"\n📝 Text to generate:")
    print(f"   {text}")

    # STEP 2: Run inference on GPU
    print(f"\n🚀 Step 2: Generating audio...")
    model = F5TTS()

    audio_data = model.generate_voice.remote(
        text=text,
        reference_audio_bytes=ref_bytes,
        reference_text=ref_text,
        **INFERENCE_CONFIG
    )

    # Save result
    with open(output, "wb") as f:
        f.write(audio_data)

    output_size_mb = len(audio_data) / (1024 * 1024)
    print(f"\n✅ Success! Saved to: {output}")
    print(f"   Output size: {output_size_mb:.2f} MB")
    print("=" * 60)


# ------------------------------------------------------------------
# 🌐 WEB ENDPOINT
# ------------------------------------------------------------------
@app.function()
@modal.web_endpoint(method="POST")
def api_generate(data: dict):
    """REST API endpoint for voice generation."""
    import base64

    text = data.get("text", "")
    ref_audio_b64 = data.get("reference_audio_base64", "")
    ref_text = data.get("reference_text", "")

    if not text or not ref_audio_b64:
        return {"error": "Missing 'text' or 'reference_audio_base64'"}

    ref_bytes = base64.b64decode(ref_audio_b64)

    model = F5TTS()
    audio_bytes = model.generate_voice.remote(
        text=text,
        reference_audio_bytes=ref_bytes,
        reference_text=ref_text,
        **INFERENCE_CONFIG
    )

    return {
        "audio_base64": base64.b64encode(audio_bytes).decode(),
        "format": "wav"
    }
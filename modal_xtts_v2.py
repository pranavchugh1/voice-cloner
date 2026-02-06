import os
import modal

# ------------------------------------------------------------------
# 🔑 AUTHENTICATION (Load from .env or environment)
# ------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()

MODAL_TOKEN_ID = os.environ.get("MODAL_TOKEN_ID", "")
MODAL_TOKEN_SECRET = os.environ.get("MODAL_TOKEN_SECRET", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# ------------------------------------------------------------------
# ⚙️ OPTIMAL SETTINGS FOR MAXIMUM REALISM & VOICE RESEMBLANCE
# ------------------------------------------------------------------
INFERENCE_CONFIG = {
    "temperature": 0.65,
    "top_k": 50,
    "top_p": 0.85,
    "repetition_penalty": 10.0,
    "length_penalty": 1.0,
    "speed": 1.0,
    "enable_text_splitting": True,
    "gpt_cond_len": 12,
    "gpt_cond_chunk_len": 4,
}

# ------------------------------------------------------------------
# 📦 IMAGE DEFINITION - XTTS v2 OPTIMIZED
# ------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "espeak-ng", "libsndfile1", "git-lfs")
    .pip_install(
        "torch==2.4.0",
        "torchaudio==2.4.0",
        extra_options="--index-url=https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "transformers==4.40.0",
        "TTS==0.21.3",
        "soundfile",
        "numpy<2.0",
        "accelerate",
        "librosa",
        "einops",
        "pydub",
        "huggingface_hub",
        "tqdm",
        "scipy",
    )
)

app = modal.App("xtts-v2-cloner", image=image)

model_cache = modal.Volume.from_name("xtts-v2-models", create_if_missing=True)
CACHE_DIR = "/cache/huggingface"

# ------------------------------------------------------------------
# 💾 CPU MODEL DOWNLOADER
# ------------------------------------------------------------------
@app.function(
    volumes={"/cache": model_cache},
    cpu=2.0,
    timeout=1200,
)
def download_models():
    import os
    import subprocess
    os.environ["HF_HOME"] = CACHE_DIR
    
    print("📦 Setting up XTTS v2 models...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    model_path = os.path.join(CACHE_DIR, "coqui/XTTS-v2")
    if not os.path.exists(model_path) or len(os.listdir(model_path)) <= 5:
        print("⬇️  Downloading XTTS v2 model...")
        os.makedirs(model_path, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://huggingface.co/coqui/XTTS-v2", model_path],
            check=True,
        )
        print("✅ XTTS v2 model downloaded!")
    else:
        print("✅ XTTS v2 model already cached.")
    
    print("✨ All models ready!")

# ------------------------------------------------------------------
# 🧠 GPU INFERENCE CLASS - XTTS v2
# ------------------------------------------------------------------
@app.cls(
    gpu="A10G",
    scaledown_window=300,
    volumes={"/cache": model_cache},
)
class XTTSCloner:
    model = None
    config = None
    device = None

    @modal.enter()
    def load_model(self):
        import torch
        import os
        os.environ["HF_HOME"] = CACHE_DIR
        
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        
        print("🔄 Loading XTTS v2 model...")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🖥️  Using device: {self.device}")
        
        model_path = os.path.join(CACHE_DIR, "coqui/XTTS-v2")
        config_path = os.path.join(model_path, "config.json")
        
        print(f"📁 Loading config from: {config_path}")
        self.config = XttsConfig()
        self.config.load_json(config_path)
        
        print("🔄 Initializing model...")
        self.model = Xtts.init_from_config(self.config)
        
        print("🔄 Loading checkpoint...")
        self.model.load_checkpoint(self.config, checkpoint_dir=model_path, eval=True)
        
        self.model.to(self.device)
        self.model.eval()
        
        print("✅ XTTS v2 model loaded and ready!")

    @modal.method()
    def generate_voice(
        self,
        text: str,
        reference_audio_bytes: bytes,
        reference_text: str = "",
        temperature: float = 0.65,
        top_k: int = 50,
        top_p: float = 0.85,
        repetition_penalty: float = 10.0,
        length_penalty: float = 1.0,
        speed: float = 1.0,
        enable_text_splitting: bool = True,
        gpt_cond_len: int = 12,
        gpt_cond_chunk_len: int = 4,
    ) -> bytes:
        import tempfile
        import io
        import torch
        import soundfile as sf
        import numpy as np

        from TTS.tts.models.xtts import Xtts

        print(f"🎙️ Generating: '{text[:50]}...' " if len(text) > 50 else f"🎙️ Generating: '{text}'")
        print(f"⚙️  Settings: temp={temperature}, top_k={top_k}, top_p={top_p}, speed={speed}")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as ref_file:
            ref_file.write(reference_audio_bytes)
            ref_path = ref_file.name

        try:
            print("🔄 Computing speaker latents...")
            gpt_cond_latent, speaker_embedding = self.model.get_conditioning_latents(
                audio_path=[ref_path],
                gpt_cond_len=gpt_cond_len,
                gpt_cond_chunk_len=gpt_cond_chunk_len,
                max_ref_length=30,
                sound_norm_refs=False,
            )

            print("🔄 Running inference...")
            with torch.no_grad():
                outputs = self.model.inference(
                    text=text,
                    language="en",
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=temperature,
                    length_penalty=length_penalty,
                    repetition_penalty=repetition_penalty,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=True,
                    speed=speed,
                    enable_text_splitting=enable_text_splitting,
                )

            audio = outputs["wav"]
            sample_rate = 24000

            if isinstance(audio, torch.Tensor):
                audio = audio.cpu().numpy()

            if len(audio.shape) > 1:
                audio = audio.squeeze()

            audio = audio.astype(np.float32)

            if np.abs(audio).max() > 1.0:
                audio = audio / np.abs(audio).max()

            buffer = io.BytesIO()
            sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
            buffer.seek(0)

            duration = len(audio) / sample_rate
            print(f"✅ Generated {duration:.2f}s of audio at {sample_rate}Hz")

            return buffer.read()

        finally:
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
        import io
        from pydub import AudioSegment
        import re

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= max_chars_per_chunk:
                current_chunk += (" " if current_chunk else "") + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        if not chunks:
            chunks = [text]

        print(f"📄 Processing {len(chunks)} text chunks...")

        audio_segments = []
        for i, chunk in enumerate(chunks):
            print(f"   [{i+1}/{len(chunks)}] {chunk[:40]}...")
            audio_bytes = self.generate_voice.local(
                chunk,
                reference_audio_bytes,
                reference_text,
                **kwargs
            )
            audio_segments.append(AudioSegment.from_wav(io.BytesIO(audio_bytes)))

        print("🔄 Concatenating audio segments...")
        combined = audio_segments[0]
        for segment in audio_segments[1:]:
            combined = combined.append(segment, crossfade=50)

        buffer = io.BytesIO()
        combined.export(buffer, format="wav", parameters=["-ar", "24000"])
        buffer.seek(0)
        return buffer.read


# ------------------------------------------------------------------
# 🏃 LOCAL ENTRYPOINT
# ------------------------------------------------------------------
@app.local_entrypoint()
def main(
    text: str = "मैं आज भी फेंके हुए पैसे नहीं उठाता। रिश्ते में तो हम तुम्हारे बाप लगते हैं, नाम है शहंशाह।",
    reference: str = "reference_voice.wav",
    output: str = "output_xtts_v2.wav",
    ref_text: str = "",
    language: str = "en",
):
    import os

    print("=" * 60)
    print("🎤 XTTS v2 Voice Cloner on Modal")
    print("   Best open-source voice cloning model")
    print("=" * 60)

    if not os.path.exists(reference):
        print(f"\n❌ Error: Reference audio not found: '{reference}'")
        print("\n📋 Instructions:")
        print("   1. Place a WAV file named 'reference_voice.wav' in this folder")
        print("   2. Use 6-30 seconds of clear speech for best results")
        print("   3. Higher quality reference = higher quality output")
        print("   4. Run this script again")
        return

    print(f"\n💾 Step 1: Ensuring XTTS v2 model is downloaded...")
    print("   (This takes ~10-15 minutes on first run)")
    download_models.remote()

    print(f"\n📂 Loading reference: {reference}")
    with open(reference, "rb") as f:
        ref_bytes = f.read()

    file_size_mb = len(ref_bytes) / (1024 * 1024)
    print(f"   File size: {file_size_mb:.2f} MB")

    print(f"\n⚙️  Inference Settings (Optimized for Quality):")
    print(f"   • Temperature: {INFERENCE_CONFIG['temperature']} (lower = more accurate)")
    print(f"   • Top-K: {INFERENCE_CONFIG['top_k']}")
    print(f"   • Top-P: {INFERENCE_CONFIG['top_p']}")
    print(f"   • Repetition Penalty: {INFERENCE_CONFIG['repetition_penalty']} (prevents artifacts)")
    print(f"   • Speed: {INFERENCE_CONFIG['speed']}x")
    print(f"   • Conditioning Length: {INFERENCE_CONFIG['gpt_cond_len']}s")
    print(f"   • Language: {language}")

    print(f"\n📝 Text to generate:")
    print(f'   "{text}"')

    print(f"\n🚀 Step 2: Generating audio with XTTS v2 (GPU A10G)...")
    print("   This may take 30-60 seconds depending on text length...")

    model = XTTSCloner()

    audio_data = model.generate_voice.remote(
        text=text,
        reference_audio_bytes=ref_bytes,
        reference_text=ref_text,
        **INFERENCE_CONFIG
    )

    with open(output, "wb") as f:
        f.write(audio_data)

    output_size_mb = len(audio_data) / (1024 * 1024)
    print(f"\n✅ Success! Saved to: {output}")
    print(f"   Output size: {output_size_mb:.2f} MB")
    print("=" * 60)
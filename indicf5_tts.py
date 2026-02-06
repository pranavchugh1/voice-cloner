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
# 📦 IMAGE DEFINITION (IndicF5 for Hindi/Indian Languages)
# ------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "espeak-ng")
    .pip_install(
        "torch>=2.0.0,<2.6.0",
        "torchaudio>=2.0.0",
        "transformers==4.49.0",
        "soundfile",
        "numpy<2.0",
        "accelerate>=0.26.0",
        "librosa",
        "pydub",
        "huggingface_hub",
        "safetensors",
    )
    # Install IndicF5 from GitHub
    .run_commands("pip install git+https://github.com/ai4bharat/IndicF5.git")
    # Pre-download model files during image build
    .run_commands(
        f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('ai4bharat/IndicF5', token='{HF_TOKEN}')\""
    )
)

app = modal.App("indicf5-voice-cloner-fixed", image=image)

# ------------------------------------------------------------------
# 🧠 GPU INFERENCE CLASS (Model loads directly on GPU)
# ------------------------------------------------------------------
@app.cls(
    gpu="A10G",
    scaledown_window=300,
)
class IndicF5TTS:
    model: object = None
    vocoder: object = None

    @modal.enter()
    def load_model(self):
        """Load IndicF5 model with proper EMA weight loading."""
        import os
        import torch
        from huggingface_hub import login, hf_hub_download
        from safetensors.torch import load_file
        
        os.environ["HF_TOKEN"] = HF_TOKEN
        login(token=HF_TOKEN)
        
        print("🔄 Loading IndicF5 model with EMA weights...")
        
        # 🔥 CRITICAL FIX 1: Monkey-patch torch.compile BEFORE importing transformers
        original_torch_compile = torch.compile
        def dummy_compile(model, *args, **kwargs):
            return model
        torch.compile = dummy_compile
        
        try:
            from transformers import AutoModel
            from f5_tts.infer.utils_infer import load_model, load_vocoder
            from f5_tts.model import DiT
            
            # 🔥 CRITICAL FIX 2: Load the wrapper model first
            wrapper_model = AutoModel.from_pretrained(
                "ai4bharat/IndicF5",
                trust_remote_code=True,
                token=HF_TOKEN,
                low_cpu_mem_usage=False,
                device_map=None,
            )
            
            # 🔥 CRITICAL FIX 3: Extract vocoder from wrapper
            self.vocoder = wrapper_model.vocoder
            
            # 🔥 CRITICAL FIX 4: Load EMA model weights properly
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # Download and load the actual checkpoint
            safetensors_path = hf_hub_download(
                repo_id="ai4bharat/IndicF5",
                filename="model.safetensors",
                token=HF_TOKEN
            )
            print(f"📦 Loading EMA weights from {safetensors_path}")
            
            # Load state dict
            state_dict = load_file(safetensors_path, device=str(device))
            
            # 🔥 CRITICAL FIX 5: Initialize EMA model with correct architecture
            vocab_path = hf_hub_download(
                repo_id="ai4bharat/IndicF5",
                filename="checkpoints/vocab.txt",
                token=HF_TOKEN
            )
            
            # Create the base model (DiT architecture)
            self.model = load_model(
                DiT,
                dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
                mel_spec_type="vocos",
                vocab_file=vocab_path,
                device=device,
            )
            
            # 🔥 CRITICAL FIX 6: Load EMA weights into model.ema_model (not directly into model)
            # The checkpoint has 'ema_model._orig_mod.' prefix that needs to be stripped to '_orig_mod.' then removed
            ema_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith('ema_model.'):
                    # Remove 'ema_model.' prefix first
                    new_key = key[len('ema_model.'):]
                    # Also remove '_orig_mod.' if present (from torch.compile)
                    if new_key.startswith('_orig_mod.'):
                        new_key = new_key[len('_orig_mod.'):]
                    ema_state_dict[new_key] = value
            
            # 🔥 CRITICAL FIX 7: Load into ema_model, not the main model
            # The EMA model is typically accessed via model.ema_model in F5-TTS
            if hasattr(self.model, 'ema_model'):
                print("📦 Loading weights into model.ema_model")
                missing, unexpected = self.model.ema_model.load_state_dict(ema_state_dict, strict=False)
            else:
                print("📦 Loading weights directly into model (no ema_model attribute found)")
                missing, unexpected = self.model.load_state_dict(ema_state_dict, strict=False)
            
            if missing:
                print(f"⚠️  Missing keys: {len(missing)}")
                if len(missing) < 10:
                    for k in missing:
                        print(f"    - {k}")
            if unexpected:
                print(f"⚠️  Unexpected keys: {len(unexpected)}")
                if len(unexpected) < 10:
                    for k in unexpected:
                        print(f"    - {k}")
            
            print(f"✅ Loaded EMA model with {len(ema_state_dict)} parameters")
            print("✅ IndicF5 model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            torch.compile = original_torch_compile

    @modal.method()
    def generate_voice(
        self, 
        text: str, 
        reference_audio_bytes: bytes, 
        reference_text: str,
    ) -> bytes:
        """
        Generate speech in the cloned voice using IndicF5.
        
        Args:
            text: Hindi text to synthesize (in Devanagari script)
            reference_audio_bytes: Reference audio file bytes
            reference_text: Transcript of reference audio (REQUIRED, in Devanagari)
            
        Returns:
            Generated audio as WAV bytes
        """
        import tempfile
        import io
        import soundfile as sf
        import numpy as np
        import torch
        import librosa
        
        print(f"🎙️ Generating: '{text[:50]}...' " if len(text) > 50 else f"🎙️ Generating: '{text}'")
        print(f"📝 Reference text: '{reference_text[:50]}...'" if len(reference_text) > 50 else f"📝 Reference text: '{reference_text}'")
        
        # Save reference audio to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as ref_file:
            ref_file.write(reference_audio_bytes)
            ref_path = ref_file.name
        
        try:
            # Load and check reference audio
            ref_audio, sr = librosa.load(ref_path, sr=24000)
            ref_duration = len(ref_audio) / 24000
            print(f"📊 Reference audio duration: {ref_duration:.2f}s")
            
            # Ensure model is in eval mode
            self.model.eval()
            
            # 🔥 CRITICAL: Use the model's inference method directly
            with torch.no_grad():
                from f5_tts.infer.utils_infer import infer_process
                
                # Run inference - ref_audio should be the FILE PATH, not the loaded audio
                audio, sample_rate, _ = infer_process(
                    ref_audio=ref_path,  # Pass file path string
                    ref_text=reference_text,
                    gen_text=text,
                    model_obj=self.model,
                    vocoder=self.vocoder,
                    mel_spec_type="vocos",
                )
            
            # Handle output
            if isinstance(audio, torch.Tensor):
                audio = audio.cpu().numpy()
            
            # Ensure correct shape
            if len(audio.shape) > 1:
                audio = audio.squeeze()
            
            # Normalize audio
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            
            # Convert to bytes
            buffer = io.BytesIO()
            sf.write(buffer, audio.astype(np.float32), 24000, format="WAV")
            buffer.seek(0)
            
            duration = len(audio) / 24000
            print(f"✅ Generated {duration:.2f}s of audio")
            return buffer.read()
            
        finally:
            import os
            if os.path.exists(ref_path):
                os.unlink(ref_path)


# ------------------------------------------------------------------
# 🏃 LOCAL ENTRYPOINT
# ------------------------------------------------------------------
@app.local_entrypoint()
def main(
    text: str = "मैं आज भी फेंके हुए पैसे नहीं उठाता। रिश्ते में तो हम तुम्हारे बाप लगते हैं, नाम है शहंशाह।",
    reference: str = "reference_voice.wav",
    ref_text: str = "मुझे जो सही लगता है मैं करता हूं, वो चाहे भगवान के खिलाफ हो, समाज के खिलाफ हो।",
    output: str = "output_voice.wav",
):
    """
    Clone a Hindi voice using IndicF5.
    
    Usage:
        modal run indicf5_tts.py
        modal run indicf5_tts.py --text "आपका टेक्स्ट"
    """
    import os
    
    print("=" * 60)
    print("🎤 IndicF5 Hindi Voice Cloner on Modal")
    print("=" * 60)
    
    if not os.path.exists(reference):
        print(f"\n❌ Error: Reference audio not found: '{reference}'")
        print("\n📋 Instructions:")
        print("   1. Place a WAV file named 'reference_voice.wav' in this folder")
        print("   2. Use 5-15 seconds of clear Hindi speech")
        print("   3. Run this script again")
        return
    
    # Read reference audio
    print(f"\n📂 Loading reference: {reference}")
    with open(reference, "rb") as f:
        ref_bytes = f.read()
    
    print(f"   File size: {len(ref_bytes) / (1024 * 1024):.2f} MB")
    
    print(f"\n📝 Reference text (what's spoken in the reference):")
    print(f"   \"{ref_text}\"")
    
    print(f"\n📝 Text to generate:")
    print(f"   \"{text}\"")
    
    # Generate on GPU
    print(f"\n🚀 Generating audio on GPU A10G...")
    print("   (First run builds image & downloads model, takes ~5-7 mins)")
    model = IndicF5TTS()
    
    audio_data = model.generate_voice.remote(
        text=text,
        reference_audio_bytes=ref_bytes,
        reference_text=ref_text,
    )
    
    # Save result
    with open(output, "wb") as f:
        f.write(audio_data)
    
    print(f"\n✅ Success! Saved to: {output}")
    print("=" * 60)
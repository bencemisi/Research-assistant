"""
Voice Input Module - Speech-to-Text using Whisper
Handles microphone input and audio file processing for the agentic workflow.
"""

import whisper
import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile
import os
from pathlib import Path
from typing import Optional, Literal
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
import time
import torch


class VoiceInputHandler:
    """Handles voice input using OpenAI's Whisper model for local STT."""
    
    def __init__(
        self,
        model_size: Literal["tiny", "base", "small", "medium", "large"] = "base",
        sample_rate: int = 16000,
        console: Optional[Console] = None
    ):
        """
        Initialize the Voice Input Handler.
        
        Args:
            model_size: Whisper model size. Options: tiny, base, small, medium, large
                       - tiny: fastest, least accurate (~1GB VRAM)
                       - base: good balance (~1GB VRAM) - DEFAULT
                       - small: better accuracy (~2GB VRAM)
                       - medium: high accuracy (~5GB VRAM)
                       - large: best accuracy (~10GB VRAM)
            sample_rate: Audio sample rate in Hz (default: 16000)
            console: Rich console for formatted output
        """
        self.console = console or Console()
        self.sample_rate = sample_rate
        self.model_size = model_size
        
        # Detect GPU availability
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = torch.cuda.is_available()
        
        if self.device == "cuda":
            self.console.print(f"[green] GPU detected! Using CUDA for faster transcription.[/green]")
        else:
            self.console.print(f"[yellow]ℹ No GPU detected. Using CPU for transcription.[/yellow]")
        
        # Load Whisper model
        self._load_model()
        
    def _load_model(self):
        """Load the Whisper model with progress indication."""
        self.console.print(f"\n[cyan]Loading Whisper model ({self.model_size})...[/cyan]")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console,
        ) as progress:
            progress.add_task(description="Loading...", total=None)
            self.model = whisper.load_model(self.model_size)
        self.console.print(f"[green] Whisper model loaded successfully![/green]\n")
    
    def record_audio(self, duration: Optional[int] = None, silence_threshold: float = 0.01) -> np.ndarray:
        """
        Record audio from microphone.
        
        Args:
            duration: Fixed recording duration in seconds. If None, records until silence.
            silence_threshold: RMS threshold for silence detection (only used if duration is None)
            
        Returns:
            numpy array containing audio data
        """
        if duration:
            # Fixed duration recording
            self.console.print(f"[yellow] Recording for {duration} seconds...[/yellow]")
            audio = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()
            self.console.print("[green] Recording complete![/green]")
            return audio.flatten()
        else:
            # Voice activity detection - record until silence
            self.console.print("[yellow] Recording... (speak now, will stop after silence)[/yellow]")
            
            chunks = []
            silence_duration = 0
            max_silence = 2.0  # Stop after 2 seconds of silence
            chunk_duration = 0.1  # 100ms chunks
            
            def callback(indata, frames, time_info, status):
                chunks.append(indata.copy())
            
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=callback,
                dtype='float32'
            ):
                start_time = time.time()
                while True:
                    sd.sleep(int(chunk_duration * 1000))
                    
                    if len(chunks) > 0:
                        # Check last chunk for silence
                        last_chunk = chunks[-1]
                        rms = np.sqrt(np.mean(last_chunk**2))
                        
                        if rms < silence_threshold:
                            silence_duration += chunk_duration
                        else:
                            silence_duration = 0
                        
                        # Stop if we've had enough silence or exceeded max duration
                        if silence_duration >= max_silence or (time.time() - start_time) > 60:
                            break
            
            self.console.print("[green] Recording complete![/green]")
            
            if not chunks:
                return np.array([])
            
            return np.concatenate(chunks).flatten()
    
    def transcribe_audio(self, audio: np.ndarray, language: Optional[str] = None) -> str:
        """
        Transcribe audio using Whisper.
        
        Args:
            audio: numpy array containing audio data
            language: Language code (e.g., 'en', 'hu'). If None, auto-detect.
            
        Returns:
            Transcribed text
        """
        if len(audio) == 0:
            return ""
        
        self.console.print("[cyan] Transcribing audio...[/cyan]")
        
        # Save to temporary file for Whisper
        # Use delete=False and manual cleanup for Windows compatibility
        tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp_file.name
        tmp_file.close()  # Close the file before writing
        
        try:
            # Write audio data to temp file
            sf.write(tmp_path, audio, self.sample_rate)
            
            # Transcribe with Whisper
            result = self.model.transcribe(
                tmp_path,
                language=language,
                fp16=self.use_fp16  # Use FP16 on GPU, FP32 on CPU
            )
            text = result["text"].strip()
            
            # Display transcription
            panel = Panel(
                text,
                title=" Transcription",
                border_style="green",
                padding=(1, 2)
            )
            self.console.print(panel)
            
            return text
            
        except Exception as e:
            self.console.print(f"[red]✗ Error during transcription: {str(e)}[/red]")
            return ""
        finally:
            # Clean up temp file
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception as e:
                self.console.print(f"[yellow] Could not delete temp file: {str(e)}[/yellow]")
    
    def transcribe_file(self, file_path: str, language: Optional[str] = None) -> str:
        """
        Transcribe audio from a file.
        
        Args:
            file_path: Path to audio file (.wav, .mp3, .m4a, etc.)
            language: Language code (e.g., 'en', 'hu'). If None, auto-detect.
            
        Returns:
            Transcribed text
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            self.console.print(f"[red]✗ File not found: {file_path}[/red]")
            return ""
        
        self.console.print(f"[cyan]Loading audio file: {file_path.name}[/cyan]")
        
        try:
            # Whisper can handle various formats directly
            result = self.model.transcribe(
                str(file_path),
                language=language,
                fp16=self.use_fp16  # Use FP16 on GPU, FP32 on CPU
            )
            text = result["text"].strip()
            
            # Display transcription
            panel = Panel(
                text,
                title=f" Transcription from {file_path.name}",
                border_style="green",
                padding=(1, 2)
            )
            self.console.print(panel)
            
            return text
            
        except Exception as e:
            self.console.print(f"[red]✗ Error transcribing file: {str(e)}[/red]")
            return ""
    
    def get_voice_input(
        self,
        mode: Literal["microphone", "file", "auto"] = "auto",
        file_path: Optional[str] = None,
        duration: Optional[int] = None,
        language: Optional[str] = None
    ) -> str:
        """
        Get voice input from microphone or file.
        
        Args:
            mode: Input mode - "microphone", "file", or "auto" (prompts user)
            file_path: Path to audio file (required if mode="file")
            duration: Recording duration in seconds (for microphone mode)
            language: Language code for transcription
            
        Returns:
            Transcribed text
        """
        if mode == "file":
            if not file_path:
                self.console.print("[red]✗ File path required for file mode[/red]")
                return ""
            return self.transcribe_file(file_path, language)
        
        elif mode == "microphone":
            audio = self.record_audio(duration)
            return self.transcribe_audio(audio, language)
        
        elif mode == "auto":
            # Let user choose
            self.console.print("\n[bold cyan]Choose input method:[/bold cyan]")
            self.console.print("  [1]  Microphone")
            self.console.print("  [2] Audio file")
            
            choice = self.console.input("\n[bold blue]Enter choice (1 or 2):[/bold blue] ").strip()
            
            if choice == "1":
                audio = self.record_audio(duration)
                return self.transcribe_audio(audio, language)
            elif choice == "2":
                file_path = self.console.input("[bold blue]Enter audio file path:[/bold blue] ").strip()
                return self.transcribe_file(file_path, language)
            else:
                self.console.print("[red]Invalid choice[/red]")
                return ""
        
        return ""


# Example usage
if __name__ == "__main__":
    console = Console()
    
    # Initialize handler with base model (good balance between speed and accuracy)
    handler = VoiceInputHandler(model_size="base", console=console)
    
    # Test microphone input
    console.print("\n[bold]Testing microphone input...[/bold]")
    text = handler.get_voice_input(mode="auto")
    
    if text:
        console.print(f"\n[bold green]Final transcription:[/bold green] {text}")

"""
Input Manager - Unified input handling for text and voice
Manages different input modes: voice (microphone/file) and text
"""

from typing import Literal, Optional
from rich.console import Console
from rich.panel import Panel
from voice_input import VoiceInputHandler


class InputManager:
    """Manages multiple input modes for the agentic workflow."""
    
    def __init__(
        self,
        default_mode: Literal["voice", "text", "hybrid"] = "hybrid",
        whisper_model_size: Literal["tiny", "base", "small", "medium", "large"] = "base",
        console: Optional[Console] = None
    ):
        """
        Initialize the Input Manager.
        
        Args:
            default_mode: Default input mode
                - "voice": Only voice input (microphone/file)
                - "text": Only text input (keyboard)
                - "hybrid": User can choose for each input (DEFAULT)
            whisper_model_size: Whisper model size for voice input
            console: Rich console for formatted output
        """
        self.console = console or Console()
        self.default_mode = default_mode
        self.current_mode = default_mode
        
        # Initialize voice handler only if needed
        self.voice_handler = None
        if default_mode in ["voice", "hybrid"]:
            self._init_voice_handler(whisper_model_size)
    
    def _init_voice_handler(self, model_size: str):
        """Lazily initialize the voice handler."""
        if self.voice_handler is None:
            self.voice_handler = VoiceInputHandler(
                model_size=model_size,
                console=self.console
            )
    
    def get_input(
        self,
        prompt: str = "Enter your message",
        mode: Optional[Literal["voice", "text", "auto"]] = None
    ) -> Optional[str]:
        """
        Get input from user based on the current mode.
        
        Args:
            prompt: Prompt to display to user
            mode: Override the default mode for this input
                - "voice": Force voice input
                - "text": Force text input
                - "auto": Use current default mode
                - None: Use current default mode
            
        Returns:
            User input as text, or None if user wants to exit
        """
        # Determine which mode to use
        input_mode = mode if mode is not None else self.current_mode
        
        # Show mode selection panel
        if input_mode == "hybrid":
            return self._get_hybrid_input(prompt)
        elif input_mode == "voice":
            return self._get_voice_input(prompt)
        elif input_mode == "text":
            return self._get_text_input(prompt)
        else:
            self.console.print(f"[red]Unknown input mode: {input_mode}[/red]")
            return None
    
    def _get_text_input(self, prompt: str) -> Optional[str]:
        """Get text input from keyboard."""
        self.console.print()
        user_input = self.console.input(f"[bold blue]{prompt}:[/bold blue] ").strip()
        self.console.print()
        
        if user_input.lower() in ["exit", "quit", "q"]:
            return None
        
        return user_input if user_input else self._get_text_input(prompt)
    
    def _get_voice_input(self, prompt: str) -> Optional[str]:
        """Get voice input from microphone or file."""
        if self.voice_handler is None:
            self._init_voice_handler("base")
        
        self.console.print(f"\n[bold cyan]{prompt}[/bold cyan]")
        self.console.print("  [1] Record from microphone")
        self.console.print("  [2] Load audio file")
        self.console.print("  [3] Type text instead")
        self.console.print("  [0] Exit")
        
        choice = self.console.input("\n[bold blue]Choose input method:[/bold blue] ").strip()
        
        if choice == "0" or choice.lower() in ["exit", "quit", "q"]:
            return None
        elif choice == "1":
            # Microphone input
            audio = self.voice_handler.record_audio(duration=None)
            text = self.voice_handler.transcribe_audio(audio)
            return text if text else self._get_voice_input(prompt)
        elif choice == "2":
            # File input
            file_path = self.console.input("[bold blue]Enter audio file path:[/bold blue] ").strip()
            text = self.voice_handler.transcribe_file(file_path)
            return text if text else self._get_voice_input(prompt)
        elif choice == "3":
            # Fallback to text
            return self._get_text_input(prompt)
        else:
            self.console.print("[yellow]Invalid choice. Please try again.[/yellow]")
            return self._get_voice_input(prompt)
    
    def _get_hybrid_input(self, prompt: str) -> Optional[str]:
        """Get input with user choosing the mode."""
        self.console.print(f"\n[bold cyan]{prompt}[/bold cyan]")
        self.console.print("  [1] Voice input (microphone)")
        self.console.print("  [2] Voice input (file)")
        self.console.print("  [3] Text input")
        self.console.print("  [4] Change default mode")
        self.console.print("  [0] Exit")
        
        choice = self.console.input("\n[bold blue]Choose input method:[/bold blue] ").strip()
        
        if choice == "0" or choice.lower() in ["exit", "quit", "q"]:
            return None
        elif choice == "1":
            # Microphone input
            if self.voice_handler is None:
                self._init_voice_handler("base")
            audio = self.voice_handler.record_audio(duration=None)
            text = self.voice_handler.transcribe_audio(audio)
            return text if text else self._get_hybrid_input(prompt)
        elif choice == "2":
            # File input
            if self.voice_handler is None:
                self._init_voice_handler("base")
            file_path = self.console.input("[bold blue]Enter audio file path:[/bold blue] ").strip()
            text = self.voice_handler.transcribe_file(file_path)
            return text if text else self._get_hybrid_input(prompt)
        elif choice == "3":
            # Text input
            return self._get_text_input(prompt)
        elif choice == "4":
            # Change default mode
            self._change_default_mode()
            return self._get_hybrid_input(prompt)
        else:
            self.console.print("[yellow]Invalid choice. Please try again.[/yellow]")
            return self._get_hybrid_input(prompt)
    
    def _change_default_mode(self):
        """Allow user to change the default input mode."""
        self.console.print("\n[bold cyan]Change default input mode:[/bold cyan]")
        self.console.print("  [1] Voice mode (always voice)")
        self.console.print("  [2] Text mode (always text)")
        self.console.print("  [3] Hybrid mode (choose each time)")
        
        choice = self.console.input("\n[bold blue]Select mode:[/bold blue] ").strip()
        
        if choice == "1":
            self.current_mode = "voice"
            self.console.print("[green] Default mode set to: Voice[/green]")
        elif choice == "2":
            self.current_mode = "text"
            self.console.print("[green] Default mode set to: Text[/green]")
        elif choice == "3":
            self.current_mode = "hybrid"
            self.console.print("[green] Default mode set to: Hybrid[/green]")
        else:
            self.console.print("[yellow]Invalid choice. Mode unchanged.[/yellow]")
    
    def set_mode(self, mode: Literal["voice", "text", "hybrid"]):
        """
        Programmatically set the input mode.
        
        Args:
            mode: New input mode
        """
        if mode in ["voice", "text", "hybrid"]:
            self.current_mode = mode
            if mode in ["voice", "hybrid"] and self.voice_handler is None:
                self._init_voice_handler("base")
        else:
            self.console.print(f"[red]Invalid mode: {mode}[/red]")


# Example usage
if __name__ == "__main__":
    console = Console()
    
    # Test input manager
    manager = InputManager(default_mode="hybrid", console=console)
    
    # Welcome message
    panel = Panel(
        "Input Manager Test\nYou can use voice or text input",
        title="Input Manager",
        border_style="blue",
        padding=(1, 2)
    )
    console.print(panel)
    
    # Get multiple inputs
    while True:
        user_input = manager.get_input("What would you like to say?")
        
        if user_input is None:
            console.print("\n[yellow]Goodbye! [/yellow]\n")
            break
        
        console.print(f"\n[bold green]You said:[/bold green] {user_input}\n")

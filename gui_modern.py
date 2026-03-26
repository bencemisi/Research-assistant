"""
Modern GUI Module - 2025 Style Graphical User Interface for Agentic Workflow
Beautiful, elegant interface with modern design using CustomTkinter.
"""

import customtkinter as ctk
from tkinter import filedialog
import threading
import queue
import sys
import io
from pathlib import Path
from typing import Optional, Callable
import asyncio
from datetime import datetime


# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class ConsoleRedirector(io.StringIO):
    """Redirects stdout/stderr to the GUI console."""
    
    def __init__(self, text_widget, queue_obj):
        super().__init__()
        self.text_widget = text_widget
        self.queue = queue_obj
        
    def write(self, string):
        if string.strip():  # Only write non-empty strings
            self.queue.put(('console', string))
        return len(string)
    
    def flush(self):
        pass


class ModernAgenticGUI(ctk.CTk):
    """Modern 2025-style GUI for the Agentic Workflow application."""
    
    def __init__(self):
        super().__init__()
        
        # Window configuration
        self.title(" Agentic Workflow")
        self.geometry("1200x800")
        self.minsize(900, 600)
        
        # Modern color scheme
        self.colors = {
            'primary': '#3B82F6',      # Modern blue
            'secondary': '#8B5CF6',    # Purple
            'success': '#10B981',      # Green
            'warning': '#F59E0B',      # Amber
            'error': '#EF4444',        # Red
            'bg_dark': '#1F2937',      # Dark gray
            'bg_light': '#374151',     # Light gray
            'text_primary': '#F9FAFB', # Almost white
            'text_secondary': '#9CA3AF', # Gray
        }
        
        # Agent configuration
        self.agent_config = {
            'researcher': {
                'name': 'Researcher',
                'color': '#06B6D4',  # Cyan
                'description': 'Researching information...'
            },
            'copywriter': {
                'name': 'Copywriter',
                'color': '#F97316',  # Orange
                'description': 'Creating content...'
            },
            'supervisor': {
                'name': 'Supervisor',
                'color': '#10B981',  # Green
                'description': 'Coordinating workflow...'
            }
        }
        
        # Queue for thread-safe GUI updates
        self.message_queue = queue.Queue()
        
        # State variables
        self.is_running = False
        self.workflow_callback = None
        self.current_agent_widget = None
        self.response_widgets = []
        
        # Build GUI
        self._build_gui()
        
        # Start queue processing
        self.after(100, self._process_queue)
        
        # Setup console redirection
        self._setup_console_redirect()
        
    def _build_gui(self):
        """Build the modern GUI layout."""
        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        self._build_header()
        
        # Main content area (2 columns)
        self._build_main_content()
        
        # Status bar
        self._build_status_bar()
        
    def _build_header(self):
        """Build modern header with gradient-like effect."""
        header_frame = ctk.CTkFrame(self, fg_color=self.colors['primary'], corner_radius=0, height=80)
        header_frame.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        header_frame.grid_propagate(False)
        
        # Title with icon
        title_label = ctk.CTkLabel(
            header_frame,
            text="  Agentic Workflow",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color="white"
        )
        title_label.pack(side="left", padx=30, pady=20)
        
        # Subtitle
        subtitle_label = ctk.CTkLabel(
            header_frame,
            text="AI-Powered Multi-Agent System with Voice Intelligence",
            font=ctk.CTkFont(size=13),
            text_color="white",
            fg_color="transparent"
        )
        subtitle_label.pack(side="left", padx=(0, 30), pady=20)
        
    def _build_main_content(self):
        """Build main content area with 2-column layout."""
        main_frame = ctk.CTkFrame(self, fg_color="transparent")
        main_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)
        
        # Left panel (Controls)
        self._build_control_panel(main_frame)
        
        # Right panel (Console)
        self._build_console_panel(main_frame)
        
    def _build_control_panel(self, parent):
        """Build modern control panel."""
        control_frame = ctk.CTkFrame(parent, width=400, corner_radius=15)
        control_frame.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        control_frame.grid_propagate(False)
        
        # Padding frame
        content = ctk.CTkFrame(control_frame, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Settings Section
        settings_label = ctk.CTkLabel(
            content,
            text="Settings",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w"
        )
        settings_label.pack(fill="x", pady=(0, 15))
        
        # Input Mode
        mode_label = ctk.CTkLabel(
            content,
            text="Input Mode",
            font=ctk.CTkFont(size=13),
            anchor="w"
        )
        mode_label.pack(fill="x", pady=(0, 8))
        
        self.input_mode = ctk.StringVar(value="hybrid")
        mode_frame = ctk.CTkFrame(content, fg_color="transparent")
        mode_frame.pack(fill="x", pady=(0, 15))
        
        modes = [
            ("Voice", "voice"),
            ("Text", "text"),
            ("Hybrid", "hybrid")
        ]
        
        for i, (text, mode) in enumerate(modes):
            btn = ctk.CTkRadioButton(
                mode_frame,
                text=text,
                variable=self.input_mode,
                value=mode,
                font=ctk.CTkFont(size=12)
            )
            btn.pack(side="left", padx=(0, 10))
        
        # Whisper Model
        model_label = ctk.CTkLabel(
            content,
            text="Whisper Model",
            font=ctk.CTkFont(size=13),
            anchor="w"
        )
        model_label.pack(fill="x", pady=(0, 8))
        
        self.whisper_model = ctk.StringVar(value="base")
        model_menu = ctk.CTkOptionMenu(
            content,
            values=["tiny", "base", "small", "medium", "large"],
            variable=self.whisper_model,
            font=ctk.CTkFont(size=12),
            dropdown_font=ctk.CTkFont(size=12)
        )
        model_menu.pack(fill="x", pady=(0, 20))
        
        # Divider
        divider = ctk.CTkFrame(content, height=2, fg_color=self.colors['bg_light'])
        divider.pack(fill="x", pady=15)
        
        # Input Section
        input_label = ctk.CTkLabel(
            content,
            text="Input",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w"
        )
        input_label.pack(fill="x", pady=(0, 15))
        
        # Text Input
        text_label = ctk.CTkLabel(
            content,
            text="Text Input",
            font=ctk.CTkFont(size=13),
            anchor="w"
        )
        text_label.pack(fill="x", pady=(0, 8))
        
        self.text_input = ctk.CTkTextbox(
            content,
            height=100,
            font=ctk.CTkFont(size=12),
            corner_radius=10
        )
        self.text_input.pack(fill="x", pady=(0, 10))
        
        self.send_button = ctk.CTkButton(
            content,
            text="Send Message",
            command=self._on_text_submit,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=40,
            corner_radius=10,
            fg_color=self.colors['primary'],
            hover_color=self.colors['secondary']
        )
        self.send_button.pack(fill="x", pady=(0, 15))
        
        # Voice Input Buttons
        voice_label = ctk.CTkLabel(
            content,
            text="Voice Input",
            font=ctk.CTkFont(size=13),
            anchor="w"
        )
        voice_label.pack(fill="x", pady=(0, 8))
        
        self.record_button = ctk.CTkButton(
            content,
            text="Record from Microphone",
            command=self._on_record_microphone,
            font=ctk.CTkFont(size=13),
            height=40,
            corner_radius=10,
            fg_color=self.colors['success'],
            hover_color="#059669"
        )
        self.record_button.pack(fill="x", pady=(0, 10))
        
        self.file_button = ctk.CTkButton(
            content,
            text="Load Audio File",
            command=self._on_load_audio_file,
            font=ctk.CTkFont(size=13),
            height=40,
            corner_radius=10,
            fg_color=self.colors['secondary'],
            hover_color="#7C3AED"
        )
        self.file_button.pack(fill="x", pady=(0, 10))
        
        self.stop_button = ctk.CTkButton(
            content,
            text="Stop Processing",
            command=self._on_stop,
            font=ctk.CTkFont(size=13),
            height=40,
            corner_radius=10,
            fg_color=self.colors['error'],
            hover_color="#DC2626",
            state="disabled"
        )
        self.stop_button.pack(fill="x")
        
    def _build_console_panel(self, parent):
        """Build modern output panel for agent responses."""
        console_container = ctk.CTkFrame(parent, corner_radius=15)
        console_container.grid(row=0, column=1, sticky="nsew")
        
        # Console header
        console_header = ctk.CTkFrame(console_container, height=50, corner_radius=0)
        console_header.pack(fill="x", padx=0, pady=0)
        
        console_title = ctk.CTkLabel(
            console_header,
            text="  Agent Responses",
            font=ctk.CTkFont(size=16, weight="bold"),
            anchor="w"
        )
        console_title.pack(side="left", padx=20, pady=15)
        
        # Auto-scroll checkbox
        self.auto_scroll = ctk.BooleanVar(value=True)
        auto_scroll_check = ctk.CTkCheckBox(
            console_header,
            text="Auto-scroll",
            variable=self.auto_scroll,
            font=ctk.CTkFont(size=12)
        )
        auto_scroll_check.pack(side="right", padx=10)
        
        # Clear button
        clear_button = ctk.CTkButton(
            console_header,
            text="Clear",
            command=self._clear_console,
            width=80,
            height=30,
            corner_radius=8,
            font=ctk.CTkFont(size=12),
            fg_color=self.colors['bg_light'],
            hover_color=self.colors['bg_dark']
        )
        clear_button.pack(side="right", padx=10)
        
        # Scrollable frame for agent responses
        self.response_scroll = ctk.CTkScrollableFrame(
            console_container,
            corner_radius=0,
            fg_color="#0D1117"
        )
        self.response_scroll.pack(fill="both", expand=True, padx=0, pady=0)
        
        # Configure grid for response containers
        self.response_scroll.grid_columnconfigure(0, weight=1)
        
    def _build_status_bar(self):
        """Build modern status bar with agent and tool tracking."""
        status_frame = ctk.CTkFrame(self, height=50, corner_radius=0, fg_color=self.colors['bg_dark'])
        status_frame.grid(row=2, column=0, sticky="ew", padx=0, pady=0)
        status_frame.grid_propagate(False)
        
        # Status container with better layout
        status_container = ctk.CTkFrame(status_frame, fg_color="transparent")
        status_container.pack(fill="both", expand=True, padx=20, pady=8)
        
        # Left side: Current agent status
        left_frame = ctk.CTkFrame(status_container, fg_color="transparent")
        left_frame.pack(side="left", fill="y")
        
        # Agent label
        self.agent_label = ctk.CTkLabel(
            left_frame,
            text="Agent: Ready",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=self.colors['text_primary']
        )
        self.agent_label.pack(side="left", padx=(0, 20))
        
        # Tool label
        self.tool_label = ctk.CTkLabel(
            left_frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=self.colors['text_secondary']
        )
        self.tool_label.pack(side="left")
        
        # Right side: Progress bar
        right_frame = ctk.CTkFrame(status_container, fg_color="transparent")
        right_frame.pack(side="right", fill="y")
        
        # Progress bar (animated when active)
        self.progress = ctk.CTkProgressBar(
            right_frame,
            width=200,
            height=10,
            corner_radius=5
        )
        self.progress.pack(side="right")
        self.progress.set(0)
        
    def _setup_console_redirect(self):
        """Setup stdout/stderr redirection to GUI console."""
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        # We don't need console redirectors anymore as we use direct message queue
        self.stdout_redirector = None
        self.stderr_redirector = None
        
    def start_console_redirect(self):
        """Start redirecting console output to GUI."""
        # No longer needed as we use message queue directly
        pass
        
    def stop_console_redirect(self):
        """Stop redirecting console output."""
        # No longer needed as we use message queue directly
        pass
        
    def _process_queue(self):
        """Process messages from the queue and update GUI."""
        try:
            while True:
                msg_type, msg_data = self.message_queue.get_nowait()
                
                if msg_type == 'console':
                    self._append_console(msg_data)
                elif msg_type == 'agent_start':
                    self._start_agent_response(msg_data['agent'])
                elif msg_type == 'agent_content':
                    self._append_agent_content(msg_data['content'])
                elif msg_type == 'agent_end':
                    self._end_agent_response()
                elif msg_type == 'tool_call':
                    self._show_tool_call(msg_data['tool'], msg_data.get('args', ''))
                elif msg_type == 'status_agent':
                    self._update_agent_status(msg_data['agent'], msg_data.get('tool'))
                elif msg_type == 'status':
                    self._update_status(msg_data['text'], msg_data.get('color'))
                elif msg_type == 'enable_inputs':
                    self._enable_inputs()
                elif msg_type == 'disable_inputs':
                    self._disable_inputs()
                elif msg_type == 'user_input':
                    self._show_user_input(msg_data['text'], msg_data.get('source', 'text'))
                elif msg_type == 'notification':
                    self._show_notification(msg_data['title'], msg_data['message'], msg_data.get('type', 'info'))
                    
        except queue.Empty:
            pass
        finally:
            self.after(100, self._process_queue)
    
    def _start_agent_response(self, agent_name):
        """Start a new agent response panel."""
        agent = self.agent_config.get(agent_name, self.agent_config['supervisor'])
        
        # Create agent response container
        agent_frame = ctk.CTkFrame(
            self.response_scroll,
            corner_radius=10,
            fg_color=self.colors['bg_light'],
            border_width=2,
            border_color=agent['color']
        )
        agent_frame.grid(row=len(self.response_widgets), column=0, sticky="ew", padx=15, pady=10)
        agent_frame.grid_columnconfigure(0, weight=1)
        
        # Agent header
        header_frame = ctk.CTkFrame(agent_frame, fg_color="transparent")
        header_frame.grid(row=0, column=0, sticky="ew", padx=15, pady=(10, 5))
        
        header_label = ctk.CTkLabel(
            header_frame,
            text=agent['name'],
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=agent['color'],
            anchor="w"
        )
        header_label.pack(side="left")
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        time_label = ctk.CTkLabel(
            header_frame,
            text=timestamp,
            font=ctk.CTkFont(size=10),
            text_color=self.colors['text_secondary'],
            anchor="e"
        )
        time_label.pack(side="right")
        
        # Content area
        content_frame = ctk.CTkFrame(agent_frame, fg_color="transparent")
        content_frame.grid(row=1, column=0, sticky="ew", padx=15, pady=(5, 10))
        content_frame.grid_columnconfigure(0, weight=1)
        
        content_text = ctk.CTkTextbox(
            content_frame,
            font=ctk.CTkFont(size=12),
            fg_color=self.colors['bg_dark'],
            text_color=self.colors['text_primary'],
            wrap="word",
            height=100
        )
        content_text.grid(row=0, column=0, sticky="ew")
        
        # Store reference
        self.current_agent_widget = {
            'frame': agent_frame,
            'content': content_text,
            'agent': agent_name
        }
        self.response_widgets.append(self.current_agent_widget)
        
        # Auto-scroll
        if self.auto_scroll.get():
            self.response_scroll._parent_canvas.yview_moveto(1.0)
    
    def _append_agent_content(self, content):
        """Append content to current agent response."""
        if self.current_agent_widget:
            text_widget = self.current_agent_widget['content']
            text_widget.configure(state="normal")
            text_widget.insert("end", content)
            text_widget.configure(state="disabled")
            
            # Auto-resize based on content
            lines = int(text_widget.index('end-1c').split('.')[0])
            new_height = min(max(100, lines * 20), 400)
            text_widget.configure(height=new_height)
            
            # Auto-scroll
            if self.auto_scroll.get():
                self.response_scroll._parent_canvas.yview_moveto(1.0)
    
    def _end_agent_response(self):
        """Finalize current agent response."""
        if self.current_agent_widget:
            self.current_agent_widget['content'].configure(state="disabled")
            self.current_agent_widget = None
    
    def _show_tool_call(self, tool_name, args=""):
        """Show tool call in current agent response."""
        if self.current_agent_widget:
            text_widget = self.current_agent_widget['content']
            text_widget.configure(state="normal")
            text_widget.insert("end", f"\n\nTool: {tool_name}\n", "tool_header")
            if args:
                text_widget.insert("end", f"   {args}\n", "tool_args")
            text_widget.configure(state="disabled")
            
            # Auto-scroll
            if self.auto_scroll.get():
                self.response_scroll._parent_canvas.yview_moveto(1.0)
    
    def _show_user_input(self, text, source):
        """Show user input in a special panel."""
        # Create user input container
        input_frame = ctk.CTkFrame(
            self.response_scroll,
            corner_radius=10,
            fg_color="#1E3A8A",  # Dark blue
            border_width=2,
            border_color=self.colors['primary']
        )
        input_frame.grid(row=len(self.response_widgets), column=0, sticky="ew", padx=15, pady=10)
        input_frame.grid_columnconfigure(0, weight=1)
        
        # Header
        header_frame = ctk.CTkFrame(input_frame, fg_color="transparent")
        header_frame.grid(row=0, column=0, sticky="ew", padx=15, pady=(10, 5))
        
        header_label = ctk.CTkLabel(
            header_frame,
            text=f"User Input ({source})",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="white",
            anchor="w"
        )
        header_label.pack(side="left")
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        time_label = ctk.CTkLabel(
            header_frame,
            text=timestamp,
            font=ctk.CTkFont(size=10),
            text_color="#93C5FD",
            anchor="e"
        )
        time_label.pack(side="right")
        
        # Content
        content_label = ctk.CTkLabel(
            input_frame,
            text=text,
            font=ctk.CTkFont(size=12),
            text_color="white",
            anchor="w",
            justify="left",
            wraplength=700
        )
        content_label.grid(row=1, column=0, sticky="ew", padx=15, pady=(5, 10))
        
        widget_info = {'frame': input_frame, 'type': 'user_input'}
        self.response_widgets.append(widget_info)
        
        # Auto-scroll
        if self.auto_scroll.get():
            self.response_scroll._parent_canvas.yview_moveto(1.0)
    
    def _show_notification(self, title, message, notification_type='info'):
        """Show a notification toast in the GUI."""
        # Color mapping for notification types
        color_map = {
            'success': '#10B981',  # Green
            'warning': '#F59E0B',  # Amber
            'error': '#EF4444',    # Red
            'info': '#3B82F6'      # Blue
        }
        
        notification_color = color_map.get(notification_type, color_map['info'])
        
        # Create notification frame at top of response scroll
        notif_frame = ctk.CTkFrame(
            self.response_scroll,
            corner_radius=10,
            fg_color=notification_color,
            border_width=0
        )
        notif_frame.grid(row=len(self.response_widgets), column=0, sticky="ew", padx=15, pady=10)
        notif_frame.grid_columnconfigure(1, weight=1)
        
        # Icon/Title on left
        title_label = ctk.CTkLabel(
            notif_frame,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="white",
            anchor="w"
        )
        title_label.grid(row=0, column=0, sticky="w", padx=15, pady=(10, 5))
        
        # Message
        message_label = ctk.CTkLabel(
            notif_frame,
            text=message,
            font=ctk.CTkFont(size=11),
            text_color="white",
            anchor="w",
            justify="left"
        )
        message_label.grid(row=1, column=0, columnspan=2, sticky="w", padx=15, pady=(0, 10))
        
        widget_info = {'frame': notif_frame, 'type': 'notification'}
        self.response_widgets.append(widget_info)
        
        # Auto-scroll
        if self.auto_scroll.get():
            self.response_scroll._parent_canvas.yview_moveto(1.0)
        
        # Auto-remove after 5 seconds
        def remove_notification():
            try:
                notif_frame.destroy()
                if widget_info in self.response_widgets:
                    self.response_widgets.remove(widget_info)
            except:
                pass
        
        self.after(5000, remove_notification)
    
    def _update_agent_status(self, agent_name, tool_name=None):
        """Update status bar with current agent and tool."""
        agent = self.agent_config.get(agent_name, self.agent_config['supervisor'])
        
        # Update agent label
        self.agent_label.configure(
            text=f"{agent['emoji']} Agent: {agent['name']}",
            text_color=agent['color']
        )
        
        # Update tool label
        if tool_name:
            self.tool_label.configure(
                text=f"Tool: {tool_name}",
                text_color=self.colors['warning']
            )
        else:
            self.tool_label.configure(text="")
    
    def _append_console(self, text):
        """Fallback for console-style output (deprecated but kept for compatibility)."""
        # This is now mostly unused, as we use agent panels
        pass
    
    def _clear_console(self):
        """Clear all response widgets."""
        for widget_info in self.response_widgets:
            widget_info['frame'].destroy()
        self.response_widgets.clear()
        self.current_agent_widget = None
    
    def _update_status(self, text, color=None):
        """Update the status bar (legacy method for compatibility)."""
        # Extract agent name if present in text
        if "Agent:" in text:
            self.agent_label.configure(text=text)
        else:
            self.agent_label.configure(text=f"Agent: {text}")
    
    def _enable_inputs(self):
        """Enable input controls."""
        self.record_button.configure(state="normal")
        self.file_button.configure(state="normal")
        self.send_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.progress.set(0)
        self.progress.stop()
        self.is_running = False
        
        # Reset status
        self.agent_label.configure(
            text="Agent: Ready",
            text_color=self.colors['text_primary']
        )
        self.tool_label.configure(text="")
    
    def _disable_inputs(self):
        """Disable input controls during processing."""
        self.record_button.configure(state="disabled")
        self.file_button.configure(state="disabled")
        self.send_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress.set(0)
        self.progress.start()
        self.is_running = True
    
    def _on_text_submit(self):
        """Handle text input submission."""
        text = self.text_input.get("1.0", "end").strip()
        if not text:
            self.message_queue.put(('status', {'text': 'Please enter some text'}))
            return
        
        # Clear input
        self.text_input.delete("1.0", "end")
        
        # Process in background
        self._process_input(text, "text")
    
    def _on_record_microphone(self):
        """Handle microphone recording."""
        self.message_queue.put(('status', {'text': 'Recording...'}))
        self._disable_inputs()
        
        # Process in background thread
        thread = threading.Thread(target=self._record_microphone_thread)
        thread.daemon = True
        thread.start()
    
    def _record_microphone_thread(self):
        """Background thread for microphone recording."""
        try:
            from input_manager import InputManager
            from rich.console import Console
            
            # Show loading status
            self.message_queue.put(('status', {'text': 'Loading Whisper model...'}))
            self.message_queue.put(('status_agent', {'agent': 'supervisor'}))
            
            # Temporary console for input manager (not shown in GUI)
            console = Console()
            manager = InputManager(
                default_mode="voice",
                whisper_model_size=self.whisper_model.get(),
                console=console
            )
            
            if manager.voice_handler:
                # Show ready notification
                self.message_queue.put(('notification', {
                    'title': 'Mikrofon Keszen All',
                    'message': 'Beszélhetsz! A felvétel folyamatban...',
                    'type': 'success'
                }))
                self.message_queue.put(('status', {'text': 'Listening... Speak now!'}))
                
                audio = manager.voice_handler.record_audio(duration=None)
                
                # Show transcribing status
                self.message_queue.put(('status', {'text': 'Transcribing audio...'}))
                
                text = manager.voice_handler.transcribe_audio(audio)
                
                if text:
                    self._process_input(text, "microphone")
                else:
                    self.message_queue.put(('notification', {
                        'title': 'Nem sikerult atirni',
                        'message': 'Nem hallottam beszédet.',
                        'type': 'warning'
                    }))
                    self.message_queue.put(('status', {'text': 'No text transcribed'}))
                    self.message_queue.put(('enable_inputs', None))
            
        except Exception as e:
            self.message_queue.put(('notification', {
                'title': 'Hiba',
                'message': f'Hiba történt: {str(e)}',
                'type': 'error'
            }))
            self.message_queue.put(('status', {'text': f'Error: {str(e)}'}))
            self.message_queue.put(('enable_inputs', None))
    
    def _on_load_audio_file(self):
        """Handle audio file loading."""
        file_types = [
            ("Audio Files", "*.wav *.mp3 *.m4a *.flac *.ogg"),
            ("All Files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=file_types
        )
        
        if filename:
            self.message_queue.put(('status', {'text': f'Loading {Path(filename).name}...'}))
            self._disable_inputs()
            
            thread = threading.Thread(target=self._load_audio_file_thread, args=(filename,))
            thread.daemon = True
            thread.start()
    
    def _load_audio_file_thread(self, filename):
        """Background thread for audio file loading."""
        try:
            from input_manager import InputManager
            from rich.console import Console
            
            # Show loading status
            self.message_queue.put(('status', {'text': 'Loading Whisper model...'}))
            
            console = Console()
            manager = InputManager(
                default_mode="voice",
                whisper_model_size=self.whisper_model.get(),
                console=console
            )
            
            if manager.voice_handler:
                # Show processing notification
                self.message_queue.put(('notification', {
                    'title': 'Audio Fajl Feldolgozasa',
                    'message': f'Átírás folyamatban: {Path(filename).name}',
                    'type': 'info'
                }))
                self.message_queue.put(('status', {'text': 'Transcribing audio file...'}))
                
                text = manager.voice_handler.transcribe_file(filename)
                
                if text:
                    self.message_queue.put(('notification', {
                        'title': 'Atiras Sikeres',
                        'message': 'Az audio sikeresen átíródott.',
                        'type': 'success'
                    }))
                    self._process_input(text, "file")
                else:
                    self.message_queue.put(('notification', {
                        'title': 'Nem sikerult atirni',
                        'message': 'Nem hallottam beszédet a fájlban.',
                        'type': 'warning'
                    }))
                    self.message_queue.put(('status', {'text': 'No text transcribed'}))
                    self.message_queue.put(('enable_inputs', None))
            
        except Exception as e:
            self.message_queue.put(('notification', {
                'title': 'Hiba',
                'message': f'Hiba történt: {str(e)}',
                'type': 'error'
            }))
            self.message_queue.put(('status', {'text': f'Error: {str(e)}'}))
            self.message_queue.put(('enable_inputs', None))
    
    def _on_stop(self):
        """Handle stop button."""
        self.message_queue.put(('status', {'text': 'Stopping...'}))
        self._enable_inputs()
    
    def _process_input(self, text, source):
        """Process user input through the workflow."""
        # Show user input in GUI
        self.message_queue.put(('user_input', {'text': text, 'source': source}))
        
        if self.workflow_callback:
            thread = threading.Thread(target=self._run_workflow_thread, args=(text,))
            thread.daemon = True
            thread.start()
        else:
            self.message_queue.put(('status', {'text': 'No workflow callback set'}))
            self.message_queue.put(('enable_inputs', None))
    
    def _run_workflow_thread(self, text):
        """Background thread for running the workflow."""
        try:
            self.message_queue.put(('status', {'text': 'Starting workflow...'}))
            
            if self.workflow_callback:
                self.workflow_callback(text)
            
            self.message_queue.put(('status', {'text': 'Ready'}))
            self.message_queue.put(('enable_inputs', None))
            
        except Exception as e:
            self.message_queue.put(('status', {'text': f'Error: {str(e)}'}))
            self.message_queue.put(('enable_inputs', None))
    
    def set_workflow_callback(self, callback: Callable):
        """Set the callback function for processing workflow inputs."""
        self.workflow_callback = callback
    
    def run(self):
        """Start the GUI event loop."""
        self.start_console_redirect()
        self.message_queue.put(('status', {'text': 'Ready'}))
        
        try:
            self.mainloop()
        finally:
            self.stop_console_redirect()


# Example usage
if __name__ == "__main__":
    def example_workflow(text):
        """Example workflow callback."""
        import time
        print(f"Processing: {text}")
        print(" Step 1: Analyzing...")
        time.sleep(1)
        print("Step 2: Generating...")
        time.sleep(1)
        print("Complete!")
    
    app = ModernAgenticGUI()
    app.set_workflow_callback(example_workflow)
    app.run()

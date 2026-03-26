"""
Workflow Unit Tests Runner - Interactive Test Execution

This script enables:
1. Selection and execution of individual tests
2. Running all tests
3. Detailed results display
4. Multi-model testing support (Ollama models)

Usage:
    python run_workflow_tests.py
"""

import asyncio
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn

from workflow_unit_tests import (
    get_blog_post_test,
    get_linkedin_post_test,
    get_research_only_test,
    run_single_test,
    run_all_tests,
    WorkflowTestResult,
    ExpectedWorkflow,
    # Hungarian tests
    get_blog_electric_vehicles_hu,
    get_blog_rainforests_hu,
    get_linkedin_autonomous_cars_hu,
    get_research_guinness_speed_hu,
)

# Import model configuration
from Agents.model_config import (
    AVAILABLE_MODELS,
    set_both_models,
    set_researcher_model,
    set_copywriter_model,
    get_model_info,
    reset_models
)


class WorkflowTestRunner:
    """Interactive workflow test execution manager"""
    
    def __init__(self):
        self.console = Console()
        self.available_tests = {
            "1": ("Blog post generation", get_blog_post_test),
            "2": ("LinkedIn post generation", get_linkedin_post_test),
            "3": ("Research only", get_research_only_test),
            # Hungarian tests
            "4": ("Blog: Elektromos járművek (HU)", get_blog_electric_vehicles_hu),
            "5": ("Blog: Esőerdő védelem (HU)", get_blog_rainforests_hu),
            "6": ("LinkedIn: Autonóm autók (HU)", get_linkedin_autonomous_cars_hu),
            "7": ("Research: Guinness sebesség (HU)", get_research_guinness_speed_hu),
            "all": ("All tests", None)
        }
        self.selected_models = []  # List of models to test with
        self.multi_model_mode = False  # Whether to test with all models
        self.mixed_mode = False  # Whether using mixed model configuration
    
    def show_welcome(self):
        """Display welcome panel"""
        welcome_text = (
            " Workflow Unit Tests Runner\n\n"
            "This tool enables workflow accuracy measurement.\n\n"
            "Available tests:\n"
            "1. Blog post generation (full workflow)\n"
            "2. LinkedIn post generation (full workflow)\n"
            "3. Research only (research workflow)\n"
            "4-7. Hungarian tests (individual)\n"
            "8. Run all tests (53 tests)\n\n"
            "Model Configuration:\n"
            "  You can select different models for Researcher and Copywriter\n"
            "  Available models: GPT-5, Llama3.1:8B, Qwen3:8B\n"
            "  Supervisor always uses GPT-5 Mini\n"
        )
        
        welcome_text += (
            "\nEach test measures:\n"
            "  Agent call sequence and count\n"
            "  Tool call sequence and count\n"
            "  Workflow accuracy (0-100%)\n"
            "  Researcher & Copywriter metrics\n\n"
            " Testing modes:\n"
            "  Individual tests with detailed results\n"
            "  Full test suite (all 53 tests)"
        )
        
        panel = Panel(
            welcome_text,
            title=" Workflow Testing with Flexible Model Selection",
            border_style="blue",
            title_align="center",
            padding=(1, 2),
        )
        self.console.print(panel)
        self.console.print()
    
    def show_model_selection_menu(self) -> None:
        """Display model selection menu and configure models"""
        # Show available models
        table = Table(title="Available Models", show_header=True, header_style="bold cyan")
        table.add_column("ID", style="cyan", width=5, justify="center")
        table.add_column("Model Name", style="yellow")
        table.add_column("Type", style="white")
        
        for idx, model in enumerate(AVAILABLE_MODELS, 1):
            model_type = "OpenAI" if model.startswith("gpt-") else "Ollama"
            table.add_row(str(idx), model, model_type)
        
        self.console.print(table)
        self.console.print()
        
        # Select researcher model
        self.console.print("[bold cyan]Select Researcher Model[/bold cyan]")
        researcher_choice = Prompt.ask(
            "[cyan]Enter model number for Researcher[/cyan]",
            choices=[str(i) for i in range(1, len(AVAILABLE_MODELS) + 1)],
            default="2"  # Default to llama3.1:8b
        )
        researcher_model = AVAILABLE_MODELS[int(researcher_choice) - 1]
        
        # Select copywriter model
        self.console.print("\n[bold cyan]Select Copywriter Model[/bold cyan]")
        copywriter_choice = Prompt.ask(
            "[cyan]Enter model number for Copywriter[/cyan]",
            choices=[str(i) for i in range(1, len(AVAILABLE_MODELS) + 1)],
            default="3"  # Default to qwen3:8b
        )
        copywriter_model = AVAILABLE_MODELS[int(copywriter_choice) - 1]
        
        # Configure models
        set_researcher_model(researcher_model)
        set_copywriter_model(copywriter_model)
        
        self.mixed_mode = True
        self.multi_model_mode = False
        
        # Display configuration
        self.console.print(f"\n[green][/green] Model configuration set:")
        self.console.print(f"  Researcher:  {researcher_model}")
        self.console.print(f"  Copywriter: {copywriter_model}")
        self.console.print(f"  Supervisor:  GPT-5 (fixed)")
        
        self.console.print()
    
    def show_test_menu(self) -> str:
        """Display test menu and get selection"""
        table = Table(title="Available Tests", show_header=True, header_style="bold cyan")
        table.add_column("ID", style="cyan", width=5, justify="center")
        table.add_column("Test name", style="yellow")
        table.add_column("Description", style="white")
        
        test_definitions = [
            ("1", "Blog post generation", "Full workflow: Supervisor → Researcher → Copywriter (Blog)"),
            ("2", "LinkedIn post generation", "Full workflow: Supervisor → Researcher → Copywriter (LinkedIn)"),
            ("3", "Research only", "Research workflow: Supervisor → Researcher"),
            ("", "", ""),  # Separator
            ("4", "Blog: Elektromos járművek (HU)", "Magyar teszt: Blog poszt elektromos autókról"),
            ("5", "Blog: Esőerdő védelem (HU)", "Magyar teszt: Blog poszt esőerdő védelemről"),
            ("6", "LinkedIn: Autonóm autók (HU)", "Magyar teszt: LinkedIn poszt autonóm autókról"),
            ("7", "Research: Guinness sebesség (HU)", "Magyar teszt: Kutatás sebességi rekordról"),
            ("", "", ""),  # Separator
            ("all", "All tests", "Run all 53 tests sequentially")
        ]
        
        for test_id, name, desc in test_definitions:
            if test_id == "":  # Separator
                table.add_row("─────", "────────────────────", "──────────────────────────────────────")
            else:
                table.add_row(test_id, name, desc)
        
        self.console.print(table)
        self.console.print()
        
        choice = Prompt.ask(
            "[cyan]Select a test (1-7, all) or 'q' to quit[/cyan]",
            choices=["1", "2", "3", "4", "5", "6", "7", "all", "q"],
            default="all"
        )
        
        return choice
    
    async def run_selected_test(self, choice: str):
        """
        Run selected test
        
        Args:
            choice: Test selection (1-3 or all)
        """
        if choice == "all":
            await self.run_all_tests_with_models()
        else:
            test_name, test_func = self.available_tests[choice]
            test_def = test_func()
            await self.run_single_test_with_models(test_def)
    
    async def run_single_test_with_models(self, test_def: ExpectedWorkflow):
        """
        Run single test with selected model(s)
        
        Args:
            test_def: Test definition
        """
        if self.multi_model_mode:
            # Run with all models
            all_results = []
            for model_name in self.selected_models:
                self.console.print(f"\n{'='*70}")
                self.console.print(f" [cyan bold]Testing with model: {model_name}[/cyan bold]")
                self.console.print(f"{'='*70}\n")
                
                # Set model
                set_both_models(model_name)
                
                # Display model info
                model_info = get_model_info()
                self.console.print(f"  [dim]Researcher model: {model_info['researcher']}[/dim]")
                self.console.print(f"  [dim]Copywriter model: {model_info['copywriter']}[/dim]\n")
                
                await self.run_single_test_with_ui(test_def, model_name)
        else:
            # Run with single selected model or mixed mode
            if not self.mixed_mode:
                model_name = self.selected_models[0]
                set_both_models(model_name)
                self.console.print(f"\n[cyan]Using model: {model_name}[/cyan]\n")
                await self.run_single_test_with_ui(test_def, model_name)
            else:
                # Mixed mode - models already set by reset_models()
                model_info = get_model_info()
                self.console.print(f"\n[cyan]Using mixed configuration:[/cyan]")
                self.console.print(f"  Researcher: {model_info['researcher']}")
                self.console.print(f"  Copywriter: {model_info['copywriter']}\n")
                await self.run_single_test_with_ui(test_def, "Mixed")
    
    async def run_all_tests_with_models(self):
        """Run all tests with selected model(s)"""
        if self.multi_model_mode:
            # Run all tests with each model
            for model_name in self.selected_models:
                self.console.print(f"\n{'='*70}")
                self.console.print(f" [cyan bold]Running ALL tests with model: {model_name}[/cyan bold]")
                self.console.print(f"{'='*70}\n")
                
                # Set model
                set_both_models(model_name)
                
                # Run all tests
                await self.run_all_tests_with_ui(model_name)
        else:
            # Run all tests with single selected model or mixed mode
            if not self.mixed_mode:
                model_name = self.selected_models[0]
                set_both_models(model_name)
                await self.run_all_tests_with_ui(model_name)
            else:
                # Mixed mode - models already set
                await self.run_all_tests_with_ui("Mixed")
    
    async def run_single_test_with_ui(self, test_def: ExpectedWorkflow, model_name: str = None):
        """
        Run single test with UI
        
        Args:
            test_def: Test definition
            model_name: Model name (for display purposes)
        """
        # Display test information
        model_display = f"\n **Model:** {model_name}" if model_name else ""
        info_panel = Panel(
            f" **Test name:** {test_def.name}\n"
            f" **Description:** {test_def.description}\n"
            f" **Test query:** {test_def.user_query}{model_display}\n\n"
            f" **Expected minimums:**\n"
            f"  Agent calls: {test_def.expected_min_agents}+\n"
            f"  Tool calls: {test_def.expected_min_tools}+\n\n"
            f" **Expected agent sequence:** {' → '.join(test_def.expected_agent_sequence)}\n"
            f" **Expected tool sequence:** {' → '.join(test_def.expected_tool_sequence)}",
            title=" Test Information",
            border_style="blue",
            title_align="center",
        )
        self.console.print(info_panel)
        
        # Confirmation (skip if multi-model mode)
        if not self.multi_model_mode:
            if not Confirm.ask("\n[cyan]Run this test?[/cyan]", default=True):
                self.console.print("[yellow]Test skipped.[/yellow]")
                return
        
        # Run test with progress bar
        self.console.print("\n [green]Running test...[/green]\n")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            task = progress.add_task("Executing workflow...", total=None)
            result = await run_single_test(test_def, debug=True, save_results=True)
            progress.update(task, completed=True)
        
        # Display result
        self.show_test_result(result)
    
    async def run_all_tests_with_ui(self, model_name: str = None):
        """
        Run all tests with UI
        
        Args:
            model_name: Model name (for display purposes)
        """
        model_display = f" with {model_name}" if model_name else ""
        self.console.print(f"\n [green bold]Running all tests{model_display}...[/green bold]\n")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            task = progress.add_task("Running tests...", total=None)
            results = await run_all_tests(save_results=True)
            progress.update(task, completed=True)
        
        # Display results
        self.show_all_results(results, model_name)
    
    def show_test_result(self, result: WorkflowTestResult):
        """
        Display single test result
        
        Args:
            result: Test result
        """
        self.console.print("\n" + "=" * 70)
        
        # Status
        if result.success:
            self.console.print(" [green bold]TEST PASSED[/green bold]")
        else:
            self.console.print(" [red bold]TEST FAILED[/red bold]")
        
        self.console.print("=" * 70)
        
        # Basic information
        model_info = get_model_info()
        self.console.print(f"\n [cyan]Test name:[/cyan] {result.test_name}")
        self.console.print(f"  [cyan]Execution time:[/cyan] {result.execution_time:.2f}s")
        self.console.print(f" [cyan]Overall accuracy:[/cyan] [yellow bold]{result.overall_accuracy:.1%}[/yellow bold]")
        self.console.print(f" [cyan]Models:[/cyan] Researcher={model_info['researcher']}, Copywriter={model_info['copywriter']}")
        
        # Agent metrics
        self.console.print(f"\n{'─' * 70}")
        self.console.print(" [cyan bold]AGENT METRICS[/cyan bold]")
        self.console.print(f"{'─' * 70}")
        
        agent_status = "" if result.agent_count_match else ""
        self.console.print(f"  Full sequence accuracy: [yellow]{result.agent_accuracy:.1%}[/yellow] {agent_status}")
        self.console.print(f"  Unique sequence accuracy: [yellow bold]{result.agent_unique_accuracy:.1%}[/yellow bold] ")
        self.console.print(f"  Expected call count: {len(result.expected_agents)}")
        self.console.print(f"  Actual call count: {len(result.actual_agents)}")
        
        # Agent sequence comparison (full)
        self.console.print("\n   Full sequence comparison (all calls):")
        self.console.print(f"    Expected:  {' → '.join(result.expected_agents)}")
        self.console.print(f"    Actual:    {' → '.join(result.actual_agents)}")
        
        # Agent sequence comparison (unique - NEW)
        self.console.print("\n   Unique sequence comparison (duplicates & cycles removed):")
        self.console.print(f"    Expected:  {' → '.join(result.expected_agents)}")
        self.console.print(f"    Actual:    {' → '.join(result.actual_agents_unique)}")
        self.console.print(f"    [dim]Consecutive duplicates removed + supervisor↔researcher cycles collapsed before copywriter[/dim]")
        
        if result.missing_agents:
            self.console.print(f"\n   Missing agents: {', '.join(result.missing_agents)}")
        if result.extra_agents:
            self.console.print(f"    Extra agents: {', '.join(result.extra_agents)}")
        
        # Tool metrics
        self.console.print(f"\n{'─' * 70}")
        self.console.print(" [cyan bold]TOOL METRICS[/cyan bold]")
        self.console.print(f"{'─' * 70}")
        
        tool_status = "" if result.tool_count_match else ""
        self.console.print(f"  Full sequence accuracy: [yellow]{result.tool_accuracy:.1%}[/yellow] {tool_status}")
        self.console.print(f"  Unique sequence accuracy: [yellow bold]{result.tool_unique_accuracy:.1%}[/yellow bold] ")
        self.console.print(f"  Expected call count: {len(result.expected_tools)}")
        self.console.print(f"  Actual call count: {len(result.actual_tools)}")
        
        # Tool sequence comparison (full)
        self.console.print("\n   Full sequence comparison (all calls):")
        self.console.print(f"    Expected:  {' → '.join(result.expected_tools)}")
        self.console.print(f"    Actual:    {' → '.join(result.actual_tools)}")
        
        # Tool sequence comparison (unique - NEW)
        self.console.print("\n   Unique sequence comparison (consecutive duplicates removed):")
        self.console.print(f"    Expected:  {' → '.join(result.expected_tools)}")
        self.console.print(f"    Actual:    {' → '.join(result.actual_tools_unique)}")
        self.console.print(f"    [dim]Consecutive duplicates removed (e.g., [web_search, web_search, extract...] → [web_search, extract...])[/dim]")
        
        if result.missing_tools:
            self.console.print(f"\n   Missing tools: {', '.join(result.missing_tools)}")
        if result.extra_tools:
            self.console.print(f"    Extra tools: {', '.join(result.extra_tools)}")
        
        # Researcher metrics
        self.console.print(f"\n{'─' * 70}")
        self.console.print(" [cyan bold]RESEARCHER METRICS[/cyan bold]")
        self.console.print(f"{'─' * 70}")
        if result.researcher_metrics:
            rm = result.researcher_metrics
            self.console.print(f"  Overall score: [yellow bold]{rm.overall_score:.1%}[/yellow bold]")
            self.console.print(f"  Relevance: [yellow]{rm.relevance_score:.1%}[/yellow]")
            self.console.print(f"  Completeness: [yellow]{rm.completeness_score:.1%}[/yellow]")
            self.console.print(f"  Source quality: [yellow]{rm.source_quality_score:.1%}[/yellow]")
            self.console.print(f"  Citation accuracy: [yellow]{rm.citation_accuracy:.1%}[/yellow]")
            self.console.print(f"  Source diversity: [yellow]{rm.source_diversity:.1%}[/yellow]")
            self.console.print(f"\n   [cyan]Query extraction (LLM-based intent analysis):[/cyan]")
            self.console.print(f"    [dim]Original:[/dim] {rm.evaluation_details.get('query', 'N/A')}")
            self.console.print(f"    [green]Extracted:[/green] {rm.extracted_query}")
        else:
            self.console.print(f"  [red] Not available - check errors section for details[/red]")
        
        # Copywriter metrics
        self.console.print(f"\n{'─' * 70}")
        self.console.print("  [cyan bold]COPYWRITER METRICS[/cyan bold]")
        self.console.print(f"{'─' * 70}")
        if result.copywriter_metrics:
            cm = result.copywriter_metrics
            self.console.print(f"  Overall score: [yellow bold]{cm.overall_score:.1%}[/yellow bold]")
            self.console.print(f"  Research utilization: [yellow]{cm.research_utilization:.1%}[/yellow]")
            self.console.print(f"  Content coherence: [yellow]{cm.content_coherence:.1%}[/yellow]")
            self.console.print(f"  Writing quality: [yellow]{cm.writing_quality:.1%}[/yellow]")
            self.console.print(f"  Readability: [yellow]{cm.readability_score:.1%}[/yellow]")
            self.console.print(f"  Engagement potential: [yellow]{cm.engagement_potential:.1%}[/yellow]")
            self.console.print(f"  Format compliance: [yellow]{cm.format_compliance:.1%}[/yellow]")
        else:
            self.console.print(f"  [red] Not available - check errors section for details[/red]")
        
        # Workflow evaluator metrics
        self.console.print(f"\n{'─' * 70}")
        self.console.print("[cyan bold]WORKFLOW EVALUATOR METRICS[/cyan bold]")
        self.console.print(f"{'─' * 70}")
        if result.workflow_metrics:
            wm = result.workflow_metrics
            self.console.print(f"  Workflow coherence: [yellow]{wm.workflow_coherence:.1%}[/yellow]")
            self.console.print(f"  End-to-end quality: [yellow]{wm.end_to_end_quality:.1%}[/yellow]")
        else:
            self.console.print(f"  [red] Not available - check errors section for details[/red]")
        
        # Errors - ALWAYS SHOW (even if empty)
        self.console.print(f"\n{'─' * 70}")
        if result.errors:
            self.console.print(" [red bold]ERRORS & WARNINGS[/red bold]")
        else:
            self.console.print(" [green bold]NO ERRORS[/green bold]")
        self.console.print(f"{'─' * 70}")
        if result.errors:
            for error in result.errors:
                self.console.print(f"  {error}")
        else:
            self.console.print(f"  [green]All metrics calculated successfully[/green]")
        
        self.console.print("\n" + "=" * 70 + "\n")
    
    def show_all_results(self, results: List[WorkflowTestResult], model_name: str = None):
        """
        Display all test results
        
        Args:
            results: List of test results
            model_name: Model name used for the tests
        """
        model_display = f" ({model_name})" if model_name else ""
        self.console.print("\n" + "=" * 70)
        self.console.print(f" [cyan bold]ALL TEST RESULTS{model_display}[/cyan bold]")
        self.console.print("=" * 70 + "\n")
        
        # Summary table
        table = Table(show_header=True, header_style="bold cyan", show_lines=True)
        table.add_column("Test", style="white")
        table.add_column("Status", justify="center")
        table.add_column("Time", justify="right", style="yellow")
        table.add_column("Workflow", justify="right", style="yellow")
        table.add_column("Agent", justify="right", style="blue")
        table.add_column("Tool", justify="right", style="magenta")
        table.add_column("Researcher", justify="right", style="green")
        table.add_column("Copywriter", justify="right", style="cyan")
        
        for result in results:
            status = "" if result.success else ""
            researcher_score = f"{result.researcher_metrics.overall_score:.1%}" if result.researcher_metrics else "N/A"
            copywriter_score = f"{result.copywriter_metrics.overall_score:.1%}" if result.copywriter_metrics else "N/A"
            
            table.add_row(
                result.test_name,
                status,
                f"{result.execution_time:.1f}s",
                f"{result.overall_accuracy:.1%}",
                f"{result.agent_unique_accuracy:.1%}",
                f"{result.tool_unique_accuracy:.1%}",
                researcher_score,
                copywriter_score
            )
        
        self.console.print(table)
        
        # Summary
        total = len(results)
        passed = sum(1 for r in results if r.success)
        avg_accuracy = sum(r.overall_accuracy for r in results) / total if total > 0 else 0
        total_time = sum(r.execution_time for r in results)
        
        summary_panel = Panel(
            f" **Passed tests:** {passed}/{total} ({passed/total*100:.0f}%)\n"
            f" **Average accuracy:** {avg_accuracy:.1%}\n"
            f"  **Total time:** {total_time:.2f}s",
            title=" Summary",
            border_style="green" if passed == total else "yellow",
            title_align="center"
        )
        self.console.print("\n")
        self.console.print(summary_panel)
        
        # Detailed results
        if Confirm.ask("\n[cyan]View detailed results?[/cyan]", default=False):
            for result in results:
                self.show_test_result(result)
    
    async def run_interactive(self):
        """Run interactive mode"""
        try:
            self.show_welcome()
            
            # Model selection at the beginning
            self.show_model_selection_menu()
            
            while True:
                try:
                    choice = self.show_test_menu()
                    
                    if choice == "q":
                        self.console.print("\n[yellow] Goodbye![/yellow]\n")
                        break
                    
                    await self.run_selected_test(choice)
                    
                    # Run another test?
                    if not Confirm.ask("\n[cyan]Run another test?[/cyan]", default=True):
                        self.console.print("\n[yellow] Goodbye![/yellow]\n")
                        break
                    
                    # Ask if user wants to change model selection
                    if Confirm.ask("\n[cyan]Change model selection?[/cyan]", default=False):
                        self.show_model_selection_menu()
                    
                    self.console.print("\n")
                
                except KeyboardInterrupt:
                    self.console.print("\n\n[yellow] Program interrupted![/yellow]\n")
                    break
                except Exception as e:
                    self.console.print(f"\n[red] Error occurred: {e}[/red]\n")
                    import traceback
                    traceback.print_exc()
        
        finally:
            # OPTIMIZATION: Cleanup all cached models at the end
            self.console.print("\n[cyan] Cleaning up resources...[/cyan]")
            from semantic_similarity import cleanup_similarity_calculator
            from copywriter_metrics import cleanup_sentiment_models
            
            cleanup_similarity_calculator()
            cleanup_sentiment_models()
            self.console.print("[green] Cleanup complete[/green]\n")


async def main():
    """Main program - start test runner"""
    runner = WorkflowTestRunner()
    await runner.run_interactive()


if __name__ == "__main__":
    asyncio.run(main())

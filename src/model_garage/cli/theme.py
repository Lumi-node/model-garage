"""Colours and tables for the Model Garage command line."""

from rich.console import Console
from rich.table import Table
from rich.theme import Theme

GARAGE_THEME = Theme(
    {
        "info": "cyan",
        "success": "green",
        "warning": "yellow",
        "error": "red bold",
        "highlight": "bold magenta",
        "dim": "dim white",
        "part.attention": "bold cyan",
        "part.ffn": "bold green",
        "part.embedding": "bold yellow",
        "part.norm": "dim cyan",
        "part.head": "bold magenta",
        "model": "bold white",
        "layer": "blue",
    }
)

console = Console(theme=GARAGE_THEME)

BANNER = (
    "[bold]Model Garage[/bold] [dim]v{version}[/dim]\n"
    "[dim]Edit the weights of language models part by part.[/dim]"
)


def print_banner(version: str | None = None):
    """Print the Model Garage banner."""
    if version is None:
        from model_garage import __version__ as version
    console.print(BANNER.format(version=version))


def print_model_card(info: dict):
    """Print a model info card."""
    table = Table(
        title=f"[model]{info.get('model_id', 'Unknown')}[/model]",
        border_style="cyan",
        title_style="bold cyan",
        show_header=False,
        padding=(0, 2),
    )
    table.add_column("Property", style="dim")
    table.add_column("Value", style="bold")

    for key, value in info.items():
        if key == "model_id":
            continue
        display_key = key.replace("_", " ").title()
        if isinstance(value, int) and value > 1000:
            display_value = f"{value:,}"
        else:
            display_value = str(value)
        table.add_row(display_key, display_value)

    console.print(table)


def print_parts_table(parts: dict, title: str = "Components"):
    """Print a table of model parts."""
    table = Table(title=title, border_style="cyan")
    table.add_column("Part", style="bold")
    table.add_column("Type", style="part.attention")
    table.add_column("Layer", style="layer")
    table.add_column("Dims", style="dim")

    type_styles = {
        "attention": "part.attention",
        "ffn": "part.ffn",
        "embedding": "part.embedding",
        "layer_norm": "part.norm",
        "output_head": "part.head",
        "full_layer": "bold white",
    }

    for name, part in parts.items():
        # A registry PartSpec has part_type and layer_idx. An extractor ComponentSpec has
        # component_type, and its layer is the number at the end of its name.
        kind = getattr(part, "part_type", None) or getattr(part, "component_type", "")
        part_type = kind.value if hasattr(kind, "value") else str(kind)
        style = type_styles.get(part_type, "white")
        layer_idx = getattr(part, "layer_idx", None)
        suffix = name.rsplit(".", 1)[-1]
        if layer_idx is None and "." in name and suffix.isdigit():
            layer_idx = int(suffix)
        layer = "-" if layer_idx is None else str(layer_idx)
        dims = f"{part.input_dim} -> {part.output_dim}"
        table.add_row(name, f"[{style}]{part_type}[/{style}]", layer, dims)

    console.print(table)

"""
Simple color utility for terminal output using ANSI escape codes.
Includes gruvbox color scheme.
"""

# ANSI escape codes
RESET = '\033[0m'

# Gruvbox colors (RGB format)
GRUVBOX_BLUE = '\033[38;2;69;133;136m'      # #458588
GRUVBOX_RED = '\033[38;2;251;73;52m'        # #fb4934
GRUVBOX_GREEN = '\033[38;2;184;187;38m'     # #b8bb26
GRUVBOX_YELLOW = '\033[38;2;250;189;47m'    # #fabd2f
GRUVBOX_PURPLE = '\033[38;2;211;134;155m'   # #d3869b
GRUVBOX_AQUA = '\033[38;2;142;192;124m'     # #8ec07c
GRUVBOX_ORANGE = '\033[38;2;254;128;25m'    # #fe8019
GRUVBOX_GRAY = '\033[38;2;168;153;132m'     # #a89984

# Label colorizers
def info(text):
    """Color text with gruvbox gray for [info] labels."""
    return f"{GRUVBOX_GRAY}{text}{RESET}"

def result(text):
    """Color text with gruvbox blue for [result] labels."""
    return f"{GRUVBOX_BLUE}{text}{RESET}"

def error(text):
    """Color text with gruvbox red for [error] labels."""
    return f"{GRUVBOX_RED}{text}{RESET}"

def summary(text):
    """Color text with gruvbox green for [summary] labels."""
    return f"{GRUVBOX_GREEN}{text}{RESET}"

def success(text):
    """Color text with gruvbox green for success messages."""
    return f"{GRUVBOX_GREEN}{text}{RESET}"

# For quick label formatting
def label(label_text, color_func=result):
    """Format a label with brackets and color."""
    return color_func(f"[{label_text}]")

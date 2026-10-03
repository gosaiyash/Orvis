def format_chatml(system_prompt: str, user_prompt: str) -> str:
    """Format a prompt for Qwen 2.5 using ChatML format."""
    return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

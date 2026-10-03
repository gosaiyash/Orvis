from orvis.llm.prompts import format_chatml

def test_format_chatml():
    sys_prompt = "You are a helpful assistant."
    user_prompt = "Hello!"
    
    formatted = format_chatml(sys_prompt, user_prompt)
    
    expected = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
    assert formatted == expected

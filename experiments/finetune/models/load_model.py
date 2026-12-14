"""Shared helpers for loading LLaDA models in experiments."""
import torch

LLADA_MASK_ID = 126336


def load_llada(name_or_path='GSAI-ML/LLaDA-8B-Instruct', device='cuda', dtype=torch.bfloat16):
    """Load a LLaDA model + tokenizer, configured for left-padded batch sampling."""
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(name_or_path, trust_remote_code=True, torch_dtype=dtype)
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True)
    # Sampling code assumes left padding (prompt occupies the left, generation the right).
    tokenizer.padding_side = 'left'
    assert tokenizer.pad_token_id != LLADA_MASK_ID, 'pad token must differ from the mask token'
    return model, tokenizer


def encode_chat(tokenizer, prompts, device):
    """Apply the chat template to user prompts and return left-padded (input_ids, attention_mask)."""
    texts = [tokenizer.apply_chat_template([{'role': 'user', 'content': p}],
                                           add_generation_prompt=True, tokenize=False)
             for p in prompts]
    enc = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors='pt')
    return enc['input_ids'].to(device), enc['attention_mask'].to(device)


def load_llada_for_training(name_or_path='GSAI-ML/LLaDA-8B-Instruct', device='cuda', dtype=torch.bfloat16,
                            tokenizer_name_or_path=None):
    """Load a LLaDA model + tokenizer for fine-tuning (train mode; padding is done by the SFT collator)."""
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(name_or_path, trust_remote_code=True, torch_dtype=dtype)
    model = model.to(device).train()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path or name_or_path, trust_remote_code=True)
    return model, tokenizer

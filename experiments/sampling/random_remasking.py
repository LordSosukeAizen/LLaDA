import torch
from torch.distributions import Categorical
from transformers import AutoTokenizer, AutoModel

def _temperature_sampling(_logits, _temperature=0.):
    if _temperature == 0.0:
        return  torch.argmax(_logits, dim=-1)
    _logits = _logits / _temperature
    dist = Categorical(logits=_logits)
    _gen_logits = dist.sample()
    if len(_gen_logits.shape) == 1:
        _gen_logits = _gen_logits.unsqueeze(-1)
    return _gen_logits

@torch.no_grad()
def generate(model, prompt, attention_mask=None, sampling_steps=128, gen_length=128,
             temperature=0., mask_id=126336):
    B, P = prompt.shape
    x = torch.full((B, P + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :P] = prompt
    if attention_mask is not None:
        attention_mask = torch.cat(
            [attention_mask, torch.ones((B, gen_length), dtype=attention_mask.dtype, device=model.device)],
            dim=-1)

    for step in range(sampling_steps):
        mask_index = (x == mask_id)
        logits = model(x, attention_mask=attention_mask).logits
        x0 = _temperature_sampling(logits, temperature)
        x0 = torch.where(mask_index, x0, x)            # keep prompt + already-decoded tokens

        n_remask = gen_length - (step + 1) * gen_length // sampling_steps
        if n_remask > 0:
            for b in range(B):
                cand = mask_index[b, P:].float()        # only this row's masked positions
                idx = torch.multinomial(cand, n_remask) # random remasking
                x0[b, P + idx] = mask_id
        x = x0

    return x   # full sequence; main() slices off the prompt

@torch.no_grad()
def var_generate(model, tokenizer, prompt, steps, gen_length, 
                 temperature=0., mask_id=5, stop_tokens=None):
    """Generate one block at a time without adding future mask blocks."""

    x = prompt.clone()
    stop_tokens = stop_tokens or []
    x = generate(
        model, x, sampling_steps=steps, gen_length=gen_length,  temperature=temperature, mask_id=mask_id,
    )
    _ = tokenizer.decode(x[0, prompt.shape[1]:], skip_special_tokens=False)
    return x


def main():
    device = 'cuda'

    model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)

    # The LLaDA architecture theoretically supports both left-padding and right-padding. 
    # However, the sampling code implementation is simpler with left-padding.
    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    # If the padding ID equals the mask ID, you need to modify our generate function to achieve correct inference.
    assert tokenizer.pad_token_id != 126336

    prompts = [ "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?",
             "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages?",
             "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm?"]

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    messages = [{"role": "user", "content": prompt} for prompt in prompts]
    prompts = [tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False) for message in messages]

    encoded_outputs = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt"
    )
    input_ids = encoded_outputs['input_ids'].to(device)
    attention_mask = encoded_outputs['attention_mask'].to(device)

    out = generate(model, input_ids, attention_mask, sampling_steps=128, gen_length=128, temperature=0.)
    output = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)
    for o in output:
        print(o)
        print('-' * 50)

if __name__ == '__main__':
    main()

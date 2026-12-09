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
def generate(model,  \
             prompt,  \
             attention_mask=None, \
             sampling_steps=128, \
             gen_length=128, \
             temperature=0., \
             mask_id=126336):
    """Sample from a masked diffusion LM (LLaDA) using random remasking.

    Generation starts from a fully masked response of length ``gen_length``
    appended to the prompt. At each of ``sampling_steps`` reverse-diffusion
    steps the model predicts tokens for every masked position; then a random
    subset of those positions is remasked so that the number of masks
    decreases linearly to zero by the final step. Prompt tokens and tokens
    already unmasked in earlier steps are never changed.

    Args:
        model: LLaDA model (e.g. ``GSAI-ML/LLaDA-8B-Instruct``) whose forward
            pass returns an object with ``.logits`` of shape ``(B, L, V)``.
        prompt (torch.LongTensor): Left-padded prompt token IDs, shape ``(B, P)``.
        attention_mask (torch.Tensor, optional): Prompt attention mask, shape
            ``(B, P)``. It is extended with ones over the generated region.
            Default ``None``.
        sampling_steps (int): Number of denoising steps. Should not exceed
            ``gen_length``; ideally ``gen_length`` is divisible by it.
            Default 128.
        gen_length (int): Number of tokens to generate. Default 128.
        temperature (float): Sampling temperature. ``0`` uses greedy (argmax)
            decoding; ``> 0`` samples from the softmax of ``logits / temperature``.
            Default 0.
        mask_id (int): Token ID of the ``[MASK]`` token. Must differ from the
            tokenizer's pad token ID. Default 126336 (LLaDA).

    Returns:
        torch.LongTensor: Full sequences of shape ``(B, P + gen_length)``,
        prompt included. Slice with ``out[:, P:]`` to get only the generated
        tokens.

    Note:
        Positions to remask are chosen uniformly at random. LLaDA's reference
        sampler instead remasks the lowest-confidence predictions, so expect
        lower answer quality from this function; it serves as a baseline.
    """
    B, P = prompt.shape
    x = torch.full((B, P + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :P] = prompt
    if attention_mask is not None:
        attention_mask = torch.cat(
            [attention_mask, torch.ones((B, gen_length), \
                dtype=attention_mask.dtype, device=model.device)], \
            dim=-1) \

    for step in range(sampling_steps):
        mask_index = x == mask_id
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


def main():
    device = 'cuda'

    model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', \
        trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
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

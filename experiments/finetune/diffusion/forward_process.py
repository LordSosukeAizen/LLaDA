import torch

MASK_ID = 126336


def forward_process(input_ids, prompt_lengths=None, eps=1e-3):
    '''
    Forward corruption: sample t ~ U(0, 1) per sequence and mask each token with
    probability p = (1 - eps) * t + eps. If prompt_lengths is given, prompt tokens
    are never masked (SFT).

    Returns (noisy_input_ids, masked_indices, p_mask).
    '''
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    t = torch.rand((batch_size,), device=device)
    p_mask = ((1 - eps) * t + eps).unsqueeze(-1).expand(-1, seq_len)

    masked_indices = torch.rand((batch_size, seq_len), device=device) < p_mask
    if prompt_lengths is not None:
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        masked_indices &= positions >= prompt_lengths.unsqueeze(-1)

    noisy_input_ids = torch.where(masked_indices, MASK_ID, input_ids)
    return noisy_input_ids, masked_indices, p_mask

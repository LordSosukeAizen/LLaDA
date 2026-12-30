import torch
import torch.nn.functional as F

from experiments.finetune.diffusion.forward_process import MASK_ID, forward_process

def sft_loss(model, input_ids, prompt_lengths, eps=1e-3):
    '''
    LLaDA SFT loss (GUIDELINES.md, "SFT"):
      mask answer tokens at a random ratio, predict them from the noisy sequence,
      weight each token's CE by 1/p_mask and normalise by the answer length
      (padding EOS tokens included).
    '''
    noisy, masked, p_mask = forward_process(input_ids, prompt_lengths, eps=eps)

    seq_len = input_ids.shape[1]
    answer_lengths = (seq_len - prompt_lengths).unsqueeze(-1).expand(-1, seq_len)

    logits = model(input_ids=noisy).logits

    if not masked.any():  # possible with tiny t; keep the graph connected
        return logits.sum() * 0.0

    token_loss = F.cross_entropy(logits[masked].float(), input_ids[masked],
                                 reduction='none') / p_mask[masked]
    return torch.sum(token_loss / answer_lengths[masked]) / input_ids.shape[0]


def block_sft_loss(model, input_ids, prompt_lengths, block_length=32, eps=1e-3):
  
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    positions = torch.arange(seq_len, device=device).unsqueeze(0)              # (1, L)
    prompt_lengths = prompt_lengths.unsqueeze(-1)                               # (B, 1)

    # Pick one answer block per sequence.
    answer_lengths = (seq_len - prompt_lengths).clamp(min=1)                    # (B, 1)
    num_blocks = (answer_lengths + block_length - 1) // block_length            # ceil, (B, 1)
    block_idx = (torch.rand((batch_size, 1), device=device) * num_blocks).long()
    block_idx = torch.minimum(block_idx, num_blocks - 1)

    block_start = prompt_lengths + block_idx * block_length                     # (B, 1)
    block_end = (block_start + block_length).clamp(max=seq_len)                 # (B, 1)
    in_block = (positions >= block_start) & (positions < block_end)             # (B, L)
    after_block = positions >= block_end                                        # (B, L)

    # Random masking inside the current block only.
    t = torch.rand((batch_size, 1), device=device)
    p_mask = ((1 - eps) * t + eps).expand(-1, seq_len)                          # (B, L)
    masked = in_block & (torch.rand((batch_size, seq_len), device=device) < p_mask)

    noisy = torch.where(masked | after_block, MASK_ID, input_ids)
    logits = model(input_ids=noisy).logits

    if not masked.any():  # possible with tiny t; keep the graph connected
        return logits.sum() * 0.0

    block_lengths = (block_end - block_start).clamp(min=1).expand(-1, seq_len)  # (B, L)
    token_loss = F.cross_entropy(logits[masked].float(), input_ids[masked],
                                 reduction='none') / p_mask[masked]
    return torch.sum(token_loss / block_lengths[masked]) / batch_size

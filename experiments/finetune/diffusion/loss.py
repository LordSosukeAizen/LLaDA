import torch
import torch.nn.functional as F

from experiments.finetune.diffusion.forward_process import forward_process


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

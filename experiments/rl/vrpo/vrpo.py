import torch
import torch.nn.functional as F

MASK_ID = 126336


def forward_process(input_ids, prompt_lengths=None, eps=1e-3, n_t=2):
    '''
    Forward corruption: sample t ~ U(0, 1) per sequence and mask each token with
    probability p = (1 - eps) * t + eps. If prompt_lengths is given, prompt tokens
    are never masked (SFT).

    Returns (noisy_input_ids, masked_indices, p_mask).
    '''
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    t = torch.rand((batch_size, n_t,), device=device)
    p_mask = ((1 - eps) * t + eps).unsqueeze(-1).expand(-1, seq_len)

    masked_indices = torch.rand((batch_size, seq_len), device=device) < p_mask
    if prompt_lengths is not None:
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        masked_indices &= positions >= prompt_lengths.unsqueeze(-1)

    noisy_input_ids = torch.where(masked_indices, MASK_ID, input_ids)
    return noisy_input_ids, masked_indices, p_mask


def _elbo_loss(model, prompt_ids, answer_ids, prompt_lengths, n_t:int =2):
    '''
    ELBO LOSS
    '''
    if n_t < 1:
        raise ValueError("number of diffusion steps should be >= 1")
    if n_t is not isinstance(n_t, int):
        raise ValueError("n_t should be an integer")
    
    input_ids = prompt_ids + answer_ids
    input_ids = input_ids.unsqueeze(1).repeat(1, n_t, 1)
    noisy_ids, masked_indices, p_mask = \
        forward_process(input_ids, prompt_lengths, eps=1e-3, n_t=n_t)

    seq_len = input_ids.shape[1]
    answer_lengths = (seq_len - prompt_lengths).unsqeeze(-1).expand(-1, seq_len)

    logits = model(noisy_ids).logits
    _loss = F.cross_entropy(logits[masked_indices], input_ids[masked_indices], \
                                reduction='none') / p_mask[masked_indices]
    _loss = torch.sum(_loss / answer_lengths[masked_indices]) / input_ids.shape[0]
    return _loss / n_t


def vrpo_loss(model,\
            model_ref, \
            prompt_ids, \
            chosen_answer_ids, rejected_answer_ids, \
            prompt_lengths,
            beta=0.1,
            n_t=2):
    '''
    VRPO LOSS
    '''
    curr_elbo_w = _elbo_loss(model, prompt_ids, chosen_answer_ids, prompt_lengths, n_t)
    curr_elbo_l = _elbo_loss(model, prompt_ids, rejected_answer_ids, prompt_lengths, n_t)

    ref_elbo_w = _elbo_loss(model_ref, prompt_ids, chosen_answer_ids, prompt_lengths, n_t)
    ref_elbo_l = _elbo_loss(model_ref, prompt_ids, rejected_answer_ids, prompt_lengths, n_t)

    alignment_score = (curr_elbo_w - ref_elbo_w) - (curr_elbo_l - ref_elbo_l)
    alignment_score *= beta
    loss = -1 * torch.sigmoid(alignment_score).log()
    return loss
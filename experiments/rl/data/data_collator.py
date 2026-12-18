import torch

LLADA_EOS_ID = 126081  # <|endoftext|>


class LLaDAAlignCollator:
    '''
    Pads a batch for LLaDA Alignment.

    Sequences are right-padded with EOS (not a pad token), and NO attention mask
    is returned: in LLaDA SFT the padding EOS tokens are part of the answer and
    are trained on, which is how the model learns to control response length.
    '''

    def __init__(self, eos_id=LLADA_EOS_ID, max_length=512):
        self.eos_id = eos_id
        self.max_length = max_length

    def __call__(self, features):
        seq_len = min(max(len(f['input_ids']) for f in features), self.max_length)
        input_ids = torch.full((len(features), seq_len), self.eos_id, dtype=torch.long)
        for i, f in enumerate(features):
            ids = f['input_ids'][:seq_len]
            input_ids[i, :len(ids)] = torch.as_tensor(ids, dtype=torch.long)
        prompt_lengths = torch.tensor([f['prompt_length'] for f in features], dtype=torch.long)
        return {'input_ids': input_ids, 'prompt_lengths': prompt_lengths}

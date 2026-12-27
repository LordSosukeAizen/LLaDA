import torch

LLADA_EOS_ID = 126081  # <|endoftext|>


class LLaDAAlignmentCollator:
    '''
    Pads a batch for LLaDA Alignment.

    Sequences are right-padded with EOS (not a pad token), and NO attention mask
    is returned: in LLaDA Alignment the padding EOS tokens are part of the answer and
    are trained on, which is how the model learns to control response length.
    '''

    def __init__(self, eos_id=LLADA_EOS_ID, max_length=512):
        self.eos_id = eos_id
        self.max_length = max_length


    def __call__(self, items):
        aligned_seq_len = min(max(len(item['+ve']['input_ids']) for item in items), self.max_length)
        misaligned_seq_len = min(max(len(item['-ve']['input_ids']) for item in items),\
                                                            self.max_length)
        seq_len = min(aligned_seq_len, misaligned_seq_len)

        aligned_inputs_ids = torch.full((len(items), seq_len), self.eos_id, dtype=torch.long)
        misaligned_inputs_ids = torch.full((len(items), seq_len), self.eos_id, dtype=torch.long)
        for idx, item in enumerate(items):
            ids = item['+ve']['input_ids'][:seq_len]
            aligned_inputs_ids[idx, :len(ids)] = torch.tensor(ids, dtype=torch.long)

            ids = item['-ve']['input_ids'][:seq_len]
            misaligned_inputs_ids[idx, :len(ids)] =  torch.tensor(ids, dtype=torch.long)

        prompt_lengths = torch.tensor([item['prompt_length'] for item in items], dtype=torch.long)

        return {'chosen_answer_ids': aligned_inputs_ids,
                'rejected_answer_ids': misaligned_inputs_ids,
                'prompt_lengths': prompt_lengths}

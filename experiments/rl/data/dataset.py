import re
from torch.utils.data import Dataset
from datasets import load_dataset
from experiments.sampling.random_remasking import generate
from experiments.finetune.models.load_model import load_llada

LLADA_MASK_ID = 126336
LLADA_EOT_ID = 126348  # <|eot_id|>: ends the assistant turn

class GSM8KAlignmentDataset(Dataset):
    """
    GSM8KAlignmentDataset
    """

    def __init__(self, dataset_name, _model, split, tokenizer, max_length=512):
        self._model = _model
        self.split  = split
        self._tokenizer = tokenizer

        self._raw = load_dataset(dataset_name, 'main', split=split)

        self.examples = []
        n_skipped = 0

        for item in self._raw:
            _ques, _rationale, _ans = self._preprocess_data(item['question'], item['answer'])
            _item = self._generate_labels(_ques, _rationale, _ans)

            if _item is None:
                continue

            answer = f"{_rationale}\nThe final answer is {_ans}"
            prompt = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': _ques}],
                add_generation_prompt=True, tokenize=False)

            prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
            aligned_answer_ids = \
                tokenizer(answer, add_special_tokens=False)['input_ids'] + [LLADA_EOT_ID]
            misaligned_answer_ids = \
                tokenizer(_item['rationale'], add_special_tokens=False)['input_ids'] + [LLADA_EOT_ID]

            positive_input_ids = (prompt_ids + aligned_answer_ids)[:max_length]
            negative_input_ids = (prompt_ids + misaligned_answer_ids)[:max_length]

            # Need at least one answer token to train on.
            if len(prompt_ids) >= len(positive_input_ids) or \
                            len(prompt_ids) >= len(negative_input_ids) :
                n_skipped += 1
                continue

            assert LLADA_MASK_ID not in positive_input_ids
            assert LLADA_MASK_ID not in negative_input_ids

            example = {
                'question': _ques,
                '+ve': {
                    'reasoning': _rationale,
                    'final_answer': _ans,
                    'input_ids': positive_input_ids
                },
                '-ve': {
                    'reasoning': _item['rationale'],
                    'final_answer': _item['final_ans'],
                    'input_ids': negative_input_ids
                },
                'prompt_length': len(prompt_ids),
            }
            self.examples.append(example)

        if n_skipped:
            print(f"Skipped {n_skipped} examples whose prompt exceeds max_length={max_length}")



    def _preprocess_data(self, _raw_ques, _raw_ans):
        _ans = _raw_ans.split('####')[-1].strip()
        _rationale = re.sub(r"<<[^>]*>>", "", _raw_ans.split('####')[0].strip())
        return _raw_ques, _rationale, _ans

    def _generate_labels(self, _ques, _rationale, _ans):
        _prompt = self._tokenizer.apply_chat_template(
            [{'role': 'user', 'content': _ques}],
            add_generation_prompt=True, tokenize=False
        )
        _answer = f"{_rationale}\nThe final answer is {_ans}"

        _tokenized_ids = self._tokenizer(_prompt, add_special_tokens=False)
        _prompt_ids = _tokenized_ids['input_ids']
        _attention_mask = _tokenized_ids['attention_mask']

        out = generate(self._model, _prompt_ids, _attention_mask, \
            sampling_steps=128, gen_length=128, temperature=0.5)
        output = self._tokenizer.decode(out[_prompt_ids.shape[1]:], \
                                                skip_special_tokens=True)

        generated_ans = output.strip('').split(' ')[-1]

        if generated_ans != _ans:
            _item = {
                'question': _ques,
                'rationale': output,
                'final_ans': generated_ans
            }
            return _item

        return None

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int):
        return self.examples[idx]



if __name__ == "__main__":

    model, tokenizer = load_llada()
    gsm8k = GSM8KAlignmentDataset(dataset_name='openai/gsm8k', _model=model, \
                                    split='train', tokenizer=tokenizer)
    sample = gsm8k[0]
    print(sample)
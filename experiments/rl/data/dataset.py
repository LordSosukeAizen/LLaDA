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

    def __init__(self, dataset_name, _model, split, tokenizer, max_length=512, batch_size=8, max_examples=10):
        self.split  = split
        self._tokenizer = tokenizer

        self._raw = load_dataset(dataset_name, 'main', split=split)

        # Preprocess everything once: question, rationale, answer, chat prompt.
        records = []
        for item in self._raw:
            _ques, _rationale, _ans = self._preprocess_data(item['question'], item['answer'])
            prompt = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': _ques}],
                add_generation_prompt=True, tokenize=False)
            records.append((_ques, _rationale, _ans, prompt))

        self.examples = []
        n_correct, n_skipped = 0, 0

        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            outputs = self._generate_batch(_model, [r[-1] for r in batch])

            for (_ques, _rationale, _ans, prompt), output in zip(batch, outputs):
                _item = self._generate_labels(_ques, _ans, output)

                if _item is None:
                    n_correct += 1
                    continue

                answer = f"{_rationale}\nThe final answer is {_ans}"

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

                if len(self.examples) > max_examples:
                    break

            if len(self.examples) > max_examples:
                break

        if n_skipped or n_correct > 0:
            print(f"Skipped {n_correct} (model already correct), {n_skipped} (too long)")

    def _extract_answer(self, text):
        m = re.search(r"The final answer is\s*\$?\s*(-?[\d,]*\.?\d+)", text)
        if m:
            return m.group(1).replace(',', '')
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        return nums[-1].replace(',', '').rstrip('.') if nums else None


    def _preprocess_data(self, _raw_ques, _raw_ans):
        _ans = _raw_ans.split('####')[-1].strip()
        _rationale = re.sub(r"<<[^>]*>>", "", _raw_ans.split('####')[0].strip())
        return _raw_ques, _rationale, _ans

    def _generate_batch(self, _model, prompts):
        """Generate responses for a batch of chat-formatted prompts (left-padded)."""
        padding_side = self._tokenizer.padding_side
        self._tokenizer.padding_side = 'left'   # generate() assumes left-padding
        try:
            enc = self._tokenizer(prompts, add_special_tokens=False,
                                  padding=True, return_tensors="pt")
        finally:
            self._tokenizer.padding_side = padding_side

        assert self._tokenizer.pad_token_id != LLADA_MASK_ID
        input_ids = enc['input_ids'].to(_model.device)
        attention_mask = enc['attention_mask'].to(_model.device)

        out = generate(_model, input_ids, attention_mask, \
            sampling_steps=128, gen_length=256, temperature=0.5)
        return self._tokenizer.batch_decode(out[:, input_ids.shape[1]:], \
                                                skip_special_tokens=True)

    def _generate_labels(self, _ques, _ans, output):
        generated_ans = self._extract_answer(text=output)

        if generated_ans is None or generated_ans != _ans.replace(',', ''):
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

import json
import re

from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer

LLADA_MASK_ID = 126336
LLADA_EOT_ID = 126348  # <|eot_id|>: ends the assistant turn


class GSM8KMathDataset(Dataset):
    '''
    GSM8K in LLaDA SFT format.

    Each item is an UNPADDED sequence  <chat prompt><answer><|eot_id|>
    plus the prompt length. Padding (with EOS) is done by LLaDASFTCollator.
    '''

    def __init__(self, dataset_name, split, tokenizer, max_length=512, max_examples=None):
        self.tokenizer = tokenizer
        self.max_length = max_length

        raw = load_dataset(dataset_name, 'main', split=split)
        if len(raw) == 0:
            raise ValueError("No Data is found")
        if max_examples is not None:
            raw = raw.select(range(min(max_examples, len(raw))))

        self.examples = []
        n_skipped = 0
        for item in raw:
            question, rationale, final_ans = self._preprocess(item['question'], item['answer'])
            answer = f"{rationale}\nThe final answer is {final_ans}"

            prompt = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': question}],
                add_generation_prompt=True, tokenize=False)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
            answer_ids = tokenizer(answer, add_special_tokens=False)['input_ids'] + [LLADA_EOT_ID]

            input_ids = (prompt_ids + answer_ids)[:max_length]
            # Need at least one answer token to train on.
            if len(prompt_ids) >= len(input_ids):
                n_skipped += 1
                continue
            assert LLADA_MASK_ID not in input_ids

            self.examples.append({
                'question': question,
                'reasoning': rationale,
                'final_answer': final_ans,
                'input_ids': input_ids,
                'prompt_length': len(prompt_ids),
            })

        if n_skipped:
            print(f"Skipped {n_skipped} examples whose prompt exceeds max_length={max_length}")

    @staticmethod
    def _preprocess(question, ans):
        final_ans = ans.split('####')[-1].strip()
        rationale = re.sub(r"<<[^>]*>>", "", ans.split('####')[0].strip())  # drop calculator annotations
        return question.strip(), rationale, final_ans

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def save(self, file):
        with open(file, 'w') as fp:
            json.dump(self.examples, fp)
        print(f"dataset is successfully saved to {file}")

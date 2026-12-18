import re
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from experiments.sampling.random_remasking import generate
from experiments.finetune.models.load_model import load_llada

LLADA_MASK_ID = 126336
LLADA_EOT_ID = 126348  # <|eot_id|>: ends the assistant turn

# Small autoregressive model (~500M) used to produce negatives: it is wrong on GSM8K far
# more often than LLaDA-8B, so far fewer questions are dropped as "already correct".
ARM_MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'
ARM_INSTRUCTION = "Solve the problem step by step. End your response with 'The final answer is <number>'."

class GSM8KAlignmentDataset(Dataset):
    """
    GSM8KAlignmentDataset
    """

    def __init__(self, dataset_name, _model, split, tokenizer, max_length=512, batch_size=8, max_examples=10, use='arm',
                 arm_model_name=ARM_MODEL_NAME, arm_model=None, arm_tokenizer=None,
                 arm_temperature=0.8, arm_max_new_tokens=256):
        """
        _model / tokenizer: the LLaDA policy model and its tokenizer. `tokenizer` is always used to
            build input_ids; `_model` is only used for generation when use='diffusion'.
        use='arm': negatives are sampled from a small autoregressive model (arm_model_name, or a
            preloaded arm_model + arm_tokenizer) and re-tokenized with the LLaDA tokenizer.
        """
        self.split  = split
        self._tokenizer = tokenizer
        self._arm_temperature = arm_temperature
        self._arm_max_new_tokens = arm_max_new_tokens

        if use == 'arm':
            if arm_model is None or arm_tokenizer is None:
                device = _model.device if _model is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
                arm_model, arm_tokenizer = self._load_arm(arm_model_name, device)
            self._arm_model, self._arm_tokenizer = arm_model, arm_tokenizer
        elif use != 'diffusion':
            raise ValueError(f"use must be 'arm' or 'diffusion', got {use!r}")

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
            if use == 'diffusion':
                outputs = self._generate_batch_llada(_model, [r[-1] for r in batch])
            else:
                # The ARM has its own chat template, so it gets the raw question, not the LLaDA prompt.
                outputs = self._generate_batch_arm([r[0] for r in batch])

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

    @staticmethod
    def _load_arm(name_or_path, device, dtype=torch.bfloat16):
        """Load a small causal LM + tokenizer, configured for left-padded batch generation."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name_or_path)
        tok.padding_side = 'left'
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name_or_path, torch_dtype=dtype).to(device).eval()
        return model, tok

    @torch.no_grad()
    def _generate_batch_arm(self, questions):
        """Sample a response per question from the small ARM (left-padded batch)."""
        tok, model = self._arm_tokenizer, self._arm_model
        prompts = [tok.apply_chat_template(
                        [{'role': 'user', 'content': f"{q}\n{ARM_INSTRUCTION}"}],
                        add_generation_prompt=True, tokenize=False)
                   for q in questions]
        enc = tok(prompts, add_special_tokens=False, padding=True, return_tensors='pt').to(model.device)

        out = model.generate(**enc, max_new_tokens=self._arm_max_new_tokens,
                             do_sample=True, temperature=self._arm_temperature, top_p=0.95,
                             pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)

    def _generate_batch_llada(self, _model, prompts):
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

    # ARM negatives only need the LLaDA tokenizer, not the 8B model.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    gsm8k = GSM8KAlignmentDataset(dataset_name='openai/gsm8k', _model=None, \
                                    split='train', tokenizer=tokenizer, use='arm')
    sample = gsm8k[0]
    print(sample)

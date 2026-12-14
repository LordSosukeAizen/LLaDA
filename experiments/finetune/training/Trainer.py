'''
Optional alternative to train.py: use Hugging Face's Trainer with the LLaDA SFT loss.

    trainer = DiffusionModelTrainer(
        model=model,
        args=TrainingArguments(output_dir='checkpoints/hf', bf16=True,
                               per_device_train_batch_size=2, gradient_accumulation_steps=8,
                               learning_rate=1e-4, num_train_epochs=2,
                               remove_unused_columns=False),  # keep 'prompt_length'
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=LLaDASFTCollator(),
    )
    trainer.train()
'''
from transformers import Trainer

from experiments.finetune.diffusion.loss import sft_loss


class DiffusionModelTrainer(Trainer):
    def __init__(self, *args, eps=1e-3, **kwargs):
        super().__init__(*args, **kwargs)
        self.eps = eps

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = sft_loss(model, inputs['input_ids'], inputs['prompt_lengths'], eps=self.eps)
        return (loss, None) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        import torch
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss = self.compute_loss(model, inputs)
        return loss.detach(), None, None

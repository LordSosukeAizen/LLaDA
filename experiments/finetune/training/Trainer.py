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

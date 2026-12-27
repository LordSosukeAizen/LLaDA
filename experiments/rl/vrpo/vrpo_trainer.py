import torch
from typing import Optional, Union, Callable, override
import numpy as np
from transformers import Trainer
from transformers import PreTrainedModel, PreTrainedConfig, PreTrainedTokenizerBase, TrainerCallback
from peft import PeftConfig
from torch.utils.data import Dataset, IterableDataset
import torch.nn.functional as F
from trl.extras.profiling import profiling_decorator
from torch.distributions import Categorical

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]
MASK_ID = 126336

def forward_process(input_ids, prompt_lengths: torch.Tensor=None, eps=1e-3):
    '''
    Forward corruption: sample t ~ U(0, 1) per sequence and mask each token with
    probability p = (1 - eps) * t + eps. If prompt_lengths is given, prompt tokens
    are never masked (SFT).

    Returns (noisy_input_ids, masked_indices, p_mask).
    '''
    batch_size, n_t, seq_len = input_ids.shape
    device = input_ids.device

    t = torch.rand((batch_size, n_t,), device=device)
    p_mask = ((1 - eps) * t + eps).unsqueeze(-1).expand(-1, -1, seq_len)

    masked_indices = torch.rand((batch_size, n_t, seq_len), device=device) < p_mask
    if prompt_lengths is not None:
        positions = torch.arange(seq_len, device=device)[None, None, :]
        masked_indices &= positions >= prompt_lengths[:, None, None]

    noisy_ids = torch.where(masked_indices, MASK_ID, input_ids)
    return noisy_ids, masked_indices, p_mask


class VRPOTrainer(Trainer):
    def __init__(self,
                 model: PreTrainedModel,
                 ref_model: PreTrainedModel,
                #  model_config: PreTrainedConfig,
                #  ref_model_config: Optional[PreTrainedConfig],
                 train_dataset: Optional[Union[Dataset, IterableDataset]],
                 eval_dataset: Optional[Union[Dataset, IterableDataset]],
                 processing_class: Optional[PreTrainedTokenizerBase],
                 callbacks: TrainerCallback,
                 peft_config: Optional[PeftConfig],
                 optimizers: tuple[Optional[torch.optim.Optimizer], \
                     Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
                 n_t: int = 2,
                 beta: float = 10,
                 estimation: str = "elbo"
    ):

        super().__init__(model=model,
                         train_dataset=train_dataset,
                         peft_config=peft_config,
                         eval_dataset=eval_dataset,
                         processing_class=processing_class,
                         callbacks=callbacks,
                         optimizers=optimizers
                         )

        if estimation == 'mean_field':
            self.n_t = 1
        else:
            self.n_t = n_t         
        self.beta = beta
        self.estimation = estimation
        self.ref_model = ref_model
        
    @profiling_decorator 
    @override
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        '''
        Loss computation
        '''

        chosen_answer_ids = inputs['chosen_answer_ids']
        rejected_answer_ids = inputs['rejected_answer_ids']
        prompt_lengths = inputs['prompt_lengths']
        
        if self.estimation == "elbo":
            chosen_ids = chosen_answer_ids.unsqueeze(1).repeat(1, self.n_t, 1)
            chosen = \
                forward_process(chosen_ids, prompt_lengths, eps=1e-3)

            rejected_ids = rejected_answer_ids.unsqueeze(1).repeat(1, self.n_t, 1)
            rejected = \
                forward_process(rejected_ids, prompt_lengths, eps=1e-3) 
                  
            curr_elbo_w = self._elbo_est(model, chosen_ids, *chosen, prompt_lengths)
            curr_elbo_l = self._elbo_est(model, rejected_ids, *rejected, prompt_lengths)

            with torch.no_grad():
                ref_elbo_w = self._elbo_est(self.ref_model, chosen_ids, *chosen, prompt_lengths)
                ref_elbo_l = self._elbo_est(self.ref_model, rejected_ids, *rejected, prompt_lengths)
            
        elif self.estimation == "mean_field":
            curr_elbo_w = self._mean_field_est(model, chosen_answer_ids, prompt_lengths)
            curr_elbo_l = self._mean_field_est(model, rejected_answer_ids, prompt_lengths)

            with torch.no_grad():
                ref_elbo_w = self._mean_field_est(self.ref_model, chosen_answer_ids, prompt_lengths)
                ref_elbo_l = self._mean_field_est(self.ref_model, rejected_answer_ids, prompt_lengths)

        chosen_rewards = (curr_elbo_w - ref_elbo_w).detach()
        rejected_rewards = (curr_elbo_l - ref_elbo_l).detach()
        
        print(f"chosen_rewards={chosen_rewards}, rejected_rewards={rejected_rewards}\n")

        margin = (curr_elbo_w - ref_elbo_w) - (curr_elbo_l - ref_elbo_l)
        loss = -F.logsigmoid(self.beta * margin).mean()
        return loss, margin if return_outputs else loss

    def _elbo_est(self, model, input_ids, noisy_ids, masked_indices, p_mask, prompt_lengths: torch.Tensor):
        '''
        Liklihood appoximation using ELBO
        '''
        batch_size, n_t, seq_len = noisy_ids.shape
        answer_lengths = (seq_len - prompt_lengths).unsqueeze(-1).clamp(min=1)

        flatten_noisy_ids = noisy_ids.view(batch_size * n_t, seq_len)
        flatten_logits = model(flatten_noisy_ids).logits

        logits = flatten_logits.view(batch_size, n_t, seq_len, -1)
        
        per_token_nll = torch.zeros((batch_size, n_t, seq_len), device=logits.device, dtype=torch.float32)
        per_token_nll[masked_indices] = F.cross_entropy(logits[masked_indices].float(), \
                                                        input_ids[masked_indices], \
                                                        reduction='none') 
        per_example_nll = torch.sum(per_token_nll / p_mask, dim=-1)
        assert per_example_nll.shape == (batch_size, n_t,)
        
        log_prob = -torch.mean(per_example_nll / answer_lengths, dim=-1)
        
        assert log_prob.shape == (batch_size,)
        return log_prob 

    def _mean_field_est(self, model, input_ids: torch.Tensor, prompt_lengths: torch.Tensor):
        '''
        Likelihood approximation using Mean Field Approximation: mask every answer token,
        run a single forward pass and score each answer token from it. Deterministic, so
        policy and reference need no shared noise.
        '''
        batch_size, seq_len = input_ids.shape

        positions = torch.arange(seq_len, device=input_ids.device)[None, :]
        answer_mask = positions >= prompt_lengths[:, None]
        answer_lengths = answer_mask.sum(dim=-1).clamp(min=1)

        noisy_ids = input_ids.masked_fill(answer_mask, MASK_ID)
        logits = model(noisy_ids).logits

        per_token_nll = torch.zeros((batch_size, seq_len), device=logits.device, dtype=torch.float32)
        per_token_nll[answer_mask] = F.cross_entropy(logits[answer_mask].float(), \
                                                     input_ids[answer_mask], \
                                                     reduction='none')

        log_prob = -torch.sum(per_token_nll, dim=-1) / answer_lengths

        assert log_prob.shape == (batch_size,)
        return log_prob

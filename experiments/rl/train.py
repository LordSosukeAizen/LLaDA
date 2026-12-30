'''
VRPO alignment of LLaDA on GSM8K with LoRA.

Pipeline:
  1. Build preference pairs (+ve = GSM8K reference rationale, -ve = wrong answer sampled
     from a small ARM) for train / eval.
  2. Load the LLaDA policy and wrap it with LoRA; load a frozen LLaDA reference model.
  3. Train with VRPOTrainer (HF Trainer: LR schedule, grad accumulation, checkpoints, TensorBoard).

Run from code/LLaDA:
  python -m experiments.rl.train --max_train_examples 2000 --n_t 4
'''
import argparse
import gc
import os

# Reduce fragmentation when an 8B model nearly fills the GPU (must be set before CUDA init).
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
from transformers import AutoTokenizer, TrainingArguments

from experiments.finetune.models.load_model import load_llada, load_llada_for_training
from experiments.finetune.models.load_peft_model import load_lora_model
from experiments.rl.data.dataset import ARM_MODEL_NAME, GSM8KAlignmentDataset
from experiments.rl.data.data_collator import LLaDAAlignmentCollator
from experiments.rl.vrpo.vrpo_trainer import VRPOTrainer


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='VRPO alignment of LLaDA with LoRA')

    # models
    p.add_argument('--model_name', default='GSAI-ML/LLaDA-8B-Instruct')
    p.add_argument('--ref_model_name', default=None, help='defaults to --model_name')
    p.add_argument('--ref_mode', choices=['shared', 'separate'], default='shared',
                   help="shared: reference = policy with LoRA disabled (one 8B model, ~16 GB); "
                        "separate: load a second frozen copy (~32 GB, needs a 40 GB+ GPU)")
    p.add_argument('--arm_model_name', default=ARM_MODEL_NAME, help='small ARM used to sample negatives')

    # data
    p.add_argument('--dataset_name', default='openai/gsm8k')
    p.add_argument('--max_length', type=int, default=512)
    p.add_argument('--max_train_examples', type=int, default=1000)
    p.add_argument('--max_eval_examples', type=int, default=100, help='0 disables evaluation')
    p.add_argument('--gen_batch_size', type=int, default=16, help='ARM generation batch size')

    # LoRA
    p.add_argument('--lora_r', type=int, default=16)
    p.add_argument('--lora_alpha', type=int, default=32)
    p.add_argument('--lora_dropout', type=float, default=0.05)

    # VRPO
    p.add_argument('--estimation', choices=['elbo', 'mean_field'], default='elbo')
    p.add_argument('--n_t', type=int, default=2, help='timesteps per sequence for the ELBO estimate')
    p.add_argument('--beta', type=float, default=10.0)

    # optimisation
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--warmup_steps', type=int, default=20)
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--grad_accum_steps', type=int, default=8)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no_gradient_checkpointing', action='store_true',
                   help='disable activation checkpointing (faster, much more memory)')

    # bookkeeping
    p.add_argument('--tag', default='llada-vrpo-lora')
    p.add_argument('--checkpoint_dir', default='checkpoints')
    p.add_argument('--logging_steps', type=int, default=10)
    p.add_argument('--save_total_limit', type=int, default=2)
    p.add_argument('--resume', action='store_true', help='resume from the last checkpoint in the run dir')
    return p.parse_args(argv)


def build_datasets(args, tokenizer):
    '''Preference pairs for train / eval. The ARM is loaded once and shared by both splits.'''
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    arm_model, arm_tokenizer = GSM8KAlignmentDataset._load_arm(args.arm_model_name, device)

    def make(split, max_examples):
        return GSM8KAlignmentDataset(dataset_name=args.dataset_name, _model=None, split=split,
                                     tokenizer=tokenizer, max_length=args.max_length,
                                     batch_size=args.gen_batch_size, max_examples=max_examples,
                                     use='arm', arm_model=arm_model, arm_tokenizer=arm_tokenizer)

    train_dataset = make('train', args.max_train_examples)
    eval_dataset = make('test', args.max_eval_examples) if args.max_eval_examples > 0 else None

    # The ARM is only needed for data generation: free it before loading the 8B models.
    del arm_model, arm_tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"train pairs={len(train_dataset)} | eval pairs={len(eval_dataset) if eval_dataset else 0}")
    return train_dataset, eval_dataset


class AdapterDisabledReference:
    '''
    Reference policy for ref_mode='shared': calls the LoRA policy with its adapter switched off,
    which is exactly the frozen base model. Called like a model (ref(noisy_ids).logits), so the
    trainer can use it as ref_model unchanged, and no second 8B copy is loaded.
    '''

    def __init__(self, peft_model):
        self.peft_model = peft_model

    def __call__(self, *args, **kwargs):
        with torch.no_grad(), self.peft_model.disable_adapter():
            return self.peft_model(*args, **kwargs)


def build_models(args, device):
    '''
    LoRA-wrapped trainable policy, and the reference model:
      ref_mode='shared'   -> AdapterDisabledReference: the policy with its LoRA adapter disabled
                             (identical to the base model, so only one 8B model is in memory).
      ref_mode='separate' -> a second frozen copy on the Trainer's device.
    '''
    policy, _ = load_llada_for_training(args.model_name)   # returns (model, tokenizer)
    if not args.no_gradient_checkpointing:
        # LLaDA's own activation checkpointing (it does not implement HF gradient_checkpointing_enable).
        policy.model.set_activation_checkpointing('whole_layer')
    policy = load_lora_model(policy, r=args.lora_r, lora_alpha=args.lora_alpha,
                             lora_dropout=args.lora_dropout)

    if args.ref_mode == 'shared':
        if args.ref_model_name not in (None, args.model_name):
            raise ValueError("--ref_mode shared uses the policy's base model; "
                             "use --ref_mode separate for a different reference model")
        return policy, AdapterDisabledReference(policy)

    # The Trainer moves only the policy, so the reference goes to the training device here.
    ref_model, _ = load_llada(args.ref_model_name or args.model_name, device=device)
    ref_model.eval()
    ref_model.requires_grad_(False)
    return policy, ref_model


def build_training_args(args, has_eval):
    use_bf16 = torch.cuda.is_available()
    return TrainingArguments(
        output_dir=os.path.join(args.checkpoint_dir, args.tag),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.lr,
        lr_scheduler_type='cosine',
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        max_grad_norm=args.grad_clip,
        bf16=use_bf16,
        logging_steps=args.logging_steps,
        eval_strategy='epoch' if has_eval else 'no',
        save_strategy='epoch',
        save_total_limit=args.save_total_limit,
        report_to=['tensorboard'],
        # Dataset items are nested dicts ('+ve', '-ve', ...) consumed by LLaDAAlignmentCollator;
        # the Trainer must not drop them for not matching model.forward's signature.
        remove_unused_columns=False,
        seed=args.seed,
    )


def main(argv=None):
    args = parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    train_dataset, eval_dataset = build_datasets(args, tokenizer)
    training_args = build_training_args(args, has_eval=eval_dataset is not None)
    policy, ref_model = build_models(args, device=training_args.device)

    trainer = VRPOTrainer(model=policy,
                          ref_model=ref_model,
                          args=training_args,
                          data_collator=LLaDAAlignmentCollator(max_length=args.max_length),
                          train_dataset=train_dataset,
                          eval_dataset=eval_dataset,
                          processing_class=tokenizer,
                          callbacks=None,
                          peft_config=None,          # LoRA is already applied above
                          n_t=args.n_t,
                          beta=args.beta,
                          estimation=args.estimation)

    trainer.train(resume_from_checkpoint=True if args.resume else None)

    final_dir = os.path.join(args.checkpoint_dir, args.tag, 'final')
    trainer.save_model(final_dir)                   # LoRA: saves the adapter only
    tokenizer.save_pretrained(final_dir)
    print(f"Adapter saved to {final_dir}")


if __name__ == '__main__':
    main()

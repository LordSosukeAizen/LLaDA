import argparse
import math
import os
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from experiments.common.utils import get_device
from experiments.finetune.data.collator import LLaDASFTCollator
from experiments.finetune.data.dataset import GSM8KMathDataset
from experiments.finetune.diffusion.loss import sft_loss
from experiments.finetune.models.load_model import load_llada_for_training
from experiments.finetune.models.load_peft_model import load_lora_model


def get_lr(step, lr, warmup_steps, total_steps, min_lr):
    '''Linear warmup, then cosine decay to min_lr.'''
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


@torch.no_grad()
def evaluate(model, dataloader, device, eps=1e-3, seed=0):
    '''Average SFT loss on a held-out set. The noise is seeded so evals are comparable.'''
    if dataloader is None:
        return None
    model.eval()
    rng_state = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)

    total, n = 0.0, 0
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        prompt_lengths = batch['prompt_lengths'].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type in ('cuda', 'cpu')):
            total += sft_loss(model, input_ids, prompt_lengths, eps=eps).item()
        n += 1

    torch.random.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    model.train()
    return total / max(1, n)


def save_checkpoint(path, model, optimizer, epoch, global_step, loss_history, eval_loss_history, best_val_loss):
    '''Weights via save_pretrained (LoRA: adapter only); optimizer/progress in training_state.pt.'''
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    torch.save({
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'global_step': global_step,
        'loss_history': loss_history,
        'eval_loss_history': eval_loss_history,
        'best_val_loss': best_val_loss,
    }, os.path.join(path, 'training_state.pt'))
    print(f"Checkpoint saved to {path}")


def load_training_state(path, optimizer, device):
    state_file = os.path.join(path, 'training_state.pt')
    if not os.path.exists(state_file):
        return 0, 0, [], [], float('inf')
    state = torch.load(state_file, map_location=device, weights_only=False)
    optimizer.load_state_dict(state['optimizer_state_dict'])
    return (state['epoch'] + 1, state['global_step'], state['loss_history'],
            state['eval_loss_history'], state['best_val_loss'])


def train(model, optimizer, train_dataloader, eval_dataloader=None,
          lr=1e-5, min_lr=1e-6, warmup_steps=50,
          epochs=2, eps=1e-3, grad_accum_steps=4, grad_clip=1.0,
          tag='llada-sft', checkpoint_dir='checkpoints', resume=False):

    device = get_device()
    model.to(device)
    model.train()
    use_autocast = device.type in ('cuda', 'cpu')  # model is already bf16; autocast keeps matmuls bf16

    writer = SummaryWriter(log_dir=tag)
    
    trainable = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = math.ceil(len(train_dataloader) / grad_accum_steps)
    total_steps = steps_per_epoch * epochs

    run_dir = os.path.join(checkpoint_dir, tag)
    last_dir, best_dir = os.path.join(run_dir, 'last'), os.path.join(run_dir, 'best')

    start_epoch, global_step, loss_history, eval_loss_history, best_val_loss = 0, 0, [], [], float('inf')
    if resume:
        start_epoch, global_step, loss_history, eval_loss_history, best_val_loss = \
            load_training_state(last_dir, optimizer, device)
        print(f"Resuming training from start_epoch={start_epoch} | global_step={global_step}")
        
    for _epoch_train_loss in loss_history:
        writer.add_scalar('Loss/train', _epoch_train_loss)
    for _epoch_eval_loss in eval_loss_history:
        writer.add_scalar('Loss/val', _epoch_eval_loss)

    t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        epoch_loss, n_batches = 0.0, 0
        accum_loss = 0.0
        grad_norm = torch.tensor(0.0)
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_dataloader):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            prompt_lengths = batch['prompt_lengths'].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                loss = sft_loss(model, input_ids, prompt_lengths, eps=eps)

            (loss / grad_accum_steps).backward()
            accum_loss += loss.item() / grad_accum_steps
            epoch_loss += loss.item()
            n_batches += 1

            is_last_batch = (batch_idx + 1) == len(train_dataloader)
            if (batch_idx + 1) % grad_accum_steps != 0 and not is_last_batch:
                continue

            for group in optimizer.param_groups:
                group['lr'] = get_lr(global_step, lr, warmup_steps, total_steps, min_lr)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % 10 == 0:
                print(f"epoch={epoch} step={global_step}/{total_steps} loss={accum_loss:.4f} "
                      f"lr={optimizer.param_groups[0]['lr']:.2e} grad_norm={grad_norm.item():.3f} "
                      f"elapsed={time.perf_counter() - t0:.0f}s")
            accum_loss = 0.0

        epoch_loss /= max(1, n_batches)
        val_loss = evaluate(model, eval_dataloader, device, eps=eps)
        loss_history.append(epoch_loss)
        eval_loss_history.append(val_loss)
        
        writer.add_scalar('Loss/train', epoch_loss)
        writer.add_scalar('Loss/val', val_loss)

        print(f"epoch={epoch} | train_loss={epoch_loss:.4f} | eval_loss={val_loss} | "
              f"best_eval_loss={best_val_loss} | global_step={global_step}")

        if val_loss is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(best_dir, model, optimizer, epoch, global_step,
                            loss_history, eval_loss_history, best_val_loss)
        save_checkpoint(last_dir, model, optimizer, epoch, global_step,
                        loss_history, eval_loss_history, best_val_loss)
    
    writer.close()
    return global_step


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='GSAI-ML/LLaDA-8B-Instruct')
    p.add_argument('--lora', action='store_true', help='train LoRA adapters instead of the full model')
    p.add_argument('--max_length', type=int, default=512)
    p.add_argument('--max_examples', type=int, default=None)
    p.add_argument('--max_eval_examples', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--grad_accum_steps', type=int, default=8)
    p.add_argument('--lr', type=float, default=None, help='default: 1e-4 for LoRA, 1e-5 for full FT')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--warmup_steps', type=int, default=50)
    p.add_argument('--tag', default='llada-gsm8k-sft')
    p.add_argument('--checkpoint_dir', default='checkpoints')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    device = get_device()
    resume_dir = os.path.join(args.checkpoint_dir, args.tag, 'last')
    can_resume = args.resume and os.path.isdir(resume_dir)

    # Full FT resumes from the saved weights; LoRA loads the base model and then the adapter.
    weights = resume_dir if (can_resume and not args.lora) else args.model
    model, tokenizer = load_llada_for_training(weights, device=device, tokenizer_name_or_path=args.model)

    if args.lora:
        if can_resume:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
        else:
            model = load_lora_model(model)

    lr = args.lr if args.lr is not None else (1e-4 if args.lora else 1e-5)
    optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                                  lr=lr, weight_decay=0.1, betas=(0.9, 0.95))

    collator = LLaDASFTCollator(max_length=args.max_length)
    train_ds = GSM8KMathDataset('openai/gsm8k', 'train', tokenizer,
                                max_length=args.max_length, max_examples=args.max_examples)
    eval_ds = GSM8KMathDataset('openai/gsm8k', 'test', tokenizer,
                               max_length=args.max_length, max_examples=args.max_eval_examples)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    eval_dl = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    train(model, optimizer, train_dl, eval_dl,
          lr=lr, min_lr=lr / 10, warmup_steps=args.warmup_steps,
          epochs=args.epochs, grad_accum_steps=args.grad_accum_steps,
          tag=args.tag, checkpoint_dir=args.checkpoint_dir, resume=args.resume)


if __name__ == '__main__':
    main()

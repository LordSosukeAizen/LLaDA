from peft import LoraConfig, get_peft_model

# Attention projections in LLaDA's modeling code. Avoid plain "ff_out": the
# output head (transformer.ff_out) shares that name.
LLADA_LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'attn_out']


def load_lora_model(model, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=None):
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules or LLADA_LORA_TARGETS,
    )
    lora_model = get_peft_model(model, lora_config)
    lora_model.print_trainable_parameters()
    return lora_model

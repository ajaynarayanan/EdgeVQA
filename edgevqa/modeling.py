import torch
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

def load_model_and_processor(model_id: str, load_in_4bit: bool = True, bf16: bool = True):
    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=bnb_config,
    )
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor

def build_lora(
    r: int = 16, alpha: int = 32, dropout: float = 0.05,
    target_modules = ("q_proj", "v_proj",)  # keep minimal; expand if you want more capacity
):
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )

def attach_lora(model, peft_config: LoraConfig):
    peft_model = get_peft_model(model, peft_config)
    peft_model.print_trainable_parameters()
    return peft_model

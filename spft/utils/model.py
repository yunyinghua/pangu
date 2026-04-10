from spft.train.args import DataTrainingArguments, ModelArguments, TrainingArguments
from peft import LoraConfig, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from .io import rank0_print

def create_model_and_tokenizer_fullft(model_args: ModelArguments, data_args: DataTrainingArguments, training_args: TrainingArguments):
    """
    Full-parameter (or only-linear) fine-tune: load base model/tokenizer without PEFT injection.
    """
    trust_remote_code = model_args.trust_remote_code
    if trust_remote_code is None and model_args.model_name_or_path:
        trust_remote_code = "pangu" in model_args.model_name_or_path.lower()
    if trust_remote_code:
        rank0_print(f"[INFO] Enabling trust_remote_code for {model_args.model_name_or_path}")

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        trust_remote_code=trust_remote_code,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=data_args.model_max_length,
        padding_side="left",
        use_fast=False,
        trust_remote_code=trust_remote_code,
    )
    if len(tokenizer) > 32000:
        print("Using LLaMA 3 tokenizer")
        tokenizer.pad_token = "<|reserved_special_token_0|>"
        tokenizer.pad_token_id = 128002
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if model_args.chat_template_format != "none":
        rank0_print(f"Using custom chat template format: {model_args.chat_template_format}")
        tokenizer.chat_template = model_args.chat_template_format
    return model, tokenizer

def unsloth_initialize(model_args: ModelArguments, data_args: DataTrainingArguments, training_args: TrainingArguments):
    from unsloth import FastLanguageModel
    
    model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = model_args.model_name_or_path,
            dtype = torch.bfloat16,
            max_seq_length = data_args.model_max_length,
            load_in_4bit=False,
    )
    
    if len(tokenizer) > 32000: #* Llama3
        print("Using LLaMA 3 tokenizer")
        tokenizer.pad_token = "<|reserved_special_token_0|>"
        tokenizer.pad_token_id = 128002
    
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        
    if model_args.chat_template_format != "none":
        rank0_print(f"Using custom chat template format: {model_args.chat_template_format}")
        tokenizer.chat_template = model_args.chat_template_format

    if training_args.peft is not None:
        model = FastLanguageModel.get_peft_model(
            model,
            r=training_args.lora_r,
            target_modules=training_args.lora_target_modules.split(","), #* Match Default Settings
            lora_alpha=training_args.lora_alpha,
            lora_dropout=training_args.lora_dropout,
            bias = "none",
            use_rslora = False,  # We support rank stabilized LoRA
            loftq_config = None, # And LoftQ
            use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        )
    
    return model, tokenizer
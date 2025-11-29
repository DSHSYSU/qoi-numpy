"""Training script for the Context Cascade Compression (C3) autoencoder.

This script follows the methodology from the C3 technical report (arXiv:2511.15244)
by training a cascaded encoder/decoder pair of causal language models:

- The encoder is a small LLM augmented with N learnable context-query tokens.
  The final hidden states of these query tokens form the fixed-length latent context.
- The decoder is a larger LLM that conditions on the latent context and a prompt
  ("repeat the text: ") to reconstruct the original input text auto-regressively.

Usage example (single GPU):

python train_c3.py \
  --train_path /path/to/train.txt \
  --eval_path /path/to/val.txt \
  --encoder_model Qwen/Qwen2.5-1.5B \
  --decoder_model Qwen/Qwen2.5-3B \
  --num_query_tokens 64 \
  --max_text_length 1024 \
  --batch_size 2 \
  --gradient_accumulation 16 \
  --learning_rate 1e-5 \
  --warmup_steps 100 \
  --max_steps 40000 \
  --save_dir ./c3_ckpt

The script intentionally keeps the data pipeline simple to reflect the paper's
"minimal data engineering" claim. It loads raw text files via `datasets`, streams
batches through the encoder/decoder, and optimizes the reconstruction loss.
"""

import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
    get_cosine_schedule_with_warmup,
)


@dataclass
class TrainingConfig:
    train_path: str
    eval_path: Optional[str]
    encoder_model: str
    decoder_model: str
    num_query_tokens: int
    prompt: str
    max_text_length: int
    batch_size: int
    gradient_accumulation: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    max_steps: int
    eval_steps: int
    log_steps: int
    save_dir: str
    dtype: str
    num_workers: int
    device: str


class ContextCompressor(nn.Module):
    """Encoder LLM with learnable context-query tokens.

    The encoder treats the trainable query vectors as additional tokens appended to
    the input sequence. After a forward pass, the final-layer hidden states at the
    query positions become the latent context passed to the decoder.
    """

    def __init__(self, model_name: str, num_query_tokens: int, torch_dtype: torch.dtype):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        hidden_size = self.model.config.hidden_size
        self.context_query = nn.Parameter(torch.randn(num_query_tokens, hidden_size))
        self.num_query_tokens = num_query_tokens

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size = input_ids.size(0)
        device = input_ids.device
        input_embeddings = self.model.get_input_embeddings()(input_ids)
        query_embeddings = self.context_query.unsqueeze(0).expand(batch_size, -1, -1)
        combined_embeddings = torch.cat([input_embeddings, query_embeddings], dim=1)
        query_mask = torch.ones(batch_size, self.num_query_tokens, device=device, dtype=attention_mask.dtype)
        combined_mask = torch.cat([attention_mask, query_mask], dim=1)
        outputs = self.model(
            inputs_embeds=combined_embeddings,
            attention_mask=combined_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states[-1]
        latent = hidden_states[:, -self.num_query_tokens :, :]
        return latent


class C3Autoencoder(nn.Module):
    """Full C3 autoencoder that ties the encoder and decoder for training."""

    def __init__(
        self,
        encoder_model: str,
        decoder_model: str,
        num_query_tokens: int,
        prompt: str,
        torch_dtype: torch.dtype,
    ):
        super().__init__()
        self.encoder = ContextCompressor(encoder_model, num_query_tokens, torch_dtype=torch_dtype)
        self.decoder = AutoModelForCausalLM.from_pretrained(decoder_model, torch_dtype=torch_dtype)
        self.latent_projector = nn.Linear(
            self.encoder.model.config.hidden_size,
            self.decoder.config.hidden_size,
        )
        self.prompt = prompt
        self._prompt_ids: Optional[torch.Tensor] = None

    def _get_prompt_ids(self, tokenizer: PreTrainedTokenizer, device: torch.device) -> torch.Tensor:
        if self._prompt_ids is None:
            prompt_tokens = tokenizer(
                self.prompt,
                add_special_tokens=False,
                return_tensors="pt",
            )
            self._prompt_ids = prompt_tokens.input_ids[0]
        return self._prompt_ids.to(device)

    def forward(
        self,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
        tokenizer: PreTrainedTokenizer,
    ) -> torch.Tensor:
        device = text_input_ids.device
        batch_size = text_input_ids.size(0)
        latent = self.encoder(text_input_ids, text_attention_mask)
        latent_embeds = self.latent_projector(latent)
        prompt_ids = self._get_prompt_ids(tokenizer, device)
        prompt_ids = prompt_ids.unsqueeze(0).expand(batch_size, -1)
        decoder_embeddings = self.decoder.get_input_embeddings()
        prompt_embeds = decoder_embeddings(prompt_ids)
        text_embeds = decoder_embeddings(text_input_ids)
        decoder_inputs = torch.cat([latent_embeds, prompt_embeds, text_embeds], dim=1)
        prefix_mask = torch.ones(
            batch_size,
            latent_embeds.size(1) + prompt_embeds.size(1),
            device=device,
            dtype=text_attention_mask.dtype,
        )
        decoder_attention = torch.cat([prefix_mask, text_attention_mask], dim=1)
        ignore_prefix = torch.full(
            (batch_size, latent_embeds.size(1) + prompt_embeds.size(1)),
            -100,
            device=device,
            dtype=text_input_ids.dtype,
        )
        decoder_labels = torch.cat([ignore_prefix, text_input_ids], dim=1)
        outputs = self.decoder(
            inputs_embeds=decoder_inputs,
            attention_mask=decoder_attention,
            labels=decoder_labels,
            use_cache=False,
        )
        return outputs.loss

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.encoder.context_query.data, os.path.join(output_dir, "context_query.pt"))
        torch.save(self.latent_projector.state_dict(), os.path.join(output_dir, "latent_projector.pt"))
        self.encoder.model.save_pretrained(os.path.join(output_dir, "encoder"))
        self.decoder.save_pretrained(os.path.join(output_dir, "decoder"))


def tokenize_function(example: Dict[str, str], tokenizer: PreTrainedTokenizer, max_length: int) -> Dict[str, List[int]]:
    tokens = tokenizer(
        example["text"],
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
    )
    return tokens


def collate_batch(features: List[Dict[str, List[int]]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(len(f["input_ids"]) for f in features)
    input_ids = []
    attention_masks = []
    for feat in features:
        padding = [pad_token_id] * (max_len - len(feat["input_ids"]))
        input_ids.append(feat["input_ids"] + padding)
        attention_masks.append(feat["attention_mask"] + [0] * len(padding))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
    }


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train the C3 encoder/decoder pair.")
    parser.add_argument("--train_path", required=True, help="Path to a newline-delimited training text file.")
    parser.add_argument("--eval_path", default=None, help="Optional path to a validation text file.")
    parser.add_argument("--encoder_model", required=True, help="Name or path of the encoder LLM (small model).")
    parser.add_argument("--decoder_model", required=True, help="Name or path of the decoder LLM (large model).")
    parser.add_argument("--num_query_tokens", type=int, default=32, help="Number of latent tokens produced by the encoder.")
    parser.add_argument("--prompt", default="repeat the text: ", help="Prompt given to the decoder.")
    parser.add_argument("--max_text_length", type=int, default=1024, help="Maximum text length for training.")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-device batch size.")
    parser.add_argument("--gradient_accumulation", type=int, default=1, help="Number of accumulation steps.")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Peak learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for AdamW.")
    parser.add_argument("--warmup_steps", type=int, default=100, help="Linear warmup steps.")
    parser.add_argument("--max_steps", type=int, default=1000, help="Total optimization steps.")
    parser.add_argument("--eval_steps", type=int, default=1000, help="Validation interval.")
    parser.add_argument("--log_steps", type=int, default=50, help="Logging interval.")
    parser.add_argument("--save_dir", default="./c3_ckpt", help="Directory to store checkpoints.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"], help="Computation dtype.")
    parser.add_argument("--num_workers", type=int, default=2, help="Data loader workers.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device.")
    args = parser.parse_args()
    return TrainingConfig(
        train_path=args.train_path,
        eval_path=args.eval_path,
        encoder_model=args.encoder_model,
        decoder_model=args.decoder_model,
        num_query_tokens=args.num_query_tokens,
        prompt=args.prompt,
        max_text_length=args.max_text_length,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        log_steps=args.log_steps,
        save_dir=args.save_dir,
        dtype=args.dtype,
        num_workers=args.num_workers,
        device=args.device,
    )


def load_text_dataset(path: str, split: str = "train"):
    if path is None:
        return None
    return load_dataset(
        "text",
        data_files={split: path},
        split=split,
    )


def main() -> None:
    config = parse_args()
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[config.dtype]
    tokenizer = AutoTokenizer.from_pretrained(config.decoder_model, use_fast=False)
    pad_token_id = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token_id is None else tokenizer.pad_token
    train_ds = load_text_dataset(config.train_path, split="train")
    val_ds = load_text_dataset(config.eval_path, split="validation")
    train_ds = train_ds.map(
        lambda ex: tokenize_function(ex, tokenizer, config.max_text_length),
        remove_columns=train_ds.column_names,
    )
    if val_ds is not None:
        val_ds = val_ds.map(
            lambda ex: tokenize_function(ex, tokenizer, config.max_text_length),
            remove_columns=val_ds.column_names,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=lambda batch: collate_batch(batch, pad_token_id),
    )
    eval_loader = None
    if val_ds is not None:
        eval_loader = DataLoader(
            val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=lambda batch: collate_batch(batch, pad_token_id),
        )
    model = C3Autoencoder(
        encoder_model=config.encoder_model,
        decoder_model=config.decoder_model,
        num_query_tokens=config.num_query_tokens,
        prompt=config.prompt,
        torch_dtype=torch_dtype,
    )
    device = torch.device(config.device)
    model.to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=config.max_steps,
    )
    global_step = 0
    model.train()
    while global_step < config.max_steps:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            loss = model(input_ids, attention_mask, tokenizer)
            loss = loss / config.gradient_accumulation
            loss.backward()
            if (global_step + 1) % config.gradient_accumulation == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if (global_step + 1) % config.log_steps == 0:
                lr = scheduler.get_last_lr()[0]
                print(f"step {global_step + 1}: loss={loss.item() * config.gradient_accumulation:.4f}, lr={lr:.2e}")
            if eval_loader is not None and (global_step + 1) % config.eval_steps == 0:
                evaluate(model, eval_loader, tokenizer, device)
                model.train()
            global_step += 1
            if global_step >= config.max_steps:
                break
    model.save(config.save_dir)


def evaluate(
    model: C3Autoencoder,
    dataloader: DataLoader,
    tokenizer: PreTrainedTokenizer,
    device: torch.device,
) -> None:
    model.eval()
    losses: List[float] = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            loss = model(input_ids, attention_mask, tokenizer)
            losses.append(loss.item())
    mean_loss = sum(losses) / max(len(losses), 1)
    ppl = math.exp(mean_loss)
    print(f"[eval] loss={mean_loss:.4f}, ppl={ppl:.2f}")


if __name__ == "__main__":
    main()

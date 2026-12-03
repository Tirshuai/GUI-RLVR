"""Hands-on minimal PyTorch GRPO lab for Qwen2.5-VL GUI Grounding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from PIL import Image

from gui_rlvr.coords import IMAGE_FACTOR, MIN_PIXELS, scale_bbox, smart_resize
from gui_rlvr.data_prep import DEFAULT_GUI_MAX_PIXELS
from gui_rlvr.rewards import RewardMode, compute_scores


def build_completion_mask(comp_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:

    g, t_comp = comp_ids.shape
    eos_idx = torch.full((g,), t_comp, dtype=torch.long, device=comp_ids.device) 
    is_eos = comp_ids == eos_token_id 
    has_eos = is_eos.any(dim=1) 
    eos_idx[has_eos] = is_eos[has_eos].int().argmax(dim=1) 
    positions = torch.arange(t_comp, device=comp_ids.device).unsqueeze(0) 
    return (positions <= eos_idx.unsqueeze(1)).float() 


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    ave = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - ave) / (std + eps)


def compute_token_logps_and_entropy(
    logits: torch.Tensor,
    comp_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:

    start = 0 if logits.shape[1] == comp_ids.shape[1] + 1 else prompt_len - 1
    comp_logits = logits[:, start : start + comp_ids.shape[1], :]
    log_probs = F.log_softmax(comp_logits.float(), dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=comp_ids.unsqueeze(-1)).squeeze(-1)
    
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)

    return token_logps, entropy

def compute_grpo_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:

    ratio = torch.exp(new_logps - old_logps)
    adv = advantages.unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    
    pg_loss = -torch.min(surr1, surr2)

    log_ratio = ref_logps - new_logps
    kl = torch.exp(log_ratio) - log_ratio - 1.0

    per_token_loss = pg_loss + kl_coef * kl
    denom = completion_mask.sum().clamp(min=1.0)
    loss = (per_token_loss * completion_mask).sum() / denom
    mean_kl = (kl * completion_mask).sum() / denom

    return loss, mean_kl

def run_math_checks() -> None:
    print("Running GRPO math & shape self-checks...")
    eos_id = 2
    comp_ids = torch.tensor([[10, 11, eos_id, eos_id], [12, eos_id, 13, eos_id]])
    mask = build_completion_mask(comp_ids, eos_token_id=eos_id)
    expected_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    assert torch.equal(mask, expected_mask), f"Mask mismatch: {mask} vs {expected_mask}"

    rewards = torch.tensor([0.2, 1.0, 0.2, 1.0])
    adv = compute_group_advantages(rewards)
    assert adv.shape == (4,)
    assert torch.allclose(adv.mean(), torch.tensor(0.0), atol=1e-5)
    assert adv[1] > 0 and adv[0] < 0

    zero_adv = compute_group_advantages(torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(zero_adv, torch.zeros(3), atol=1e-5)

    g, prompt_len, t_comp, vocab = 2, 5, 4, 16
    logits = torch.randn(g, prompt_len + t_comp, vocab, requires_grad=True)
    logps, ent = compute_token_logps_and_entropy(logits, comp_ids, prompt_len=prompt_len)
    assert logps.shape == (g, t_comp) and ent.shape == (g, t_comp)
    assert (ent >= 0).all(), "Entropy must be non-negative"

    # When new == old == ref, KL must be 0 and gradient wrt logps must be valid.
    loss, mean_kl = compute_grpo_loss(
        logps,
        logps.detach(),
        logps.detach(),
        torch.tensor([1.0, -1.0]),
        mask,
    )
    assert torch.allclose(mean_kl, torch.tensor(0.0), atol=1e-6)
    loss.backward()
    assert logits.grad is not None and logits.grad[:, : prompt_len - 1].abs().sum() == 0
    print("ALL 4 TODO BLOCKS PASSED MATH & GRADIENT CHECKS!")


def _align_gt_to_max_pixels(
    img_path: str | Path,
    gt: dict[str, Any],
    max_pixels: int,
) -> dict[str, Any]:
    """Rescale ground-truth bbox if runtime ``max_pixels`` differs from preprocessed size."""
    with Image.open(img_path) as img:
        orig_w, orig_h = img.size
    target_h, target_w = smart_resize(
        height=orig_h,
        width=orig_w,
        factor=IMAGE_FACTOR,
        min_pixels=MIN_PIXELS,
        max_pixels=max_pixels,
    )
    src_size = tuple(gt["image_size"])
    dst_size = (target_w, target_h)
    if src_size == dst_size:
        return gt
    return {
        **gt,
        "bbox": list(scale_bbox(gt["bbox"], src_size, dst_size, round_output=True)),
        "image_size": [target_w, target_h],
    }


def build_qwen_vl_group_inputs(
    processor: Any,
    record: dict[str, Any],
    group_size: int,
    max_pixels: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:

    from qwen_vl_utils import process_vision_info

    raw_prompt = record["prompt"]
    img_path = record["images"][0]
    messages = [
        {"role": "system", "content": raw_prompt[0]["content"]},
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": img_path,
                    "min_pixels": MIN_PIXELS,
                    "max_pixels": max_pixels,
                },
                {"type": "text", "text": raw_prompt[1]["content"].replace("<image>\n", "")},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    batch = processor(
        text=[text] * group_size,
        images=(image_inputs * group_size) if image_inputs else None,
        videos=(video_inputs * group_size) if video_inputs else None,
        padding=True,
        return_tensors="pt",
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def train_grpo_mini(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"Loading 4-bit Qwen2.5-VL from {args.model_path} ...")
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=MIN_PIXELS,
        max_pixels=args.max_pixels,
    )
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id or eos_id
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
    )

    with args.train_jsonl.open("r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    reward_mode: RewardMode = args.reward_mode
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.max_steps + 1):
        rec = dataset[(step - 1) % len(dataset)]
        group_inputs = build_qwen_vl_group_inputs(
            processor,
            rec,
            group_size=args.group_size,
            max_pixels=args.max_pixels,
            device=model.device,
        )
        prompt_len = group_inputs["input_ids"].shape[1]

        # 1. Rollout G completions without gradients
        model.eval()
        with torch.no_grad():
            full_ids = model.generate(
                **group_inputs,
                max_new_tokens=args.max_completion_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            comp_ids = full_ids[:, prompt_len:]
            comp_mask = build_completion_mask(comp_ids, eos_token_id=eos_id)
            texts = processor.batch_decode(comp_ids, skip_special_tokens=True)

            # Score rollouts via our verified gui_rlvr.rewards module
            gt = _align_gt_to_max_pixels(rec["images"][0], rec["ground_truth"], args.max_pixels)
            scores = compute_scores(texts, [gt] * args.group_size, reward_mode=reward_mode)
            rewards = torch.tensor(scores, dtype=torch.float32, device=model.device)
            advantages = compute_group_advantages(rewards)

            # Skip zero-variance groups (all rollouts got identical reward -> zero gradient)
            if rewards.std(unbiased=False) < 1e-6:
                print(
                    f"[step {step}/{args.max_steps}] zero-variance group "
                    f"(reward={rewards.mean().item():.3f}), skipping update."
                )
                continue

            # Build full attention mask (and extend prompt-length type tensors for generated text tokens)
            full_attn = torch.cat([group_inputs["attention_mask"], comp_mask.long()], dim=1)
            fwd_kwargs: dict[str, Any] = {}
            for k, v in group_inputs.items():
                if k in ("input_ids", "attention_mask"):
                    continue
                if k in ("mm_token_type_ids", "token_type_ids") and isinstance(v, torch.Tensor):
                    pad_types = torch.zeros(
                        (v.shape[0], comp_ids.shape[1]), dtype=v.dtype, device=v.device
                    )
                    fwd_kwargs[k] = torch.cat([v, pad_types], dim=1)
                else:
                    fwd_kwargs[k] = v

            # Only compute logits for the completion tokens (+1 preceding prompt token) to save ~20x VRAM.
            keep_tokens = comp_ids.shape[1] + 1

            # Old policy log-probs (before gradient update) & Reference log-probs (adapter off)
            old_logits = model(
                input_ids=full_ids,
                attention_mask=full_attn,
                use_cache=False,
                logits_to_keep=keep_tokens,
                **fwd_kwargs,
            ).logits
            old_logps, _ = compute_token_logps_and_entropy(old_logits, comp_ids, prompt_len)
            old_logps = old_logps.detach()
            del old_logits

            with model.disable_adapter():
                ref_logits = model(
                    input_ids=full_ids,
                    attention_mask=full_attn,
                    use_cache=False,
                    logits_to_keep=keep_tokens,
                    **fwd_kwargs,
                ).logits
                ref_logps, _ = compute_token_logps_and_entropy(ref_logits, comp_ids, prompt_len)
                ref_logps = ref_logps.detach()
                del ref_logits

        torch.cuda.empty_cache()

        # 2. Policy gradient update (in this single-step lab, 1 inner update per rollout batch)
        model.train()
        optimizer.zero_grad()
        new_logits = model(
            input_ids=full_ids,
            attention_mask=full_attn,
            use_cache=False,
            logits_to_keep=keep_tokens,
            **fwd_kwargs,
        ).logits
        new_logps, entropy = compute_token_logps_and_entropy(new_logits, comp_ids, prompt_len)
        del new_logits

        loss, mean_kl = compute_grpo_loss(
            new_logps,
            old_logps,
            ref_logps,
            advantages,
            comp_mask,
            clip_eps=args.clip_eps,
            kl_coef=args.kl_coef,
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()

        mean_ent = (entropy * comp_mask).sum() / comp_mask.sum().clamp(min=1.0)
        mean_len = comp_mask.sum(dim=1).mean()
        print(
            f"[step {step}/{args.max_steps}] loss={loss.item():.4f} "
            f"reward={rewards.mean().item():.3f} kl={mean_kl.item():.4f} "
            f"ent={mean_ent.item():.3f} len={mean_len.item():.1f} "
            f"gnorm={float(grad_norm):.3f} mem={torch.cuda.max_memory_allocated() / 1024**3:.2f}GB",
            flush=True,
        )
        del full_ids, full_attn, fwd_kwargs, group_inputs, old_logps, ref_logps, new_logps, entropy
        torch.cuda.empty_cache()

    model.save_pretrained(out_dir)
    print(f"Saved grpo_mini_lab LoRA adapter to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hands-on minimal GRPO lab for Qwen2.5-VL.")
    parser.add_argument("--check-math", action="store_true", help="Run fast tensor math checks on TODO(1..4).")
    parser.add_argument("--model-path", default="/mnt/d/Research/runtime/models/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/guir1_rl_train.jsonl"))
    parser.add_argument("--output-dir", default="outputs/grpo_mini_smoke")
    parser.add_argument("--reward-mode", choices=["binary", "distance_shaped"], default="distance_shaped")
    parser.add_argument("--max-pixels", type=int, default=602112)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-completion-tokens", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    args = parser.parse_args()

    if args.check_math:
        run_math_checks()
        return

    train_grpo_mini(args)


if __name__ == "__main__":
    main()

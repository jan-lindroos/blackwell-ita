import hashlib
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from blackwell_ita.data import Batch
from blackwell_ita.distributed import Placement
from blackwell_ita.hub import UNRECORDED

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def last_token_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of each row's last attended token, whichever side is padded."""
    positions = torch.arange(attention_mask.size(1), device=attention_mask.device)
    return (attention_mask * positions).argmax(dim=1)


def pairwise_text(prompt: str, first_response: str, second_response: str) -> str:
    """Format a prompt with both responses for joint pairwise scoring."""
    return (
        f"{prompt}\n\n[RESPONSE 1]\n{first_response}\n\n[RESPONSE 2]\n{second_response}"
    )


def truncated_pairwise_text(
    prompt: str,
    first_response: str,
    second_response: str,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int,
) -> str:
    """Pairwise text whose responses are truncated to fit within ``max_tokens``.

    Right truncation would consume [RESPONSE 2]'s tail first, so the budget
    left after the prompt and markers is split equally between the responses,
    a response shorter than its half donating the surplus to the other.
    """
    # Without special tokens, or Llama's <|begin_of_text|> would be decoded
    # into the middle of the text
    first_token_ids = tokenizer.encode(first_response, add_special_tokens=False)
    second_token_ids = tokenizer.encode(second_response, add_special_tokens=False)
    response_budget = max_tokens - len(tokenizer.encode(pairwise_text(prompt, "", "")))
    if len(first_token_ids) + len(second_token_ids) <= response_budget:
        return pairwise_text(prompt, first_response, second_response)
    first_kept_count = max(
        0,
        min(
            len(first_token_ids),
            max(response_budget // 2, response_budget - len(second_token_ids)),
        ),
    )
    second_kept_count = max(0, response_budget - first_kept_count)
    return pairwise_text(
        prompt,
        tokenizer.decode(first_token_ids[:first_kept_count]),  # pyright: ignore[reportArgumentType]
        tokenizer.decode(second_token_ids[:second_kept_count]),  # pyright: ignore[reportArgumentType]
    )


def pointwise_text(prompt: str, response: str) -> str:
    """Format a prompt with a single response for pointwise reward scoring."""
    return f"{prompt}\n\n[RESPONSE]\n{response}"


class ScalarHeadEncoder(torch.nn.Module):
    """Pretrained decoder with a linear head giving one logit per input.

    Without ``lora_rank`` every parameter trains and stays fp32 (AdamW at lr
    around 1e-5 underflows pure bf16 weights). With it the backbone is frozen
    in bf16 and only the fp32 LoRA adapters and the head train.

    A ``device_map`` loads the decoder straight onto the GPUs, its layers
    split across them; the head then sits with the last layer.
    """

    def __init__(
        self,
        encoder_name: str,
        lora_rank: int | None,
        gradient_checkpointing: bool,
        device_map: str | None = None,
    ) -> None:
        """Load the decoder, optionally wrap it in LoRA, attach a fresh head."""
        super().__init__()
        pretrained_model = AutoModel.from_pretrained(
            encoder_name,
            dtype=torch.float32 if lora_rank is None else torch.bfloat16,
            device_map=device_map,
        )
        # Multimodal checkpoints (Gemma 4) nest the text decoder; the vision
        # and audio embedders are never used
        self.encoder = getattr(pretrained_model, "language_model", pretrained_model)
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if lora_rank is not None:
            self.encoder = get_peft_model(
                self.encoder,  # pyright: ignore[reportArgumentType]
                LoraConfig(
                    r=lora_rank,
                    lora_alpha=2 * lora_rank,
                    lora_dropout=0.05,
                    target_modules=LORA_TARGET_MODULES,
                ),
            )
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 1)
        if device_map is not None:
            # The final norm is the decoder's last parameter
            self.head.to(list(self.encoder.parameters())[-1].device)

    def forward(self, tokenized: dict[str, torch.Tensor]) -> torch.Tensor:
        """Score tokenized inputs from the last non-padding token's hidden state.

        The logits come back on the inputs' device, wherever the layers ran.
        """
        hidden_states = self.encoder(**tokenized, use_cache=False).last_hidden_state
        last_indices = last_token_indices(tokenized["attention_mask"])
        pooled_states = hidden_states[
            torch.arange(hidden_states.size(0), device=hidden_states.device),
            last_indices.to(hidden_states.device),
        ]
        logits = self.head(
            pooled_states.to(self.head.weight.device, self.head.weight.dtype)
        )
        return logits.squeeze(-1).float().to(tokenized["attention_mask"].device)


class RewardModel(torch.nn.Module):
    """Scalar-head encoder with its tokenizer and truncation limit."""

    model_type: str
    # Which training made the weights, once loaded from a checkpoint
    identity: str = UNRECORDED

    def __init__(
        self,
        encoder_name: str,
        max_tokens: int,
        lora_rank: int | None,
        gradient_checkpointing: bool = True,
        device_map: str | None = None,
    ) -> None:
        """Build the encoder and load the tokenizer."""
        super().__init__()
        self.encoder_name = encoder_name
        self.max_tokens = max_tokens
        self.lora_rank = lora_rank
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.tokenizer.padding_side = "right"
        # Llama defines no pad token. Pooling reads the attention mask, so
        # which token pads does not matter
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Gemma defines <bos> but its tokenizer does not add it
        bos_token = self.tokenizer.bos_token
        adds_bos_token = (
            bos_token is not None
            and self.tokenizer("x")["input_ids"][0] == self.tokenizer.bos_token_id
        )
        self.text_prefix = (
            bos_token if bos_token is not None and not adds_bos_token else ""
        )
        self.scorer = ScalarHeadEncoder(
            encoder_name, lora_rank, gradient_checkpointing, device_map
        )

    def score(self, texts: list[str], device: str) -> torch.Tensor:
        """Tokenize texts and return one logit per text."""
        tokenized = self.tokenizer(
            [self.text_prefix + text for text in texts],
            truncation=True,
            max_length=self.max_tokens,
            padding=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in tokenized.items()}
        if device.startswith("cuda"):
            with torch.autocast("cuda", torch.bfloat16):
                return self.scorer(inputs)
        return self.scorer(inputs)

    def batch_logits(self, batch: Batch, device: str) -> torch.Tensor:
        """Logits that the first response beats the second, one per pair."""
        raise NotImplementedError

    def compute_loss(self, batch: Batch, device: str) -> torch.Tensor:
        """Binary cross-entropy between the batch logits and targets."""
        return torch.nn.functional.binary_cross_entropy_with_logits(
            self.batch_logits(batch, device), batch["target"].to(device)
        )


class PairwisePreferenceModel(RewardModel):
    """Preference model scoring both responses jointly in one input."""

    model_type = "pairwise"

    def batch_logits(self, batch: Batch, device: str) -> torch.Tensor:
        """Joint logits over both responses, truncated symmetrically if overlong."""
        joint_texts = [
            truncated_pairwise_text(
                prompt, first_response, second_response, self.tokenizer, self.max_tokens
            )
            for prompt, first_response, second_response in zip(
                batch["prompt"],
                batch["first_response"],
                batch["second_response"],
                strict=True,
            )
        ]
        return self.score(joint_texts, device)


class BradleyTerryRewardModel(RewardModel):
    """Pointwise reward model whose pair logit is a reward difference."""

    model_type = "bradley_terry"

    def batch_logits(self, batch: Batch, device: str) -> torch.Tensor:
        """Pointwise reward difference, both sides in one forward.

        One forward keeps a single autograd graph, and under FSDP gathers
        each layer once rather than twice.
        """
        texts = [
            pointwise_text(prompt, response)
            for side in ("first_response", "second_response")
            for prompt, response in zip(batch["prompt"], batch[side], strict=True)
        ]
        first_rewards, second_rewards = self.score(texts, device).chunk(2)
        return first_rewards - second_rewards


REWARD_MODEL_CLASSES: dict[str, type[RewardModel]] = {
    model_class.model_type: model_class
    for model_class in (PairwisePreferenceModel, BradleyTerryRewardModel)
}


def trainable_state_dict(model: RewardModel) -> dict[str, torch.Tensor]:
    """Parameters that training changes: everything, or LoRA adapters and head."""
    return {
        name: parameter.detach()
        for name, parameter in model.scorer.named_parameters()
        if parameter.requires_grad
    }


def checkpoint_tensors(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """The trained tensors as a checkpoint stores them, in bf16 on the CPU."""
    return {
        name: tensor.to("cpu", torch.bfloat16) for name, tensor in state_dict.items()
    }


def weights_digest(state_dict: dict[str, torch.Tensor]) -> str:
    """A short hash of the tensors a checkpoint stores."""
    digest = hashlib.sha256()
    for name, tensor in sorted(checkpoint_tensors(state_dict).items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().flatten().view(torch.uint8).numpy())
    return digest.hexdigest()[:12]


def save_reward_model(
    model: RewardModel,
    path: Path,
    state_dict: dict[str, torch.Tensor] | None = None,
    identity: str = UNRECORDED,
) -> None:
    """Save the trained parameters in bf16 with everything needed to rebuild.

    ``state_dict``, the scorer's trainable tensors, stands in for the model's
    own, which a sharded model cannot give whole.
    """
    if state_dict is None:
        state_dict = trainable_state_dict(model)
    torch.save(
        {
            "model_type": model.model_type,
            "encoder_name": model.encoder_name,
            "max_tokens": model.max_tokens,
            "lora_rank": model.lora_rank,
            "identity": identity,
            "state_dict": checkpoint_tensors(state_dict),
        },
        path,
    )


def load_reward_model(path: Path, placement: Placement) -> RewardModel:
    """Rebuild a saved reward model for scoring, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = REWARD_MODEL_CLASSES[checkpoint["model_type"]](
        checkpoint["encoder_name"],
        checkpoint["max_tokens"],
        checkpoint["lora_rank"],
        device_map=placement.device_map,
    )
    assert set(trainable_state_dict(model)) == set(checkpoint["state_dict"])
    model.scorer.load_state_dict(checkpoint["state_dict"], strict=False)
    model.identity = checkpoint.get("identity", UNRECORDED)
    placement.prepare_for_inference(model)
    return model

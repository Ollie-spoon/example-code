"""Byte-level entropy model — a Mamba-2 language model over raw UTF-8 bytes.

Excerpt from a larger private research codebase (isobyte). Not standalone-runnable:
`MambaModelScaffold`, `MambaConfig`, and `Mamba2Config` are wider-package types (a
generic Mamba-2 backbone wrapper and config dataclasses) not included here. `Mamba2`
itself is the public `mamba_ssm` package. Included to show how the per-byte loss this
model produces feeds `byte_patcher.py` in this folder: `output["loss"]` is exactly the
per-byte surprisal (in nats; divide by ln(2) for bits) that `segment_bytes` scores cut
points against.
"""

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from isobyte.modules.mamba import MambaModelScaffold
from isobyte.utils import MambaConfig
from mamba_ssm import Mamba2
from isobyte.utils import Mamba2Config


class EntropyModel(nn.Module):
    def __init__(self, config: MambaConfig, vocab_size: int = 257, label_smoothing: float = 0.0):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.label_smoothing = label_smoothing

        # 1. Dynamically determine the Mamba Class
        if isinstance(config, Mamba2Config):
            mamba_class = Mamba2
        else:
            raise TypeError("config must be an instance of Mamba2Config")

        # 2. Embeddings
        self.embedding = nn.Embedding(vocab_size, config.d_model)

        print(f" Mixer kwargs: {config.get_mixer_kwargs()}")

        # 3. Backbone: Initialize the new Scaffold
        self.backbone = MambaModelScaffold(
            d_model=config.d_model,
            n_layers=config.n_layers,
            norm_eps=config.norm_eps,
            mamba_class=mamba_class,
            model_specific_kwargs=config.get_mixer_kwargs(),
            dtype=config.dtype
        )

        # 4. LM Head
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False)

        # 5. Loss Function
        self.loss_fct = CrossEntropyLoss(reduction='none', label_smoothing=label_smoothing)


    def forward(self, input_ids, labels, seq_idx, initial_states=None):
        """
        Args:
            input_ids: (Batch, Seq_Len)
            labels: (Batch, Seq_Len) - usually input_ids (model handles shifting)
            seq_idx: (Batch, Seq_Len) - optional, for packed sequences
        """
        assert labels is not None, "Labels must be provided for entropy calculation."
        assert seq_idx is not None, "seq_idx must be provided for packed sequences to mask loss at document boundaries."

        # A. Get Embeddings
        x = self.embedding(input_ids)

        # B. Pass through Mamba Layers
        hidden_states = self.backbone(x, seq_idx=seq_idx)

        # C. Project to Logits (Batch, Seq_Len, Vocab)
        logits = self.lm_head(hidden_states)

        output = {
            "hidden": hidden_states,
            "logits": logits,
        }

        if labels is not None:
            # Shift so that tokens < n predict n
            # Mamba is causal, so position t sees 0...t. We want to predict t+1.
            # Standard training: Feed [A, B, C], Labels [B, C, D]

            # Shift logits and labels
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Reshape for CrossEntropyLoss: (Batch * Seq_Len, Vocab)
            shift_logits = shift_logits.view(-1, self.lm_head.out_features)
            shift_labels = shift_labels.view(-1)

            # Calculate loss (base e nats)
            loss = self.loss_fct(shift_logits, shift_labels)

            # Reshape back to (Batch, Seq_Len - 1)
            loss = loss.view(input_ids.shape[0], -1)

            # Mask loss at document boundaries if seq_idx is provided
            # We shouldn't try to predict the first token of a NEW document using the
            # last token of the OLD document.
            if seq_idx is not None:
                valid_transitions = (seq_idx[..., :-1] == seq_idx[..., 1:])
                loss = loss * valid_transitions.float()

            output["loss"] = loss # This is your entropy score (NLL)

        return output

    def load(self, checkpoint_path=None, device_type=None):
        if checkpoint_path is None or device_type is None:
            print("WARNING: checkpoint_path and device_type must be provided to load model weights.\n---- Skipping load ---- ")
            return

        checkpoint = torch.load(checkpoint_path, map_location=device_type)

        # Strip the '_orig_mod.' prefix added by torch.compile
        clean_state_dict = {}
        for key, value in checkpoint.items():
            clean_key = key.replace("_orig_mod.", "")
            clean_state_dict[clean_key] = value

        # Load the cleaned weights
        self.load_state_dict(clean_state_dict)
        return



if __name__ == "__main__":
    # Illustrative usage only — load_mamba_config reads a YAML from the wider
    # isobyte repo and is not included here.
    from isobyte.utils import load_mamba_config
    device_type = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"device_type: {device_type}")

    # 1. Load Config
    config = load_mamba_config("config/config_mamba.yaml", model="entropy", model_size="10M")

    # 2. Initialize Model
    model = EntropyModel(config)
    model.to(device_type)

    # 3. Dummy Input
    input_ids = torch.randint(0, 256, (2, 1024)).to(device_type)

    # 4. Prepare Labels (Shifted Right)
    labels = input_ids.clone()

    # 5. Forward Pass
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16): # Use Mixed Precision
        outputs = model(input_ids, labels=labels)

    # 6. Extract Entropy
    # This tensor contains the entropy (in nats) for every character in the text
    entropy_per_char = outputs["loss"]
    print(f"Average Entropy: {entropy_per_char.mean().item():.4f}")

    # To convert nats to bits: loss / log(2)
    print(f"Bits per byte: {(entropy_per_char.mean() / 0.69314).item():.4f}")

"""Model definitions: M0 MLP, M1 CNN, M2 AST (pretrained, Hugging Face transformers)."""
from __future__ import annotations

import torch
import torch.nn as nn

N_CLASSES = 10


class MLP(nn.Module):
    """M0 baseline: hand-crafted features -> genre."""

    def __init__(self, in_dim: int, hidden=(256, 128), dropout: float = 0.4, n_classes: int = N_CLASSES):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def conv_block(ci, co, double=True, p=0.1):
    layers = [nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    if double:
        layers += [nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    layers += [nn.MaxPool2d(2), nn.Dropout2d(p)]
    return nn.Sequential(*layers)


class CNN(nn.Module):
    """M1: compact 2D CNN on log-mel (1 x 128 x 129). No big dense layer: global avg+max pooling."""

    def __init__(self, base: int = 32, conv_dropout=(0.1, 0.1, 0.2, 0.2), head_dropout: float = 0.5,
                 n_classes: int = N_CLASSES):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.features = nn.Sequential(
            conv_block(1, c[0], True, conv_dropout[0]),
            conv_block(c[0], c[1], True, conv_dropout[1]),
            conv_block(c[1], c[2], True, conv_dropout[2]),
            conv_block(c[2], c[3], False, conv_dropout[3]),
        )
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(2 * c[3], n_classes))

    def forward(self, x):
        x = self.features(x)
        x = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return self.head(x)


class AST(nn.Module):
    """M2: Audio Spectrogram Transformer pretrained on AudioSet + new 10-class head.

    Input (B, 1, 128 mel, 1024 frames), already normalised. train_layers = how many of the 12 encoder
    layers are trainable (counted from the top): 0 = linear probe (only the head learns), 12 = full fine-tune.
    """

    def __init__(self, weights: str, train_layers: int = 12, head_dropout: float = 0.3,
                 hidden_dropout: float = 0.0, attn_dropout: float = 0.0, grad_ckpt: bool = False,
                 n_classes: int = N_CLASSES):
        super().__init__()
        from transformers import ASTModel
        self.ast = ASTModel.from_pretrained(weights, hidden_dropout_prob=hidden_dropout,
                                            attention_probs_dropout_prob=attn_dropout)
        if grad_ckpt:
            self.ast.gradient_checkpointing_enable()
        d = self.ast.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(head_dropout), nn.Linear(d, n_classes))
        self.n_layers = len(self.ast.layers)
        self.train_layers = train_layers
        first = self.n_layers - train_layers
        for p in self.ast.parameters():
            p.requires_grad = False
        for i in range(max(first, 0), self.n_layers):
            for p in self.ast.layers[i].parameters():
                p.requires_grad = True
        if train_layers > 0:
            for p in self.ast.layernorm.parameters():
                p.requires_grad = True
        if train_layers >= self.n_layers:
            for p in self.ast.embeddings.parameters():
                p.requires_grad = True

    def forward(self, x):
        x = x[:, 0].transpose(1, 2)                       # (B, 1, mel, frames) -> (B, frames, mel)
        return self.head(self.ast(input_values=x).pooler_output)   # pooler = mean of [CLS] and [DIST]

    def param_groups(self, cfg: dict) -> list[dict]:
        """Layer-wise lr decay: top layer gets cfg['lr'], each layer below x layer_decay; head gets head_lr."""
        lr, decay, wd = cfg["lr"], cfg.get("layer_decay", 0.75), cfg["weight_decay"]
        groups = [{"params": list(self.head.parameters()), "lr": cfg.get("head_lr", lr), "weight_decay": wd}]
        top = [p for p in self.ast.layernorm.parameters() if p.requires_grad]
        if top:
            groups.append({"params": top, "lr": lr, "weight_decay": wd})
        for i, layer in enumerate(self.ast.layers):
            ps = [p for p in layer.parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": lr * decay ** (self.n_layers - 1 - i), "weight_decay": wd})
        emb = [p for p in self.ast.embeddings.parameters() if p.requires_grad]
        if emb:
            groups.append({"params": emb, "lr": lr * decay ** self.n_layers, "weight_decay": wd})
        return groups


class _PannsConvBlock(nn.Module):
    """CNN14 block: (3x3 conv -> BN -> ReLU) x 2 -> average pool. Names match the PANNs checkpoint."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        return nn.functional.avg_pool2d(x, pool) if pool != (1, 1) else x


class PANNsCNN14(nn.Module):
    """M3: PANNs CNN14 (Kong et al. 2020) pretrained on AudioSet + new 10-class head.

    Same layers as the original (bn0 over mel bands, 6 conv blocks 64..2048 ch, max+mean pooling, fc1 2048),
    but the STFT/log-mel front end is NOT inside the model: we compute the log-mel ourselves (features.py).
    Input (B, 1, 64 mel, frames), standardised with (PANNS_IN_MEAN, PANNS_IN_STD) -> turned back into dB here.
    train_blocks = trainable conv blocks counted from the top (0 = linear probe on the 2048-d embedding,
    6 = full fine-tune incl. bn0). Frozen parts run in eval mode: BatchNorm keeps its AudioSet statistics
    and their dropout is off, so a frozen part is a fixed feature extractor.
    """
    CHANNELS = (64, 128, 256, 512, 1024, 2048)

    def __init__(self, weights: str, train_blocks: int = 6, head_dropout: float = 0.5,
                 block_dropout: float = 0.2, in_mean: float = 0.0, in_std: float = 1.0, n_classes: int = N_CLASSES):
        super().__init__()
        self.in_mean, self.in_std, self.block_dropout = in_mean, in_std, block_dropout
        self.bn0 = nn.BatchNorm2d(64)
        cins = (1,) + self.CHANNELS[:-1]
        for i, (ci, co) in enumerate(zip(cins, self.CHANNELS), 1):
            setattr(self, f"conv_block{i}", _PannsConvBlock(ci, co))
        self.fc1 = nn.Linear(2048, 2048)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(2048, n_classes))
        if weights:
            sd = torch.load(weights, map_location="cpu", weights_only=True)["model"]
            sd = {k: v for k, v in sd.items()
                  if not k.startswith(("spectrogram_extractor", "logmel_extractor", "fc_audioset"))}
            missing, unexpected = self.load_state_dict(sd, strict=False)
            assert not unexpected and all(k.startswith("head.") for k in missing), (missing, unexpected)
        self.blocks = [getattr(self, f"conv_block{i}") for i in range(1, 7)]
        self.train_blocks = train_blocks
        self.trainable = {f"conv_block{i}": i > 6 - train_blocks for i in range(1, 7)}
        self.trainable["bn0"] = train_blocks >= 6
        self.trainable["fc1"] = train_blocks > 0
        for name, on in self.trainable.items():
            for p in getattr(self, name).parameters():
                p.requires_grad = on

    def train(self, mode: bool = True):
        super().train(mode)
        for name, on in self.trainable.items():        # frozen parts = fixed feature extractor
            if not on:
                getattr(self, name).eval()
        return self

    def forward(self, x):
        x = x[:, 0] * self.in_std + self.in_mean        # (B, mel, T) back to dB
        x = self.bn0(x[..., None])                      # mel bands as channels: bn0 normalises each band
        x = x.permute(0, 3, 2, 1)                       # (B, 1, T, mel), the layout CNN14 was trained with
        for i, blk in enumerate(self.blocks, 1):
            x = blk(x, (2, 2) if i < 6 else (1, 1))
            x = nn.functional.dropout(x, self.block_dropout, self.training and self.trainable[f"conv_block{i}"])
        x = x.mean(dim=3)                               # average over frequency
        x = x.max(dim=2)[0] + x.mean(dim=2)             # max + mean over time -> (B, 2048)
        x = nn.functional.dropout(x, 0.5, self.training and self.trainable["fc1"])
        x = torch.relu(self.fc1(x))
        return self.head(x)

    def param_groups(self, cfg: dict) -> list[dict]:
        """Like AST: head at head_lr, fc1 + top block at lr, each block below x layer_decay, bn0 lowest."""
        lr, decay, wd = cfg["lr"], cfg.get("layer_decay", 0.8), cfg["weight_decay"]
        groups = [{"params": list(self.head.parameters()), "lr": cfg.get("head_lr", lr), "weight_decay": wd}]
        named = [("fc1", 0)] + [(f"conv_block{i}", 6 - i) for i in range(6, 0, -1)] + [("bn0", 6)]
        for name, depth in named:
            ps = [p for p in getattr(self, name).parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": lr * decay ** depth, "weight_decay": wd})
        return groups


class EfficientAT(nn.Module):
    """M4: EfficientAT mn10_as (MobileNetV3, 4.9 M params, AudioSet, distilled from transformers) + new head.

    Input (B, 1, 128 mel, frames): our own Kaldi log-mel, already normalised like EfficientAT's training.
    Embedding = pretrained Linear(960, 1280) + Hardswish; new head = Dropout -> Linear(1280, 10).
    train_layers = trainable feature layers counted from the top (17 in total: stem conv, 15 inverted-residual
    blocks, final 1x1 conv); 0 = linear probe. Frozen parts run in eval mode (BatchNorm keeps AudioSet stats).
    """

    def __init__(self, weights: str, train_layers: int = 17, head_dropout: float = 0.2, n_classes: int = N_CLASSES):
        super().__init__()
        from efficientat_mn import MN
        self.mn = MN(1.0, 527, head_dropout)
        if weights:
            self.mn.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.mn.classifier[5] = nn.Linear(self.mn.classifier[5].in_features, n_classes)
        self.n_layers = len(self.mn.features)
        self.first_trainable = self.n_layers - train_layers
        for i, layer in enumerate(self.mn.features):
            for p in layer.parameters():
                p.requires_grad = i >= self.first_trainable
        for p in self.mn.classifier[2].parameters():        # embedding layer: trainable unless linear probe
            p.requires_grad = train_layers > 0

    def train(self, mode: bool = True):
        super().train(mode)
        for i, layer in enumerate(self.mn.features):        # frozen parts = fixed feature extractor
            if i < self.first_trainable:
                layer.eval()
        if self.first_trainable >= self.n_layers:
            self.mn.classifier[2].eval()
        return self

    def forward(self, x):
        return self.mn(x)

    def param_groups(self, cfg: dict) -> list[dict]:
        """Head at head_lr; embedding layer and top feature layer at lr; each layer below x layer_decay."""
        lr, decay, wd = cfg["lr"], cfg.get("layer_decay", 0.8), cfg["weight_decay"]
        groups = [{"params": list(self.mn.classifier[5].parameters()), "lr": cfg.get("head_lr", lr), "weight_decay": wd}]
        emb = [p for p in self.mn.classifier[2].parameters() if p.requires_grad]
        if emb:
            groups.append({"params": emb, "lr": lr, "weight_decay": wd})
        for i, layer in enumerate(self.mn.features):
            ps = [p for p in layer.parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": lr * decay ** (self.n_layers - 1 - i), "weight_decay": wd})
        return groups


class MERT(nn.Module):
    """M5: MERT-v1-95M (Li et al., ICLR 2024), a music-only self-supervised transformer + new head.

    With MERT-v1-95M's config (no CQT branch, no deepnorm, no attention relax) MERT's custom model code is
    exactly HuBERT, so it is loaded into transformers' built-in HubertModel (no remote code is executed).
    Input (B, 1, 1, samples): 24 kHz waveform; normalised here to zero mean / unit variance per window,
    as MERT's Wav2Vec2FeatureExtractor does. Head: learned softmax weights over the 13 hidden states
    (CNN-feature level + 12 layers; genre info is spread over layers) -> mean over time -> Dropout -> Linear.
    train_layers = trainable transformer layers from the top; 12 also trains the CNN feature encoder.
    mask_time_prob > 0 turns on HuBERT's own time masking of the latent features (its SpecAugment).
    """

    def __init__(self, weights_dir: str, train_layers: int = 12, head_dropout: float = 0.1,
                 mask_time_prob: float = 0.0, n_classes: int = N_CLASSES):
        super().__init__()
        import json
        from pathlib import Path
        from transformers import HubertConfig, HubertModel
        d = Path(__file__).resolve().parents[1] / weights_dir
        raw = json.loads((d / "config.json").read_text())
        drop = {"architectures", "auto_map", "model_type", "_name_or_path", "transformers_version", "torch_dtype",
                "feature_extractor_cqt", "feature_extractor_cqt_bins", "deepnorm", "attention_relax", "sample_rate"}
        assert not raw["feature_extractor_cqt"] and not raw["deepnorm"] and raw["attention_relax"] < 0
        cfg = HubertConfig(**{k: v for k, v in raw.items() if k not in drop})
        cfg.layerdrop = 0.0                                   # no random layer skipping when fine-tuning
        cfg.apply_spec_augment = mask_time_prob > 0
        cfg.mask_time_prob = mask_time_prob if mask_time_prob > 0 else raw["mask_time_prob"]
        self.enc = HubertModel(cfg)
        sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
        sd = {k.replace("conv.weight_g", "conv.parametrizations.weight.original0")
               .replace("conv.weight_v", "conv.parametrizations.weight.original1"): v for k, v in sd.items()}
        missing, unexpected = self.enc.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.n_layers = cfg.num_hidden_layers
        self.layer_weights = nn.Parameter(torch.zeros(self.n_layers + 1))
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(cfg.hidden_size, n_classes))
        self.first_trainable = self.n_layers - train_layers
        self.bottom = [self.enc.feature_extractor, self.enc.feature_projection, self.enc.encoder.pos_conv_embed,
                       self.enc.encoder.layer_norm, self.enc.encoder.dropout]
        for p in self.enc.parameters():
            p.requires_grad = False
        for i in range(max(self.first_trainable, 0), self.n_layers):
            for p in self.enc.encoder.layers[i].parameters():
                p.requires_grad = True
        if self.first_trainable <= 0:
            for m in self.bottom:
                for p in m.parameters():
                    p.requires_grad = True
            self.enc.masked_spec_embed.requires_grad = mask_time_prob > 0

    def train(self, mode: bool = True):
        super().train(mode)
        for i, layer in enumerate(self.enc.encoder.layers):  # frozen parts = fixed feature extractor
            if i < self.first_trainable:
                layer.eval()
        if self.first_trainable > 0:
            for m in self.bottom:
                m.eval()
        return self

    def forward(self, x):
        x = x[:, 0, 0].float()                                 # (B, samples)
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-7)
        hs = torch.stack(self.enc(input_values=x, output_hidden_states=True).hidden_states)  # (13, B, T, 768)
        w = torch.softmax(self.layer_weights, 0).to(hs.dtype)
        return self.head((w[:, None, None, None] * hs).sum(0).mean(1))

    def param_groups(self, cfg: dict) -> list[dict]:
        """Head + layer weights at head_lr; top layer at lr, each layer below x layer_decay; CNN encoder lowest."""
        lr, decay, wd = cfg["lr"], cfg.get("layer_decay", 0.8), cfg["weight_decay"]
        groups = [{"params": list(self.head.parameters()) + [self.layer_weights], "lr": cfg.get("head_lr", lr),
                   "weight_decay": wd}]
        for i, layer in enumerate(self.enc.encoder.layers):
            ps = [p for p in layer.parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": lr * decay ** (self.n_layers - 1 - i), "weight_decay": wd})
        bottom = [p for m in self.bottom for p in m.parameters() if p.requires_grad]
        bottom += [self.enc.masked_spec_embed] if self.enc.masked_spec_embed.requires_grad else []
        if bottom:
            groups.append({"params": bottom, "lr": lr * decay ** self.n_layers, "weight_decay": wd})
        return groups


def build(cfg: dict, in_dim: int | None = None) -> nn.Module:
    kind = cfg["model"]
    if kind == "mlp":
        m = cfg.get("mlp", {})
        return MLP(in_dim, tuple(m.get("hidden", (256, 128))), m.get("dropout", 0.4))
    if kind == "cnn":
        m = cfg.get("cnn", {})
        return CNN(m.get("base", 32), tuple(m.get("conv_dropout", (0.1, 0.1, 0.2, 0.2))),
                   m.get("head_dropout", 0.5))
    if kind == "ast":
        m = cfg.get("ast", {})
        return AST(m.get("weights", "pretrained/ast-audioset"), m.get("train_layers", 12),
                   m.get("head_dropout", 0.3), m.get("hidden_dropout", 0.0), m.get("attn_dropout", 0.0),
                   m.get("grad_ckpt", False))
    if kind == "panns":
        import features as F
        m = cfg.get("panns", {})
        return PANNsCNN14(m.get("weights", F.PANNS_WEIGHTS), m.get("train_blocks", 6), m.get("head_dropout", 0.5),
                          m.get("block_dropout", 0.2), F.PANNS_IN_MEAN, F.PANNS_IN_STD)
    if kind == "efficientat":
        import features as F
        m = cfg.get("efficientat", {})
        return EfficientAT(m.get("weights", F.EAT_WEIGHTS), m.get("train_layers", 17), m.get("head_dropout", 0.2))
    if kind == "mert":
        m = cfg.get("mert", {})
        return MERT(m.get("weights", "pretrained/mert"), m.get("train_layers", 12), m.get("head_dropout", 0.1),
                    m.get("mask_time_prob", 0.0))
    raise ValueError(f"unknown model {kind}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

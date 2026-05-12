"""
Pretrained feature encoders for raw image/text inputs.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

class PretrainedMultiModalFeatureExtractor(nn.Module):
    """Frozen pretrained encoders to map raw image/text to dense vectors."""

    def __init__(
        self,
        use_image_encoder: bool = True,
        use_text_encoder: bool = False,
        image_model_name: str = "resnet50",
        text_model_name: str = "distilbert-base-uncased",
        image_out_dim: int = 2048,
        text_out_dim: int = 768,
        text_local_files_only: bool = False,
    ):
        super().__init__()

        self.use_image_encoder = use_image_encoder
        self.use_text_encoder = use_text_encoder
        self.image_model_name = image_model_name
        self.text_model_name = text_model_name
        self.text_local_files_only = text_local_files_only

        self.image_encoder: Optional[nn.Module] = None
        self.image_proj: Optional[nn.Module] = None

        self.text_encoder: Optional[nn.Module] = None
        self.text_tokenizer = None
        self.text_proj: Optional[nn.Module] = None

        if self.use_image_encoder:
            self._build_image_encoder(image_out_dim)

        if self.use_text_encoder:
            self._build_text_encoder(text_out_dim)

        # Freeze all parameters for feature extraction usage.
        for p in self.parameters():
            p.requires_grad = False

    def _build_image_encoder(self, image_out_dim: int):
        try:
            from torchvision.models import resnet50, ResNet50_Weights

            if self.image_model_name.lower() != "resnet50":
                raise ValueError(f"Unsupported image model: {self.image_model_name}")

            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            feature_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
            self.image_encoder = backbone

            if feature_dim != image_out_dim:
                self.image_proj = nn.Linear(feature_dim, image_out_dim, bias=False)
            else:
                self.image_proj = nn.Identity()
        except Exception:
            # Fallback to a lightweight CNN if pretrained weights are unavailable.
            self.image_encoder = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.image_proj = nn.Linear(256, image_out_dim, bias=False)

    def _build_text_encoder(self, text_out_dim: int):
        from transformers import AutoModel, AutoTokenizer

        self.text_tokenizer = AutoTokenizer.from_pretrained(
            self.text_model_name,
            local_files_only=self.text_local_files_only,
        )
        self.text_encoder = AutoModel.from_pretrained(
            self.text_model_name,
            local_files_only=self.text_local_files_only,
        )
        hidden_size = self.text_encoder.config.hidden_size

        if hidden_size != text_out_dim:
            self.text_proj = nn.Linear(hidden_size, text_out_dim, bias=False)
        else:
            self.text_proj = nn.Identity()

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        if self.image_encoder is None:
            return images

        feats = self.image_encoder(images)
        if feats.dim() > 2:
            feats = torch.flatten(feats, 1)
        if self.image_proj is not None:
            feats = self.image_proj(feats)
        return feats

    def encode_text(self, texts: List[str], device: torch.device | str) -> torch.Tensor:
        if self.text_encoder is None or self.text_tokenizer is None:
            raise RuntimeError("Text encoder is not enabled.")

        encoded = self.text_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        outputs = self.text_encoder(**encoded)
        cls_feat = outputs.last_hidden_state[:, 0, :]
        if self.text_proj is not None:
            cls_feat = self.text_proj(cls_feat)
        return cls_feat

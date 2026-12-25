"""Mini-CLIP (model B): CLIP built by hand from two separately pretrained encoders.

    photo   -> ResNet-50  (ImageNet)  -> 2048 -> Linear -> 256 -> normalise --.
                                                                              +-> contrastive loss
    caption -> DistilBERT (English)   ->  768 -> Linear -> 256 -> normalise --'

The two encoders have never seen each other. The two Linear layers ("projection
heads") map both into one shared 256-d space; training (loss.py) pulls each photo
towards its own caption. The learnable scale (1/temperature) lives here too.
"""

import math

import timm
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class MiniCLIP(nn.Module):
    def __init__(self, image_encoder: str, text_encoder: str, embed_dim: int,
                 init_temperature: float, max_scale: float, pretrained: bool = True, **_):
        super().__init__()
        # num_classes=0 removes ResNet's ImageNet classifier: we want its 2048 features, not 1000 labels
        self.image_encoder = timm.create_model(image_encoder, pretrained=pretrained, num_classes=0)
        self.text_encoder = (AutoModel.from_pretrained(text_encoder) if pretrained
                             else AutoModel.from_config(AutoConfig.from_pretrained(text_encoder)))

        # projection heads: the only brand-new layers; they learn to "translate" into the shared space
        self.image_proj = nn.Linear(self.image_encoder.num_features, embed_dim)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)

        # stored as log(scale) so scale = exp(.) is always positive; starts at log(1/0.07)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / init_temperature)))
        self.max_scale = max_scale

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, 224, 224) images -> (B, embed_dim) unit vectors."""
        return F.normalize(self.image_proj(self.image_encoder(pixels)), dim=-1)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Tokenised captions -> (B, embed_dim) unit vectors.

        DistilBERT gives one vector per token; we use the first one ([CLS]) as the
        summary of the whole caption. attention_mask tells it which tokens are padding.
        """
        hidden = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return F.normalize(self.text_proj(hidden[:, 0]), dim=-1)

    def scale(self) -> torch.Tensor:
        """The current scale (1/temperature), capped so training stays stable."""
        return self.log_scale.exp().clamp(max=self.max_scale)

    def forward(self, pixels, input_ids, attention_mask):
        """Everything the loss needs: photo vectors, caption vectors, scale."""
        return self.encode_image(pixels), self.encode_text(input_ids, attention_mask), self.scale()


def build_minclip(cfg: dict, pretrained: bool = True):
    """Model + the matching image preprocessing + tokenizer, from configs/minclip.yaml['model'].

    Each encoder must get input the way it was pretrained: ResNet-50 expects its own
    resize/crop/normalisation (timm knows it), DistilBERT its own tokenizer.
    """
    model = MiniCLIP(**cfg, pretrained=pretrained)
    data_cfg = timm.data.resolve_data_config({}, model=model.image_encoder)
    preprocess = timm.data.create_transform(**data_cfg)          # eval-style: resize + centre crop
    tokenizer = AutoTokenizer.from_pretrained(cfg["text_encoder"])
    return model, preprocess, tokenizer

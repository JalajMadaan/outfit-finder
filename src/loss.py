"""Symmetric contrastive (InfoNCE) loss, the same loss CLIP is trained with.

Idea: in a batch of B photo-caption pairs, every photo should pick ITS caption
out of all B captions (and every caption its photo). Each row of the B x B
similarity table is a B-way multiple-choice question; the right answer is the
diagonal. So it is plain classification -> cross-entropy, done both ways.

Sanity check: an untrained model gives loss ~ log(B) (log 128 = 4.85).
"""

import torch
import torch.nn.functional as F


def contrastive_loss(image_emb: torch.Tensor, text_emb: torch.Tensor,
                     logit_scale: torch.Tensor | float) -> torch.Tensor:
    """image_emb, text_emb: (B, D), already L2-normalised; row i of each is a matching pair.
    logit_scale: the multiplier (1/temperature), e.g. 14.3 at the start, at most 100.
    Returns one number: the average of the photo->caption and caption->photo losses.
    """
    # B x B table: entry [i, j] = how well photo i matches caption j (cosine, sharpened)
    logits = logit_scale * image_emb @ text_emb.T

    # the right caption for photo i is caption i -> the answers are 0, 1, ..., B-1
    labels = torch.arange(image_emb.shape[0], device=image_emb.device)

    photo_to_caption = F.cross_entropy(logits, labels)     # each row: "which caption is mine?"
    caption_to_photo = F.cross_entropy(logits.T, labels)   # each column: "which photo is mine?"
    return (photo_to_caption + caption_to_photo) / 2

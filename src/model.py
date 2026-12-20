"""ATLOP encoder, localized pooling and grouped bilinear relation head."""

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel


def process_long_input(encoder, input_ids, attention_mask, max_chunk_len=512, end_tokens=1):
    """Encode right-padded documents and merge ATLOP boundary windows.

    The two boundary windows match ATLOP. For lengths that need more windows,
    distribute the remaining windows between the same anchored endpoints.
    The input already contains its real start and end special tokens.
    """
    width = input_ids.shape[1]
    if width <= max_chunk_len:
        output = encoder(
            input_ids=input_ids, attention_mask=attention_mask,
            output_attentions=True, return_dict=True,
        )
        return output.last_hidden_state, output.attentions[-1]

    content_width = max_chunk_len - 1 - end_tokens
    chunks, masks, spans_by_doc = [], [], []
    lengths = attention_mask.sum(-1).tolist()
    for ids, mask, length in zip(input_ids, attention_mask, lengths):
        length = int(length)
        if length <= max_chunk_len:
            chunks.append(ids[:max_chunk_len])
            masks.append(mask[:max_chunk_len])
            spans_by_doc.append([(0, max_chunk_len, 0, max_chunk_len)])
            continue

        last_start = length - max_chunk_len + 1
        # Enforce at least one original-token overlap between neighbors.
        gaps = max(1, (last_start - 1 + content_width - 2) // (content_width - 1))
        starts = [0]
        starts.extend(1 + i * (last_start - 1) // gaps for i in range(1, gaps + 1))
        spans = []
        for index, start in enumerate(starts):
            prefix = int(index != 0)
            suffix = end_tokens if index != len(starts) - 1 else 0
            end = start + max_chunk_len - prefix - suffix
            chunks.append(torch.cat((ids[:prefix], ids[start:end],
                                     ids[length - 1:length].expand(suffix))))
            masks.append(torch.ones_like(mask[:max_chunk_len]))
            spans.append((start, end, prefix, max_chunk_len - suffix))
        spans_by_doc.append(spans)

    output = encoder(
        input_ids=torch.stack(chunks), attention_mask=torch.stack(masks),
        output_attentions=True, return_dict=True,
    )
    merged_hidden, merged_attentions = [], []
    chunk_index = 0
    for spans in spans_by_doc:
        if len(spans) == 1:
            merged_hidden.append(F.pad(output.last_hidden_state[chunk_index],
                                       (0, 0, 0, width - max_chunk_len)))
            merged_attentions.append(F.pad(output.attentions[-1][chunk_index].float(),
                                           (0, width - max_chunk_len, 0, width - max_chunk_len)))
            chunk_index += 1
            continue

        hidden_sum = attention_sum = None
        coverage = torch.zeros(width, device=input_ids.device, dtype=torch.float32)
        for start, end, local_start, local_end in spans:
            hidden = output.last_hidden_state[chunk_index, local_start:local_end].float()
            attn = output.attentions[-1][chunk_index, :, local_start:local_end, local_start:local_end]
            padding = (start, width - end)
            hidden = F.pad(hidden, (0, 0, *padding))
            attn = F.pad(attn.float(), (*padding, *padding))
            hidden_sum = hidden if hidden_sum is None else hidden_sum + hidden
            attention_sum = attn if attention_sum is None else attention_sum + attn
            coverage[start:end] += 1
            chunk_index += 1
        merged_hidden.append(
            (hidden_sum / coverage.clamp_min(1).unsqueeze(-1)).to(output.last_hidden_state.dtype)
        )
        merged_attentions.append(attention_sum / (attention_sum.sum(-1, keepdim=True) + 1e-10))
    return torch.stack(merged_hidden), torch.stack(merged_attentions)


class ATLOPModel(nn.Module):
    """Document relation extraction with a BERT or RoBERTa encoder."""

    def __init__(
        self, model_name_or_path, num_labels=97, emb_size=768, block_size=64,
        max_chunk_len=512, grad_checkpointing=True,
    ):
        super().__init__()
        if block_size <= 0 or emb_size <= 0 or emb_size % block_size:
            raise ValueError("emb_size must be a positive multiple of block_size")
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path, attn_implementation="eager"
        )
        config = self.encoder.config
        if config.model_type not in {"bert", "roberta"}:
            raise ValueError(f"Unsupported ATLOP encoder: {config.model_type}")
        self.end_tokens = 2 if config.model_type == "roberta" else 1
        position_limit = config.max_position_embeddings
        if config.model_type == "roberta":
            position_limit -= config.pad_token_id + 1
        self.max_chunk_len = min(max_chunk_len, position_limit)
        if self.max_chunk_len <= self.end_tokens + 2:
            raise ValueError("max_chunk_len must accommodate boundaries and overlapping content")
        if grad_checkpointing:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.emb_size = emb_size
        self.block_size = block_size
        self.head_extractor = nn.Linear(2 * config.hidden_size, emb_size)
        self.tail_extractor = nn.Linear(2 * config.hidden_size, emb_size)
        self.bilinear = nn.Linear(emb_size * block_size, num_labels)
        generator = torch.Generator(device="cpu").manual_seed(0)
        projection = torch.randn(2 * emb_size, 16, generator=generator, dtype=torch.float32)
        self.register_buffer("pair_projection", projection / 4, persistent=False)

    def _pool_pairs(self, hidden, attention, entities, pairs, length):
        # Mention offsets are in the marker-inserted sequence before BOS.
        entity_vectors, entity_attention = [], []
        for mentions in entities:
            starts = [start + 1 for start, _ in mentions if 0 <= start < length - 2]
            if starts:
                mentions_hidden = hidden[starts].float()
                entity_vectors.append(mentions_hidden.logsumexp(0))
                entity_attention.append(attention[:, starts, :].float().mean(1))
            else:
                entity_vectors.append(hidden.new_zeros(hidden.shape[-1], dtype=torch.float32))
                entity_attention.append(attention.new_zeros((attention.shape[0], length),
                                                            dtype=torch.float32))

        indices = torch.as_tensor(pairs, device=hidden.device, dtype=torch.long)
        vectors = torch.stack(entity_vectors)
        head, tail = indices.unbind(-1)
        weights = torch.stack(entity_attention)
        localized = (weights[head] * weights[tail]).mean(1)
        localized = localized / (localized.sum(-1, keepdim=True) + 1e-5)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            context = localized @ hidden.float()
        return torch.cat((vectors[head], context), -1), torch.cat((vectors[tail], context), -1)

    def forward(self, input_ids, attention_mask, entity_pos, hts, return_pair_emb=False):
        hidden, attention = process_long_input(
            self.encoder, input_ids, attention_mask, self.max_chunk_len, self.end_tokens
        )
        counts = [len(pairs) for pairs in hts]
        head_inputs, tail_inputs = [], []
        for doc, (entities, pairs, length) in enumerate(
            zip(entity_pos, hts, attention_mask.sum(-1).tolist())
        ):
            if len(pairs):
                length = int(length)
                head, tail = self._pool_pairs(
                    hidden[doc, :length], attention[doc, :, :length, :length],
                    entities, pairs, length,
                )
                head_inputs.append(head)
                tail_inputs.append(tail)

        if head_inputs:
            head = torch.tanh(self.head_extractor(
                torch.cat(head_inputs).to(self.head_extractor.weight.dtype)
            ))
            tail = torch.tanh(self.tail_extractor(
                torch.cat(tail_inputs).to(self.tail_extractor.weight.dtype)
            ))
        else:
            head = self.head_extractor.weight.new_empty((0, self.emb_size))
            tail = head
        groups = self.emb_size // self.block_size
        head_blocks = head.reshape(-1, groups, self.block_size)
        tail_blocks = tail.reshape(-1, groups, self.block_size)
        bilinear = (head_blocks.unsqueeze(-1) * tail_blocks.unsqueeze(-2)).flatten(1)
        result = {"logits": self.bilinear(bilinear), "pair_counts": counts}
        if return_pair_emb:
            with torch.no_grad(), torch.autocast(device_type=head.device.type, enabled=False):
                pair = torch.cat((head, tail), dim=-1).float()
                result["pair_emb"] = pair @ self.pair_projection.float()
        return result

"""The contextual encoders (decision agenda 4.4): each one's declared settings and its vectors.

An encoder is declared once by an ``EncoderSpec``: its name, model and pinned revision, the window
it reads and the float type the vector store keeps its vectors in. The pipelines take any
``Encoder``, so a test passes a fake and swapping the encoder is one spec and an encoding run.

XL-LEXEME (Cassotti et al. 2023) is XLM-RoBERTa large fine-tuned with the target word wrapped in
``<t>`` and ``</t>`` markers and mean-pooled over the whole sequence. :class:`XLLexeme`
reimplements its input preparation (``tokenize_sentence``, ``center_sentence`` and
``tokenize_batch`` in the authors' ``WordTransformer``) on the published weights, so the authors'
package is not needed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

XL_LEXEME = "pierluigic/xl-lexeme"
XL_LEXEME_REVISION = "c9f85c6f05b85bc7c5014b5c23846f4467476263"
# XL-LEXEME's window: subword tokens, its two special tokens included, centred on the target
MAX_SEQUENCE = 128


@dataclass(frozen=True)
class Usage:
    """One use of a word: its context and the character span of the word in it."""

    text: str
    start: int
    end: int


@dataclass(frozen=True)
class EncoderSpec:
    """An encoder as the vector store records it.

    ``name`` names its folder in the store, with the revision's first characters; ``max_tokens``
    is the window it reads, in subword tokens; ``stored_float_type`` is the type its vectors are
    kept in (they are read back as 32-bit floats).
    """

    name: str
    model: str
    revision: str
    max_tokens: int
    stored_float_type: str


XL_LEXEME_SPEC = EncoderSpec(
    name="xl-lexeme",
    model=XL_LEXEME,
    revision=XL_LEXEME_REVISION,
    max_tokens=MAX_SEQUENCE,
    stored_float_type="float16",
)


class Encoder(Protocol):
    """What the encoding pipelines need of an encoder: its spec and one vector per usage."""

    @property
    def spec(self) -> EncoderSpec:
        """The encoder's declared settings."""

    def encode(self, usages: Sequence[Usage]) -> NDArray[np.float32]:
        """One vector per usage, in the order given: shape (usages, dimensions)."""


class Tokenizer(Protocol):
    """The parts of a Hugging Face tokenizer that XL-LEXEME's input preparation uses."""

    cls_token: str
    sep_token: str

    def tokenize(self, text: str) -> list[str]:
        """The text's subword tokens."""

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        """The ids of a list of tokens."""


class XLLexeme:
    """XL-LEXEME on the published weights: one 1,024-dimensional vector per usage.

    With ``half`` on a CUDA device, the model runs under float16 autocast (tensor cores; layer
    norms and softmax stay in float32), and pooling is done in float32.
    """

    def __init__(
        self,
        spec: EncoderSpec = XL_LEXEME_SPEC,
        batch_size: int = 32,
        *,
        half: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.spec = spec
        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, revision=spec.revision)  # type: ignore[no-untyped-call]
        self.model = (
            AutoModel.from_pretrained(spec.model, revision=spec.revision).to(self.device).eval()
        )
        self.batch_size = batch_size
        self.half = half and self.device == "cuda"

    def input_ids(self, usage: Usage) -> list[int]:
        """The usage's input ids, built by :func:`usage_input_ids` with this model's tokenizer."""
        return usage_input_ids(self.tokenizer, usage)

    def encode(self, usages: Sequence[Usage], *, by_length: bool = False) -> NDArray[np.float32]:
        """One vector per usage, in the order given.

        With ``by_length``, batches are formed from usages of similar token length, which wastes
        less padding; the vectors come back in the original order.
        """
        return self.encode_ids([self.input_ids(usage) for usage in usages], by_length=by_length)

    def encode_ids(
        self,
        all_ids: Sequence[list[int]],
        *,
        by_length: bool = False,
        max_tokens: int | None = None,
    ) -> NDArray[np.float32]:
        """:meth:`encode` from token ids already built by :func:`usage_input_ids`.

        With ``max_tokens`` (and ``by_length``), batches are sized by tokens rather than by count,
        so every batch gives the GPU about the same work.
        """
        if by_length:
            groups = length_batches([len(ids) for ids in all_ids], self.batch_size, max_tokens)
        else:
            groups = [
                list(range(k, min(k + self.batch_size, len(all_ids))))
                for k in range(0, len(all_ids), self.batch_size)
            ]
        order = [index for group in groups for index in group]
        vectors: list[NDArray[np.float32]] = []
        pad = int(self.tokenizer.pad_token_id)
        for group in groups:
            batch = [all_ids[i] for i in group]
            width = max(len(ids) for ids in batch)
            ids = self.torch.tensor([row + [pad] * (width - len(row)) for row in batch])
            mask = self.torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in batch])
            with (
                self.torch.no_grad(),
                self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.half),
            ):
                hidden = self.model(
                    input_ids=ids.to(self.device), attention_mask=mask.to(self.device)
                ).last_hidden_state.float()
            weights = mask.to(self.device).unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)
            vectors.append(pooled.float().cpu().numpy())
        stacked = np.vstack(vectors)
        result = np.empty_like(stacked)
        result[order] = stacked
        return result


def marked_tokens(usage: Usage, tokenize: Callable[[str], list[str]]) -> tuple[list[str], int, int]:
    """The context tokenised with the word marked, and the marked span's token range.

    The tokens are the left context, ``<t>``, the word, ``</t>`` and the right context; the range
    runs from the opening marker to the closing one (the closing one excluded).
    """
    left = usage.text[: usage.start]
    target = usage.text[usage.start : usage.end]
    right = usage.text[usage.end :]
    tokens = tokenize(left) if left else []
    first = len(tokens)
    tokens += tokenize("<t>") + tokenize(target) + tokenize("</t>")
    last = len(tokens)
    if right:
        tokens += tokenize(right)
    return tokens, first, last


def centred(tokens: list[str], first: int, last: int, limit: int) -> list[str]:
    """Cut ``tokens`` to about ``limit`` around ``tokens[first:last]``, as the authors' code does.

    Each side gets equal room, and a short side's room is left unused.
    """
    left, middle, right = tokens[:first], tokens[first:last], tokens[last:]
    room = int((limit - len(middle)) / 2)
    overflow_left, overflow_right = len(left) - room, len(right) - room
    if overflow_left > 0 and overflow_right > 0:
        left, right = left[overflow_left:], right[: len(right) - overflow_right]
    elif overflow_left > 0:
        left = left[overflow_left:]
    else:
        right = right[: len(right) - overflow_right]
    return left + middle + right


def length_batches(
    lengths: Sequence[int], batch_size: int, max_tokens: int | None = None
) -> list[list[int]]:
    """Indices grouped into batches of similar length, shortest first.

    With ``max_tokens``, a batch grows while its padded size (longest length times count) stays
    within the budget, so short sequences come in large batches and long ones in small; without
    it, every batch holds ``batch_size`` indices.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    if max_tokens is None:
        return [order[k : k + batch_size] for k in range(0, len(order), batch_size)]
    batches: list[list[int]] = []
    current: list[int] = []
    for index in order:
        if current and lengths[index] * (len(current) + 1) > max_tokens:
            batches.append(current)
            current = []
        current.append(index)
    if current:
        batches.append(current)
    return batches


def usage_input_ids(tokenizer: Tokenizer, usage: Usage) -> list[int]:
    """XL-LEXEME's input ids for one usage.

    The target is marked, centred and cut to ``MAX_SEQUENCE`` tokens with its special tokens. A
    function, so worker processes can build ids with their own tokenizer while the GPU encodes.
    """
    tokens, first, last = marked_tokens(usage, tokenizer.tokenize)
    if len(tokens) + 2 > MAX_SEQUENCE:
        tokens = centred(tokens, first, last, MAX_SEQUENCE - 2)
    tokens = [tokenizer.cls_token, *tokens, tokenizer.sep_token]
    return list(tokenizer.convert_tokens_to_ids(tokens))

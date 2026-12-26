"""Decoding keeps the characters that the tokenizer spells as byte tokens.

Needs no model weights: python -m pytest tests
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from legato.decoding import batch_decode_abc, decode_abc  # noqa: E402
from legato.models import LegatoSegmentProcessor  # noqa: E402
from legato.pipeline import transcribe_segments  # noqa: E402

TOKENIZERS = REPO_ROOT / "tokenizers"
BYTE_TOKENIZERS = ["legato-bytes-v2048", "legato-bytes-v4096", "legato-bytes-v8192"]
SYSTEMS = [
    "X:1\nT:Jour de Fête\nC:J. W. Żyła\nZ:Yves Zoë\nL:1/8\nM:4/4\nI:linebreak $\nK:Eb\n"
    'V:1 treble nm="Voice"\n"E♭maj7" z4"^Ziemlich schnell" e4 | Z2 |$\n',
    'V:1\n"^B♭7(♯9)" B8- | B4"_très doux" z4 |]$\n',
]


@pytest.fixture(params=BYTE_TOKENIZERS)
def tokenizer(request):
    return AutoTokenizer.from_pretrained(TOKENIZERS / request.param)


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False).input_ids


def byte_ids(tokenizer, data):
    return [tokenizer.convert_tokens_to_ids(f"<0x{b:02X}>") for b in data]


def control_ids(tokenizer):
    return tokenizer.convert_tokens_to_ids(
        ["<|unkown|>", "<|begin_of_abc|>", "<|end_of_abc|>", "<|pad|>", "<|image|>"])


def test_text_survives_and_control_tokens_go(tokenizer):
    unk, bos, eos, pad, image = control_ids(tokenizer)
    for text in SYSTEMS:
        ids = [pad, image, bos, unk, *encode(tokenizer, text), eos, pad]
        assert decode_abc(tokenizer, ids) == text
        assert decode_abc(tokenizer, torch.tensor(ids)) == text
        # What the old call returned: the same text with holes in it.
        assert tokenizer.decode(ids, skip_special_tokens=True) != text
    assert batch_decode_abc(tokenizer, [encode(tokenizer, t) for t in SYSTEMS]) == SYSTEMS


def test_every_character_round_trips(tokenizer):
    text = "".join(map(chr, range(32, 127))) + "àéîõüßøÅŁżČ♭♯♮°øΔ△—“”’中𝄫\n"
    assert decode_abc(tokenizer, encode(tokenizer, text)) == text


@pytest.mark.parametrize("data, expected", [
    (b"\xe2\x99", ""),                    # a flat sign without its last byte
    (b"\xad", ""),                        # a continuation byte alone
    (b"J\xe2\x99W", "JW"),                # valid neighbours are kept
    (b"\xe2\x99\xe2\x99\xad", "\u266d"),  # broken start, then a complete flat sign
])
def test_invalid_utf8_is_dropped(tokenizer, data, expected):
    ids = encode(tokenizer, '"^E') + byte_ids(tokenizer, data) + encode(tokenizer, '7"')
    assert decode_abc(tokenizer, ids) == f'"^E{expected}7"'


def test_character_interrupted_by_an_ordinary_token(tokenizer):
    ids = byte_ids(tokenizer, b"\xe2\x99") + encode(tokenizer, "|") + byte_ids(tokenizer, b"\xadJ")
    assert decode_abc(tokenizer, ids) == "|J"


def test_text_without_byte_tokens_is_unchanged():
    text = 'V:1\n"Bb7" d2 (3efg a4 |$\n'
    for name in BYTE_TOKENIZERS + ["legato-naive-v2048"]:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZERS / name)
        ids = [*encode(tokenizer, text), tokenizer.eos_token_id]
        assert decode_abc(tokenizer, ids) == tokenizer.decode(ids, skip_special_tokens=True)


class ScriptedModel:
    """Stands in for the transcriber: returns prepared tokens and keeps each prompt."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate(self, input_ids, **kwargs):
        self.prompts.append(input_ids[0].tolist())
        return torch.cat([input_ids, torch.tensor([self.outputs.pop(0)])], dim=1)


def test_next_prompt_matches_training(tmp_path):
    processor = LegatoSegmentProcessor.from_pretrained(TOKENIZERS / "legato-bytes-v4096")
    tokenizer = processor.tokenizer
    image = Image.new("RGB", (200, 60), "white")
    paths = []
    for i in range(3):
        paths.append(str(tmp_path / f"{i}.png"))
        image.save(paths[-1])

    # The first system is spelled letter by letter, which is not how the tokenizer writes it.
    spelled = [i for c in SYSTEMS[0] for i in encode(tokenizer, c)]
    assert spelled != encode(tokenizer, SYSTEMS[0])
    model = ScriptedModel([
        spelled + [tokenizer.eos_token_id],
        encode(tokenizer, SYSTEMS[1]) + [tokenizer.eos_token_id],
        encode(tokenizer, "V:1\nz8 |]\n") + [tokenizer.eos_token_id],
    ])
    predicted, _ = transcribe_segments(paths, model, processor, "cpu", 1, 2048)
    assert predicted[:2] == SYSTEMS

    # Training conditions a system on the reference ABC of the systems above it.
    for n, prompt in enumerate(model.prompts):
        example = processor(images=[image], prefixes=["".join(SYSTEMS[:n])], text=["V:1\n"],
                            padding=True, truncation=True, return_tensors="pt")
        assert example["input_ids"][0, :len(prompt)].tolist() == prompt

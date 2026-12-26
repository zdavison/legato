"""A system that repeats itself until a token limit does not spoil the systems below it.

Needs no model weights: python -m pytest tests
"""
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from legato.models import LegatoSegmentProcessor  # noqa: E402
from legato.pipeline import Legato2, has_repeating_tail, text_for_prompt  # noqa: E402

HEADER = "X:1\nT:Etude\nL:1/8\nM:4/4\nI:linebreak $\nK:C\n"
FIRST = HEADER + 'V:1 treble\n"C" c2 e2 g4 |"F" a4 f4 |$\n'
SECOND = 'V:1\n"G7" d2 f2 b4 |"C" c8 |$\n'
LAST = 'V:1\n"C" c8 |]$\n'


@pytest.fixture(scope="module")
def processor():
    return LegatoSegmentProcessor.from_pretrained(REPO_ROOT / "tokenizers" / "legato-bytes-v4096")


class ScriptedModel:
    """Writes prepared texts and stops where generate() would: at the end token or a limit."""

    def __init__(self, tokenizer, texts):
        self.tokenizer = tokenizer
        self.texts = list(texts)
        self.prompts, self.generated = [], []

    def generate(self, input_ids, generation_config, **kwargs):
        tokens = self.tokenizer(self.texts.pop(0), add_special_tokens=False, truncation=False).input_ids
        tokens = [*tokens, self.tokenizer.eos_token_id][:generation_config.max_length - input_ids.shape[1]]
        self.prompts.append(self.tokenizer.decode(input_ids[0], skip_special_tokens=True))
        self.generated.append(len(tokens))
        return torch.cat([input_ids, torch.tensor([tokens])], dim=1)


def transcribe(tmp_path, processor, texts, **kwargs):
    paths = []
    for i in range(len(texts)):
        paths.append(str(tmp_path / f"{i}.png"))
        Image.new("RGB", (200, 60), "white").save(paths[-1])
    model = ScriptedModel(processor.tokenizer, texts)
    predicted, merged = Legato2(model, processor, None, **kwargs).transcribe(paths)
    return model, predicted, merged


def test_normal_pages_are_unchanged(tmp_path, processor):
    texts = [FIRST, SECOND, LAST]
    for kwargs in ({}, {"max_new_tokens": 400}):
        model, predicted, _ = transcribe(tmp_path, processor, texts, **kwargs)
        assert predicted == texts
        assert model.prompts == ["", FIRST, FIRST + SECOND]


@pytest.mark.parametrize("junk", [" " * 5000, "molto rit. e poi " * 400, "-" * 5000])
@pytest.mark.parametrize("cap", [None, 400])
def test_runaway_stays_out_of_later_prompts(tmp_path, processor, junk, cap):
    texts = [FIRST, 'V:1\n"G7" d8 |"^' + junk, SECOND, LAST]
    model, predicted, _ = transcribe(tmp_path, processor, texts, max_new_tokens=cap)
    assert model.prompts == ["", FIRST, FIRST, FIRST + SECOND]
    assert predicted[2:] == [SECOND, LAST]
    assert predicted[1].startswith('V:1\n"G7" d8 |"^')   # the output itself is not edited
    if cap:
        assert model.generated[1] == cap


def test_runaway_first_system_leaves_its_header(tmp_path, processor):
    model, _, _ = transcribe(tmp_path, processor, [HEADER + "V:1 treble\n c8 |" + " " * 5000, SECOND])
    assert model.prompts == ["", HEADER]


def test_long_system_cut_by_the_cap_stays_in_the_prompt(tmp_path, processor):
    long = "V:1\n" + "".join(f'"^bar {n}" c{n % 7 + 1} |' for n in range(200))
    model, predicted, _ = transcribe(tmp_path, processor, [FIRST, long, LAST], max_new_tokens=300)
    assert model.generated[1] == 300
    assert model.prompts[2] == FIRST + predicted[1]


def test_total_length_still_limits_a_larger_cap(tmp_path, processor):
    model, _, _ = transcribe(tmp_path, processor, [" " * 9000], max_length=500, max_new_tokens=1000)
    assert model.generated == [500 - 2]   # two prompt tokens: begin of ABC and the image


def test_repetition_in_a_finished_system_is_kept():
    text = "V:1\n" + " z8 |" * 60
    assert has_repeating_tail(text)
    assert text_for_prompt(text, finished=True, is_first=False) == text
    assert text_for_prompt(text, finished=False, is_first=False) == ""


def test_ordinary_text_has_no_repeating_tail():
    assert not has_repeating_tail(FIRST + SECOND)
    assert not has_repeating_tail("V:1\n z8 | z8 | z8 | z8 |$\n")
    assert not has_repeating_tail("")

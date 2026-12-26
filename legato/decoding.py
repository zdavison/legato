"""Turning generated token ids back into ABC text.

The tokenizers spell every character outside their vocabulary as UTF-8 byte tokens
(``<0x4A>`` is "J"), and they flag those tokens as special. ``skip_special_tokens=True``
therefore deletes them together with the real control tokens: J, W, Y, Z, j, accented
letters and signs such as the flat sign disappear from the text.
"""
import re
from itertools import groupby
from typing import Iterable, List

BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def decode_abc(tokenizer, token_ids: Iterable[int]) -> str:
    """Decode one sequence: control tokens are removed, byte tokens become characters.

    Bytes that do not form valid UTF-8 (a character the model started but did not finish) are
    dropped, and only those: a U+FFFD in their place would reach the prompt of the next system
    as three byte tokens that stand for nothing on the page.
    """
    token_ids = [int(i) for i in token_ids]
    byte_values, control = {}, set()
    for token_id, token in tokenizer.added_tokens_decoder.items():
        match = BYTE_TOKEN.fullmatch(token.content)
        if match:
            byte_values[token_id] = int(match.group(1), 16)
        elif token.special:
            control.add(token_id)
    if not byte_values:
        return tokenizer.decode(token_ids, skip_special_tokens=True)

    text = []
    kept = (i for i in token_ids if i not in control)
    for is_bytes, run in groupby(kept, key=byte_values.__contains__):
        if is_bytes:
            text.append(bytes(byte_values[i] for i in run).decode("utf-8", errors="ignore"))
        else:
            text.append(tokenizer.decode(list(run), skip_special_tokens=False))
    return "".join(text)


def batch_decode_abc(tokenizer, sequences: Iterable[Iterable[int]]) -> List[str]:
    """``decode_abc`` for a batch of sequences."""
    return [decode_abc(tokenizer, sequence) for sequence in sequences]

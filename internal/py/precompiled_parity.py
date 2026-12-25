# Writes tokenizers/hftokenizer/testdata/precompiled_parity.json; run from the repo root with tokenizers.
import base64
import json
import struct

from tokenizers import Tokenizer, models, normalizers

rules = {
    "ﬁ": "fi",
    "，": ",",
    "Ａ": "A",
    "…": "...",
    "\u3000": " ",
    "\u200b": "",
    "\r": " ",
    "e\u0301": "é",
    "か\u3099": "が",  # Never applied, because grapheme clusters of 6 bytes or more are normalized by character.
}
texts = [
    "plain text",
    "ﬁn，Ａ…",
    "a\u3000b\u200bc",
    "cafe\u0301 e",
    "か\u3099",
    "x\r\ny",
    "\u200b",
]


def build_charsmap(rules):
    """Builds a Darts-clone double array for the rules, without trying to make it small."""
    replacements, trie = b"", {}
    for key, replacement in rules.items():
        node = trie
        for byte in key.encode():
            node = node.setdefault(byte, {})
        node[0] = len(replacements)
        replacements += replacement.encode() + b"\0"
    units, used = {0: 0}, {0}

    def place(node, pos):
        base = next(b for b in range(1, 1 << 20) if not any(b ^ label in used for label in node))
        used.update(base ^ label for label in node)
        units[pos] |= (pos ^ base) << 10 | (0 in node) << 8
        for label, child in node.items():
            units[base ^ label] = child | 1 << 31 if label == 0 else label
            if label != 0:
                place(child, base ^ label)

    place(trie, 0)
    array = [units.get(i, 0) for i in range((max(units) | 0xFF) + 1)]
    return struct.pack(f"<I{len(array)}I", 4 * len(array), *array) + replacements


charsmap = build_charsmap(rules)
normalizer = normalizers.Precompiled(charsmap)
cases = []
for text in texts:
    normalized = normalizer.normalize_str(text)
    # A model that knows single characters only gives the position of each of them in the original text.
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(set(normalized)))}, merges=[]))
    tok.normalizer = normalizer
    starts = [len(text[:start].encode()) for start, _ in tok.encode(text).offsets]
    cases.append({"text": text, "normalized": normalized, "starts": starts})
with open("tokenizers/hftokenizer/testdata/precompiled_parity.json", "w", encoding="utf-8", newline="\n") as f:
    content = {"charsmap": base64.b64encode(charsmap).decode(), "cases": cases}
    f.write(json.dumps(content, ensure_ascii=False).replace("}, {", "},\n{").replace('"cases": [', '"cases": [\n') + "\n")

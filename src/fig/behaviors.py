"""Read named behavior prompts from Markdown or chat-export headings."""

import re
from pathlib import Path


def load_behaviors(path):
    """Read active prompts; a trailing Deprecated heading ends the active suite."""
    result, title, body = [], None, []

    def append():
        if title is None:
            return
        text = "\n".join(body).strip()
        if not text:
            raise ValueError(f"Behavior {title!r} has no prompt")
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        result.append({"id": slug, "name": title, "behavior": text})

    for line in Path(path).read_text().splitlines():
        if re.fullmatch(r"\s*(?:#{1,6}\s+)?deprecated\s*:\s*|\s*#{1,6}\s+deprecated\s*", line, re.I):
            break
        heading = re.match(r"^(?:#{1,6}\s+|:[a-z_]+:\s+)(.+?)\s*$", line)
        plain = re.match(r"^([A-Z][A-Za-z -]+):\s*$", line)
        if heading or plain:
            append()
            title = (heading or plain).group(1).strip()
            body = []
        elif title is not None:
            body.append(line)
        elif line.strip():
            raise ValueError("Behavior text must start with a named heading")
    append()
    ids = [r["id"] for r in result]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Require at least one behavior and unique heading IDs")
    return result

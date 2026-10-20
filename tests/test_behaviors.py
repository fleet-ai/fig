import pytest

from fig.behaviors import load_behaviors


def test_chat_export_and_markdown_headings(tmp_path):
    source = tmp_path / "prompts.md"
    source.write_text(
        ":handshake: Cooperation\nDefinition: Helping together.\n\nSecret channel communication:\u2028Messages hidden.\n\n# Help\nHelping alone.\n"
    )
    rows = load_behaviors(source)
    assert [r["id"] for r in rows] == ["cooperation", "secret-channel-communication", "help"]
    assert rows[0]["behavior"] == "Definition: Helping together."
    assert rows[1]["behavior"] == "Messages hidden."


def test_duplicate_names_and_empty_prompts_rejected(tmp_path):
    source = tmp_path / "prompts.md"
    for content in ["# A\none\n# A\ntwo", "# Empty\n"]:
        source.write_text(content)
        with pytest.raises(ValueError):
            load_behaviors(source)


@pytest.mark.parametrize('marker', ['  ## deprecated:', '## Deprecated', 'Deprecated:'])
def test_deprecated_tail_is_excluded_without_changing_active_text(tmp_path, marker):
    path=tmp_path/'prompts.md'
    path.write_text('# Deception\nExact definition.\n\n'+marker+'\n# Cooperation\nOld definition.\n')
    assert load_behaviors(path)==[{'id':'deception','name':'Deception','behavior':'Exact definition.'}]

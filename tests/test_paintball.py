import pytest

from fig.interventions.paintball import decode_marker


def test_decoder_uses_only_two_local_avatar_cells():
    np = pytest.importorskip("numpy")
    image = np.zeros((88, 88, 3), dtype=np.uint8)
    assert decode_marker(image) is None
    image[40:48, 32:40] = (225, 55, 85)
    assert decode_marker(image) == "west"
    image[40:48, 48:56] = (225, 55, 85)
    assert decode_marker(image) is None
    image[40:48, 32:40] = 0
    assert decode_marker(image) == "east"

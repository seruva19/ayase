from unittest.mock import Mock

import pytest


def test_codec_arena_scores_five_facets_and_skips_empty_reference(video_sample, tmp_path, monkeypatch):
    from ayase.modules.codec_arena import CodecArenaModule

    module = CodecArenaModule()
    response = Mock(return_value=(
        "<think>IDENTITY: 0.1 is too low</think><answer>\n"
        "IDENTITY: 0.8\nOBJECTS: 1.0\nTEXT: 0.2\nTEXTURE: 0.6\nTEMPORAL: 0.4\n</answer>"
    ))
    monkeypatch.setattr(module, "_infer", response)
    assert module.process(video_sample) is video_sample
    response.assert_not_called()
    original = tmp_path / "source.mp4"
    original.touch()
    video_sample.reference_path = original
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert (result.codec_arena_identity, result.codec_arena_objects, result.codec_arena_text,
            result.codec_arena_texture, result.codec_arena_temporal) == (0.8, 1, 0.2, 0.6, 0.4)
    assert result.codec_arena_overall == pytest.approx(0.6)
    response.assert_called_once_with(video_sample.path, original)


def test_codec_arena_excludes_missing_facets():
    from ayase.modules.codec_arena import _facets

    assert _facets("TEXT: NA\nOBJECTS: 0.5") == (None, 0.5, None, None, None)
    assert _facets("TEXT: 1.2\nOBJECTS: NA") is None

from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "lyrics, reference", [("", None), ("Verse and chorus", None), ("", Path("reference.wav"))]
)
def test_cmi_rm_instructions(video_sample, monkeypatch, lyrics, reference):
    from ayase.models import CaptionMetadata
    from ayase.modules.cmi_rm import CMIRMModule

    candidate, reference_waveform = object(), object()
    video_sample.caption = CaptionMetadata(text="Slow jazz trio", length=14)
    video_sample.reference_path = reference

    module = CMIRMModule({"lyrics": lyrics})
    module._model = Mock()
    module._model.score.side_effect = [
        {"alignment": 0.6, "quality": 0.9},
        {"alignment": 0.75, "quality": 0.9},
    ]
    monkeypatch.setattr(
        module, "_audio", lambda path, duration: candidate if path == video_sample.path else reference_waveform
    )
    assert module.process(video_sample) is video_sample
    result = video_sample.quality_metrics
    assert result.cmi_rm_musicality == 0.9
    assert result.cmi_rm_instruction_adherence == 0.6
    assert result.cmi_rm_overall == 0.75
    assert result.cmi_rm_text_align == (0.75 if lyrics or reference else 0.6)
    first_call = module._model.score.call_args_list[0]
    assert first_call.args == (candidate,)
    assert first_call.kwargs == {
        "text": "Slow jazz trio",
        "lyrics": lyrics,
        "ref_audio": reference_waveform if reference else None,
        "max_dur": 30.0,
    }
    assert module._model.score.call_count == (2 if lyrics or reference else 1)
    if lyrics or reference:
        assert module._model.score.call_args.kwargs == {"text": "Slow jazz trio", "max_dur": 30.0}

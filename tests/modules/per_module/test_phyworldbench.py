"""Offline contract tests for the local PhyWorldBench VLM adaptation."""

import json
from pathlib import Path

import numpy as np

from ayase.models import CaptionMetadata, Sample
from ..conftest import _test_module_basics


def _sample(**metadata):
    return Sample(
        path=Path("mock-video.mp4"),
        is_video=True,
        caption=CaptionMetadata(text="Water flows uphill around a rock", length=32),
        metadata=metadata,
    )


def _mocked_module(response, **config):
    from ayase.modules.phyworldbench import PhyWorldBenchModule

    module = PhyWorldBenchModule(config)
    module.active_backend = "vlm"
    module._sample_frames = lambda path, count: np.zeros((count, 2, 2, 3), dtype=np.uint8)
    module._ask_vlm = lambda frames, prompt: response
    return module


def test_phyworldbench_basics():
    from ayase.modules.phyworldbench import PhyWorldBenchModule

    _test_module_basics(PhyWorldBenchModule, "phyworldbench")


def test_caption_fallback_scores_realism_and_only_active_metric():
    sample = _sample()
    module = _mocked_module('{"Event": "Yes"}')
    prompts = []
    module._ask_vlm = lambda frames, prompt: prompts.append(prompt) or '{"Event": "Yes"}'

    result = module.process(sample)

    assert result is sample
    assert result.quality_metrics.phyworld_realism_score == 1.0
    assert result.quality_metrics.phyworld_anti_physics_adherence is None
    assert "Water flows uphill around a rock" in prompts[0]
    assert "ordinary real-world physics" in prompts[0]
    assert result.metadata["phyworldbench_result"]["mode"] == "realism"


def test_structured_rubric_requires_all_applicable_criteria():
    sample = _sample(
        phyworldbench={
            "Objects": ["a glass", "a table"],
            "Event": "the glass falls onto the table",
            "Key_Standards": ["the glass accelerates downward", "it stops at impact"],
        }
    )
    response = json.dumps(
        {
            "Objects": "Yes",
            "Event": "Yes",
            "Standard_1": "Yes",
            "Standard_2": "No",
        }
    )

    result = _mocked_module(response).process(sample)

    assert result.quality_metrics.phyworld_realism_score == 0.0
    assert result.quality_metrics.phyworld_anti_physics_adherence is None
    assert result.metadata["phyworldbench_result"]["criterion_answers"] == {
        "Objects": "Yes",
        "Event": "Yes",
        "Standard_1": "Yes",
        "Standard_2": "No",
    }


def test_metadata_selects_counterfactual_mode_without_real_physics_prior():
    sample = _sample(
        phyworldbench={
            "anti_physics": True,
            "Event": "water flows uphill around a rock",
            "Key_Standards": ["the flow continues uphill after passing the rock"],
        }
    )
    prompts = []
    module = _mocked_module('{"Event": "Yes", "Standard_1": "Yes"}')
    module._ask_vlm = lambda frames, prompt: prompts.append(prompt) or (
        '{"Event": "Yes", "Standard_1": "Yes"}'
    )

    result = module.process(sample)

    assert result.quality_metrics.phyworld_realism_score is None
    assert result.quality_metrics.phyworld_anti_physics_adherence == 1.0
    assert result.metadata["phyworldbench_result"]["mode"] == "anti_physics"
    assert "counterfactual world" in prompts[0]
    assert "internally consistent" in prompts[0]
    assert "Do not mark an event No merely because it contradicts ordinary real-world physics" in prompts[0]


def test_incomplete_or_unparseable_judgment_does_not_fabricate_score():
    sample = _sample(
        phyworldbench={
            "Event": "the requested event",
            "Key_Standards": ["the event remains consistent over time"],
        }
    )

    result = _mocked_module('{"Event": "Yes", "Standard_1": "unclear"}').process(sample)

    assert result is sample
    assert result.quality_metrics is None


def test_unavailable_backend_and_images_are_noops(image_sample):
    from ayase.modules.phyworldbench import PhyWorldBenchModule

    unavailable = PhyWorldBenchModule()
    sample = _sample()
    assert unavailable.process(sample) is sample
    assert unavailable.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None

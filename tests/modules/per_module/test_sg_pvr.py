"""Offline tests for the adapted SG-PVR local video-judge protocol."""

import json
import sys
from types import SimpleNamespace

import pytest

from ayase.models import CaptionMetadata, QualityMetrics, Sample
from ayase.modules import sg_pvr
from ayase.modules.sg_pvr import SGPVRModule


@pytest.fixture(autouse=True)
def _disable_test_mode(monkeypatch):
    monkeypatch.setattr(SGPVRModule, "_global_test_mode", False)
    monkeypatch.delenv("AYASE_TEST_MODE", raising=False)


def _claims():
    return {
        "claims": [
            {"id": "c1", "claim": "The ball is red."},
            {"id": "c2", "claim": "The ball falls onto the floor."},
        ]
    }


def _graph():
    return {
        "entities": [
            {"id": "e1", "label": "ball", "start_frame": 0, "end_frame": 3},
            {"id": "e2", "label": "floor", "start_frame": 0, "end_frame": 3},
        ],
        "attributes": [
            {"entity_id": "e1", "attribute": "red", "start_frame": 0, "end_frame": 3}
        ],
        "relations": [
            {
                "subject_id": "e1", "predicate": "falls toward", "object_id": "e2",
                "start_frame": 1, "end_frame": 3,
            }
        ],
    }


def _verdict(claim_id, score, start=0, end=3):
    return {
        "claim_id": claim_id, "score": score, "evidence": "Observed in the sampled frames.",
        "start_frame": start, "end_frame": end,
    }


def _responses():
    return [
        json.dumps(_claims()), json.dumps(_graph()),
        json.dumps(_verdict("c1", 1)), json.dumps(_verdict("c2", 0.25, 1, 3)),
    ]


class _FakeVideoPhy:
    active_backend = "vlm"

    def __init__(self, responses, frames=(0, 1, 2, 3)):
        self.responses = iter(responses)
        self.frames = frames
        self.frame_calls = []
        self.calls = []
        self.disposed = False

    def _sample_frames(self, path, num_frames):
        self.frame_calls.append((path, num_frames))
        return self.frames

    def _ask_vlm(self, frames, prompt):
        self.calls.append((frames, prompt))
        try:
            return next(self.responses)
        except StopIteration:
            pytest.fail("Unexpected local VLM call")

    def on_dispose(self):
        self.disposed = True


def _sample(tmp_path, text="A red ball falls onto the floor."):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video decoded by the mocked frame reader")
    caption = CaptionMetadata(text=text, length=len(text)) if text is not None else None
    return Sample(path=video, is_video=True, caption=caption)


def _module(responses, frames=(0, 1, 2, 3), **config):
    module = SGPVRModule({"num_frames": 4, **config})
    judge = _FakeVideoPhy(responses, frames)
    module._judge = judge
    return module, judge


def test_metadata_and_schema():
    assert SGPVRModule.name == "sg_pvr"
    assert SGPVRModule.input_type == "video"
    assert SGPVRModule.metric_groups == {"sg_pvr_score": "alignment"}
    assert SGPVRModule.provenance["sg_pvr_score"] == "adapted"
    assert "2606.11838" in SGPVRModule.sources["sg_pvr_score"]
    assert "sg_pvr_score" in QualityMetrics.model_fields


def test_full_chain_is_grounded_per_claim_and_commits_only_completed_mean(tmp_path):
    sample = _sample(tmp_path)
    sample.quality_metrics = QualityMetrics(niqe=7.25)
    sample.metadata["other"] = {"untouched": True}
    module, judge = _module(_responses())

    assert module.process(sample) is sample
    assert sample.quality_metrics.sg_pvr_score == pytest.approx(0.625)
    assert sample.quality_metrics.niqe == 7.25
    assert sample.metadata["other"] == {"untouched": True}
    trace = sample.metadata["sg_pvr"]
    assert trace["claims"] == _claims()["claims"]
    assert trace["scene_graph"] == _graph()
    assert [item["claim_id"] for item in trace["verifications"]] == ["c1", "c2"]
    assert trace["num_frames"] == 4
    assert judge.frame_calls == [(sample.path, 4)]
    assert len(judge.calls) == 4
    assert all(frames is judge.frames for frames, _ in judge.calls)
    assert sample.caption.text in judge.calls[0][1]
    assert sample.caption.text not in judge.calls[1][1]  # observe video, not the requested caption
    for index, claim in enumerate(_claims()["claims"], start=2):
        prompt = judge.calls[index][1]
        assert json.dumps(claim, separators=(",", ":")) in prompt
        assert json.dumps(_graph(), separators=(",", ":")) in prompt
        assert "video" in prompt.lower()


def test_explicit_prompt_overrides_caption(tmp_path):
    sample = _sample(tmp_path, "caption not selected")
    module, judge = _module(_responses(), prompt="configured prompt")
    module.process(sample)
    assert sample.quality_metrics.sg_pvr_score == pytest.approx(0.625)
    assert '"configured prompt"' in judge.calls[0][1]
    assert "caption not selected" not in judge.calls[0][1]


def test_setup_lazily_delegates_to_videophy_and_disposes(monkeypatch):
    instances = []

    class FakeVideoPhy(_FakeVideoPhy):
        def __init__(self, config):
            super().__init__([])
            self.config = config
            self.setup_called = False
            instances.append(self)

        def setup(self):
            self.setup_called = True

    # The real module (and its cv2/numpy imports and model weights) is not needed.
    fake_module = SimpleNamespace(VideoPhyModule=FakeVideoPhy)
    monkeypatch.setitem(sys.modules, "ayase.modules.vlm_phy", fake_module)
    module = SGPVRModule({"num_frames": 4, "model_name": "local-model", "max_new_tokens": 1200})
    assert module._judge is None
    module.setup()
    assert len(instances) == 1
    assert instances[0].setup_called
    assert instances[0].config["model_name"] == "local-model"
    assert instances[0].config["max_new_tokens"] == 1200
    assert module._judge is instances[0]
    module.on_dispose()
    assert instances[0].disposed
    assert module._judge is None


def test_unavailable_judge_and_test_mode_do_not_infer(tmp_path):
    sample = _sample(tmp_path)
    assert SGPVRModule().process(sample) is sample
    assert sample.quality_metrics is None
    module, judge = _module([], test_mode=True)
    module.setup()
    assert module.process(sample) is sample
    assert not judge.frame_calls and not judge.calls


def test_missing_prompt_video_or_empty_file_skips_all_judge_work(tmp_path):
    module, judge = _module([])
    no_prompt = _sample(tmp_path, text=None)
    blank_prompt = _sample(tmp_path, text="   ")
    image = _sample(tmp_path)
    image.is_video = False
    missing = Sample(
        path=tmp_path / "missing.mp4", is_video=True,
        caption=CaptionMetadata(text="hello", length=5),
    )
    empty_path = tmp_path / "empty.mp4"
    empty_path.touch()
    empty_video = Sample(
        path=empty_path, is_video=True, caption=CaptionMetadata(text="hello", length=5)
    )
    for sample in (no_prompt, blank_prompt, image, missing, empty_video):
        assert module.process(sample) is sample
        assert sample.quality_metrics is None
        assert "sg_pvr" not in sample.metadata
    assert not judge.frame_calls and not judge.calls


@pytest.mark.parametrize("frames", [None, (), (0, 1, 2)])
def test_undecodable_or_incomplete_video_never_calls_the_vlm(tmp_path, frames):
    sample = _sample(tmp_path)
    module, judge = _module([], frames=frames)
    module.process(sample)
    assert sample.quality_metrics is None
    assert len(judge.frame_calls) == 1
    assert not judge.calls


def test_oversized_prompt_skips_before_sampling(tmp_path):
    sample = _sample(tmp_path, "é" * (sg_pvr._MAX_PROMPT_BYTES // 2 + 1))
    module, judge = _module([])
    module.process(sample)
    assert sample.quality_metrics is None
    assert not judge.frame_calls and not judge.calls


@pytest.mark.parametrize(
    "response",
    [
        "",
        "not json",
        '{"claims":',
        'Here is JSON: {"claims":[]}',
        '```json\n{"claims":[]}\n```',
        '{"claims":[]} trailing',
        '[]',
        '{"claims":[],"claims":[]}',
        '{"claims":NaN}',
        '{"claims":Infinity}',
        '{"claims":-Infinity}',
        pytest.param('{"x":"' + "a" * sg_pvr._MAX_JSON_BYTES + '"}', id="oversized-ascii"),
        pytest.param('{"x":"' + "é" * (sg_pvr._MAX_JSON_BYTES // 2) + '"}', id="oversized-utf8"),
    ],
)
def test_strict_json_rejects_invalid_or_oversized_text(response):
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._json_object(response)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"claims": []},
        {"claims": [{"id": "c1", "claim": ""}]},
        {"claims": [{"id": "c1"}]},
        {"claims": [{"id": "c1", "claim": "one", "extra": "x"}]},
        {"claims": [{"id": "c1", "claim": "one"}, {"id": "c1", "claim": "two"}]},
        {"claims": [{"id": "c1", "claim": "same"}, {"id": "c2", "claim": "SAME"}]},
        {"claims": [{"id": f"c{i}", "claim": f"claim {i}"} for i in range(25)]},
        {"claims": [{"id": "c1", "claim": "\ud800"}]},
    ],
)
def test_invalid_claim_structures_are_rejected(payload):
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_claims(json.dumps(payload))


def test_temporal_graph_parser_checks_references_and_inclusive_frame_bounds():
    assert sg_pvr._parse_scene_graph(json.dumps(_graph()), 4) == _graph()
    graph = _graph()
    graph["attributes"][0]["entity_id"] = "unknown"
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_scene_graph(json.dumps(graph), 4)
    graph = _graph()
    graph["relations"][0]["object_id"] = "unknown"
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_scene_graph(json.dumps(graph), 4)
    for start, end in [(-1, 0), (2, 1), (0, 4), (False, 2), (0.0, 2)]:
        graph = _graph()
        graph["entities"][0]["start_frame"] = start
        graph["entities"][0]["end_frame"] = end
        with pytest.raises(sg_pvr._InvalidResponse):
            sg_pvr._parse_scene_graph(json.dumps(graph), 4)
    graph = _graph()
    graph["entities"].append(graph["entities"][0])
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_scene_graph(json.dumps(graph), 4)
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_scene_graph('{"entities":[],"attributes":[],"relations":[]}', 4)


@pytest.mark.parametrize("score", [None, True, False, "0.5", -0.01, 1.01, float("nan"), float("inf")])
def test_verification_rejects_unverified_nonfinite_and_out_of_range_scores(score):
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_verification(json.dumps(_verdict("c1", score)), "c1", 4)


def test_verification_requires_right_id_evidence_and_frame_interval():
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_verification(json.dumps(_verdict("c2", 1)), "c1", 4)
    bad = _verdict("c1", 1)
    del bad["evidence"]
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_verification(json.dumps(bad), "c1", 4)
    bad = _verdict("c1", 1, start=2, end=4)
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_verification(json.dumps(bad), "c1", 4)
    bad = _verdict("c1", 1)
    bad["evidence"] = "  "
    with pytest.raises(sg_pvr._InvalidResponse):
        sg_pvr._parse_verification(json.dumps(bad), "c1", 4)
    assert sg_pvr._parse_verification(json.dumps(_verdict("c1", 0)), "c1", 4)["score"] == 0


@pytest.mark.parametrize(
    ("responses", "expected_calls"),
    [
        (["garbage"], 1),
        ([json.dumps({"claims": []})], 1),
        ([json.dumps(_claims()), "{truncated"], 2),
        ([json.dumps(_claims()), json.dumps({"entities": [], "attributes": [], "relations": []})], 2),
        ([json.dumps(_claims()), json.dumps(_graph()), json.dumps(_verdict("c2", 1))], 3),
        ([json.dumps(_claims()), json.dumps(_graph()), json.dumps(_verdict("c1", 1)), "bad"], 4),
        ([json.dumps(_claims()), json.dumps(_graph()), json.dumps(_verdict("c1", 1)),
          json.dumps(_verdict("c2", None))], 4),
    ],
)
def test_parse_failure_at_any_stage_leaves_no_partial_score_or_trace(tmp_path, responses, expected_calls):
    sample = _sample(tmp_path)
    previous = QualityMetrics(niqe=2.5)
    sample.quality_metrics = previous
    module, judge = _module(responses)
    assert module.process(sample) is sample
    assert sample.quality_metrics is previous
    assert sample.quality_metrics.sg_pvr_score is None
    assert sample.quality_metrics.niqe == 2.5
    assert "sg_pvr" not in sample.metadata
    assert len(judge.calls) == expected_calls

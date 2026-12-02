"""Contracts for CRAVE's independently released inference branches."""

from unittest.mock import Mock

from ..conftest import _test_module_basics


def test_crave_basics():
    from ayase.modules.crave import CRAVEModule
    _test_module_basics(CRAVEModule, "crave")


def test_test_mode_skips_provisioning_and_downloads(monkeypatch):
    from ayase import managed_module
    from ayase.modules import crave

    monkeypatch.setenv("AYASE_TEST_MODE", "1")
    download = Mock(side_effect=AssertionError)
    provision = Mock(side_effect=AssertionError)
    monkeypatch.setattr(crave, "download_model_file", download)
    monkeypatch.setattr(managed_module, "attach_managed_backend", provision)
    module = crave.CRAVEModule()
    module.on_mount()
    module.setup()
    download.assert_not_called()
    provision.assert_not_called()


def test_raw_outputs_without_caption(monkeypatch, video_sample):
    from ayase import _crave_runtime
    from ayase.modules.crave import CRAVEModule

    module = CRAVEModule()
    module._device = "cpu"
    module._branches = dict.fromkeys(["visual", "motion", "local"], (None, None))
    predict = Mock(side_effect=[-0.25, ValueError("unreadable")])
    monkeypatch.setattr(_crave_runtime, "predict_branch", predict)
    video_sample.caption = None
    assert module.process(video_sample) is video_sample
    assert video_sample.quality_metrics.crave_branch_scores == {"visual": -0.25}
    assert video_sample.quality_metrics.crave_score is None
    assert predict.call_count == 2


def test_all_configured_branches_keep_separate_scores(monkeypatch, video_sample):
    from ayase import _crave_runtime
    from ayase.models import CaptionMetadata
    from ayase.modules.crave import CRAVEModule

    module = CRAVEModule()
    module._device = "cpu"
    names = module.config["branches"]
    module._branches = dict.fromkeys(names, (None, None))
    expected = {name: i / 10 for i, name in enumerate(names)}
    monkeypatch.setattr(_crave_runtime, "predict_branch", lambda kind, *args: expected[kind])
    video_sample.caption = CaptionMetadata(text="moving ball", length=11)
    result = module.process(video_sample)
    assert result.quality_metrics.crave_branch_scores == expected
    assert result.quality_metrics.crave_score is None
    assert module.resolved_metric_status("crave_score") == "unimplemented"

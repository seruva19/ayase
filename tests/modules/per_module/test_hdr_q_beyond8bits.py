"""Basic offline contracts for hdr_q_beyond8bits."""

from tests.modules.conftest import _test_module_basics


def test_module_metadata():
    from ayase.pipeline import ModuleRegistry

    module_cls = ModuleRegistry.get_module("hdr_q_beyond8bits")
    assert module_cls is not None
    _test_module_basics(module_cls, "hdr_q_beyond8bits")


def test_unmounted_module_handles_samples(image_sample, video_sample):
    from ayase.pipeline import ModuleRegistry

    module = ModuleRegistry.get_module("hdr_q_beyond8bits")(config={"test_mode": True})
    assert module.process(image_sample) is image_sample
    assert module.process(video_sample) is video_sample


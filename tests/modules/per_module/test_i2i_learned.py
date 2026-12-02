from types import SimpleNamespace

import pytest

from ayase.models import Sample


def test_dinov2_default_and_missing_reference(image_sample):
    from ayase.modules.i2i_learned import I2ILearnedModule

    module = I2ILearnedModule()
    assert module.implementation_status == "implemented"
    assert module.config["dinov2_model"] == "facebook/dinov2-base"
    assert module.models[0]["id"] == module.config["dinov2_model"]
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None


def test_dinov2_compares_cls_and_corresponding_patch_tokens(image_sample):
    import torch

    from ayase.modules.i2i_learned import I2ILearnedModule

    module = I2ILearnedModule({"device": "cpu"})
    module._torch = torch
    module._device = torch.device("cpu")
    tokens = torch.tensor([
        [[1., 0.], [1., 0.], [0., 1.]],
        [[-3., 0.], [2., 0.], [1., 0.]],
    ])

    def processor(images, return_tensors):
        assert len(images) == 2 and return_tensors == "pt"
        return SimpleNamespace(to=lambda device: {"pixel_values": tokens.to(device)})

    module._dinov2_processor = processor
    module._dinov2 = lambda pixel_values: SimpleNamespace(last_hidden_state=pixel_values)
    image_sample.reference_path = image_sample.path
    scores = module.process(image_sample).quality_metrics
    assert scores.i2i_dinov2_cls_similarity == pytest.approx(-1)
    assert scores.i2i_dinov2_patch_similarity == pytest.approx(0.5)


def test_missing_reference_file_is_skipped(tmp_path):
    from ayase.modules.i2i_learned import I2ILearnedModule

    image = tmp_path / "image.png"
    image.touch()
    sample = Sample(path=image, is_video=False, reference_path=tmp_path / "missing.png")
    module = I2ILearnedModule()
    module._torch = object()
    assert module.process(sample) is sample
    assert sample.quality_metrics is None

from tests.modules.conftest import _test_module_basics


def test_dit_reward_requires_head_and_uses_conditioned_features(image_sample, monkeypatch):
    from ayase.modules.dit_reward import DiTRewardModule

    _test_module_basics(DiTRewardModule, "dit_reward")
    module = DiTRewardModule({"instruction": "A blue boat"})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None

    module._head = object()
    features = object()

    def encode(image, prompt):
        assert image.mode == "RGB"
        assert prompt == "A blue boat"
        return features

    def head(value):
        assert value is features
        return 2.25

    monkeypatch.setattr(module, "_features", encode)
    monkeypatch.setattr(module, "_score_head", head)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.dit_reward_score == 2.25

def test_dit_reward_loads_linear_safetensors_head(tmp_path):
    import torch
    from safetensors.torch import save_file

    from ayase.modules.dit_reward import DiTRewardModule

    path = tmp_path / "head.safetensors"
    save_file({"weight": torch.tensor([[2.0, -1.0]]), "bias": torch.tensor([0.25])}, path)
    module = DiTRewardModule()
    module._device = "cpu"
    module._head = module._load_head(path)
    assert module._score_head(torch.tensor([[1.0, 0.5]])) == 1.75

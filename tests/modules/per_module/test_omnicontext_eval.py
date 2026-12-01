from types import SimpleNamespace

from tests.modules.conftest import _test_module_basics


def test_omnicontext_scores_reference_and_dataset_sets(image_sample, monkeypatch, tmp_path):
    from ayase.modules.omnicontext_eval import OmniContextEvalModule

    _test_module_basics(OmniContextEvalModule, "omnicontext_eval")
    module = OmniContextEvalModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics is None
    ref = tmp_path / "reference.png"
    image_sample.reference_path = ref
    requests = []

    def score(paths, prompt):
        requests.append(paths)
        return 0.75

    monkeypatch.setattr(module, "_judge_images", score)
    assert module.process(image_sample) is image_sample
    assert requests == [[ref, image_sample.path]]
    assert image_sample.quality_metrics.omnicontext_subject_consistency == 0.75

    first = image_sample.model_copy(update={"metadata": {"image_set_id": "a"}})
    second = image_sample.model_copy(update={"path": ref, "metadata": {"image_set_id": "a"}})
    single = image_sample.model_copy(update={"metadata": {"image_set_id": "b"}})
    dataset = {}
    module.pipeline = SimpleNamespace(add_dataset_metric=dataset.__setitem__)
    module.post_process([first, second, single])
    assert requests[-1] == [first.path, second.path]
    assert len(requests) == 2
    assert dataset == {"t2is_set_coherence": 0.75}

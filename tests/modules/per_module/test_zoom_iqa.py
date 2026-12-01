from tests.modules.conftest import _test_module_basics


def test_zoom_iqa_two_stage_crop_then_score(image_sample, monkeypatch):
    from ayase.modules.zoom_iqa import ZoomIQAModule

    _test_module_basics(ZoomIQAModule, "zoom_iqa")
    module = ZoomIQAModule({"test_mode": True})
    module.setup()
    assert module.process(image_sample).quality_metrics is None
    module._model = object()
    responses = iter([
        '<answer>{"bbox_2d":[0,0,0.5,0.5],"rating":3,"tool":"crop"}</answer>',
        '<answer>{"bbox_2d":[0,0,0,0],"rating":4,"tool":"final"}</answer>',
    ])
    sizes = []

    def stage(_messages, images):
        sizes.append([image.size for image in images])
        return next(responses)

    monkeypatch.setattr(module, "_stage", stage)
    assert module.process(image_sample) is image_sample
    assert image_sample.quality_metrics.zoom_iqa_score == 75
    assert sizes[1][0] == sizes[0][0]
    assert sizes[1][1] == tuple((size + 1) // 2 for size in sizes[0][0])


def test_zoom_iqa_rejects_bad_box_and_rating():
    from ayase.modules.zoom_iqa import _answer

    assert _answer('<answer>{"bbox_2d":[0.5,0,0.2,1],"tool":"crop"}</answer>') is None
    assert _answer('<answer>{"rating":NaN,"tool":"final"}</answer>') is None

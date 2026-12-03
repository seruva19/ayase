"""Canonical backend selection for object integrity."""

from ..conftest import _test_module_basics
from ayase.modules.object_integrity import ObjectIntegrityModule
from ayase.backend_dependencies import BACKEND_DEPENDENCIES


def test_default_is_managed(video_sample):
    _test_module_basics(ObjectIntegrityModule, "object_integrity")
    mod = ObjectIntegrityModule()
    key, accepted = BACKEND_DEPENDENCIES[mod.name].config_conditions[0]
    assert mod.config[key] in accepted
    assert "mmpose" in accepted and "rtmlib" not in accepted
    assert mod.process(video_sample).quality_metrics is None

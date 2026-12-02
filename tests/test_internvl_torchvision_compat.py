import types


def test_compatibility_module_uses_public_functional(monkeypatch):
    from ayase import _internvl_regression as runtime

    legacy = "torchvision.transforms.functional_tensor"
    public = "torchvision.transforms.functional"
    functional = types.ModuleType(public)
    monkeypatch.setitem(runtime.sys.modules, legacy, types.ModuleType(legacy))

    def fake_import(name):
        if name == legacy:
            raise ModuleNotFoundError(name=name)
        assert name == public
        return functional

    monkeypatch.setattr(runtime.importlib, "import_module", fake_import)
    runtime._ensure_pytorchvideo_torchvision_compat()
    assert runtime.sys.modules[legacy] is functional

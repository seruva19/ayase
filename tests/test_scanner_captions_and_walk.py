"""Caption selection and directory enumeration contracts across input modes."""

from collections import Counter
from pathlib import Path

import pytest

from ayase.cli import _iter_input_samples
from ayase.models import CaptionMetadata, Sample
from ayase.scanner import DatasetScanner, sample_from_path


def inputs(paths):
    return list(_iter_input_samples(paths, recursive=True))


def ambiguous(root):
    media = root / "clip.BMP"
    media.touch()
    txt = media.with_suffix(".TXT")
    txt.write_text("first", encoding="utf-8")
    js = media.with_suffix(".Json")
    js.write_text('{"prompt": "second"}', encoding="utf-8")
    return media, txt, js


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_caption_order(tmp_path, monkeypatch, caplog, order):
    files = ambiguous(tmp_path)
    media, txt, js = files
    for name in ("iterdir", "glob"):
        original = getattr(Path, name)

        def ordered(path, *args, original=original):
            if path == tmp_path:
                return iter(files[i] for i in order)
            return original(path, *args)

        monkeypatch.setattr(Path, name, ordered)

    warnings = []
    for read in (
        lambda: next(DatasetScanner(tmp_path).scan()),
        lambda: sample_from_path(media),
        lambda: inputs([media])[0],
    ):
        caplog.clear()
        sample = read()
        assert sample.is_valid
        assert sample.caption.text == "first"
        assert sample.caption.source_file == txt
        assert sample.metadata["caption_conflict"] == [str(txt), str(js)]
        messages = [r.message for r in caplog.records if r.levelname == "WARNING"]
        assert any("conflict" in msg.lower() and str(txt) in msg for msg in messages)
        warnings.append(messages)
    assert warnings[0] == warnings[1] == warnings[2]


@pytest.mark.parametrize("reverse", [False, True])
def test_extension_case_tie(tmp_path, monkeypatch, reverse):
    media = tmp_path / "clip.bmp"
    media.touch()
    upper, lower = media.with_suffix(".TXT"), media.with_suffix(".txt")
    # Simulate both names even on case-insensitive filesystems.
    entries = [media, upper, lower]
    if reverse:
        entries.reverse()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", lambda self: iter(entries))
        patch.setattr(Path, "is_file", lambda self: True)
        patch.setattr(Path, "read_text", lambda self, **kwargs: self.suffix)
        sample = sample_from_path(media)
    assert sample.caption.text == ".TXT"
    assert sample.caption.source_file.name == upper.name
    assert sample.metadata["caption_conflict"] == [str(upper), str(lower)]


def test_explicit_caption(tmp_path, caplog):
    media, _, _ = ambiguous(tmp_path)
    explicit = CaptionMetadata(text="given", length=5)
    sample = Sample(path=media, is_video=False, caption=explicit)
    assert sample_from_path(sample) is sample
    assert sample.caption == explicit
    assert not caplog.records


def count_walks(monkeypatch, root):
    calls = Counter()
    for name in ("iterdir", "glob"):
        original = getattr(Path, name)

        def counted(path, *args, original=original):
            if path == root or root in path.parents:
                calls[path] += 1
            return original(path, *args)

        monkeypatch.setattr(Path, name, counted)
    return calls


def test_one_walk_and_order(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i:02}.MP4" for i in reversed(range(64))]
    for path in paths:
        path.touch()
        path.with_suffix(".JSON").write_text('{"text": "%s"}' % path.stem)
    calls = count_walks(monkeypatch, tmp_path)
    scanned = list(DatasetScanner(tmp_path).scan())
    assert calls == {tmp_path: 1}
    assert [s.path for s in scanned] == sorted(paths)
    assert all(s.is_video and s.caption.text == s.path.stem for s in scanned)
    calls.clear()
    requested = paths + [paths[5], paths[0]]
    samples = inputs(iter(requested))
    assert calls == {tmp_path: 1}
    assert [s.path for s in samples] == requested
    assert samples == [*reversed(scanned), scanned[-6], scanned[-1]]
    assert samples[0] is not samples[-1]


def test_interleaved_directories(tmp_path, monkeypatch):
    paths = []
    for name in ("a", "b", "c"):
        folder = tmp_path / name
        folder.mkdir()
        media = folder / "clip.bmp"
        media.touch()
        if name != "c":
            media.with_suffix(".txt").write_text(name)
        paths.append(media)
    calls = count_walks(monkeypatch, tmp_path)
    samples = inputs([paths[1], tmp_path, paths[0]])
    assert calls == {p: 1 for p in (tmp_path, *(path.parent for path in paths))}
    assert [s.path for s in samples] == [paths[1], *paths, paths[0]]
    assert [s.caption.text if s.caption else None for s in samples] == ["b", "a", "b", None, "a"]


@pytest.mark.parametrize("failure", ["encoding", "os", "empty"])
def test_fallback(tmp_path, caplog, monkeypatch, failure):
    media, txt, js = ambiguous(tmp_path)
    if failure == "os":
        read = Path.read_text

        def denied(path, *args, **kwargs):
            if path == txt:
                raise PermissionError("denied")
            return read(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", denied)
    else:
        txt.write_bytes(b"\xff" if failure == "encoding" else b" ")
    for read_sample in (
        lambda: sample_from_path(media),
        lambda: next(DatasetScanner(tmp_path).scan()),
        lambda: inputs([media])[0],
    ):
        caplog.clear()
        sample = read_sample()
        assert sample.is_valid
        assert sample.caption.text == "second"
        assert sample.caption.source_file == js
        assert any(
            str(txt) in r.message and "conflict" not in r.message.lower()
            for r in caplog.records if r.levelname == "WARNING"
        )


@pytest.mark.parametrize("content", ["{", '{"other": "ignored"}'])
def test_bad_json(tmp_path, caplog, content):
    path = tmp_path / "clip.bmp"
    path.touch()
    js = path.with_suffix(".json")
    js.write_text(content)
    sample = sample_from_path(path)
    assert sample.caption is None and sample.is_valid
    assert any(str(js) in r.message and r.levelname == "WARNING" for r in caplog.records)


def test_refresh_between_passes(tmp_path):
    path = tmp_path / "clip.bmp"
    path.touch()
    scanner = DatasetScanner(tmp_path)
    for suffix, text in [(".caption", "legacy"), (".txt", "new"), (".txt", "updated")]:
        path.with_suffix(suffix).write_text(text)
        assert inputs([path])[0].caption.text == text
        assert next(scanner.scan()).caption.text == text
        assert sample_from_path(path).caption.text == text


def test_missing_parent_preserves_sample(tmp_path):
    from ayase.pipeline import Pipeline

    sample = Sample(path=tmp_path / "gone" / "a.mp4", is_video=True)
    assert sample_from_path(sample) is sample
    pipeline = Pipeline([], required_fields=["brightness"])
    pipeline.start()
    pipeline.process_sample(sample)
    pipeline.stop()
    field = pipeline.get_run_status()["coverage"]["fields"]["brightness"]
    assert field["reasons"] == {"missing_file": 1}


def test_file_links_and_broken_sidecars(tmp_path):
    media, text = tmp_path / "source", tmp_path / "words"
    media.touch()
    text.write_text("linked")
    video = tmp_path / "a.mp4"
    try:
        video.symlink_to(media)
        (tmp_path / "a.txt").symlink_to(text)
        (tmp_path / "lost.mp4").symlink_to(tmp_path / "absent")
        (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    assert sample_from_path(video).caption.text == "linked"
    found = list(DatasetScanner(tmp_path).scan())
    assert [(s.path, s.caption.text) for s in found] == [(video, "linked")]

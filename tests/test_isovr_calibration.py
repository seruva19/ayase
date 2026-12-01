"""CPU-only checks for Ayase's synthetic intervention pairs."""

import numpy as np
import pytest

from ayase.utils.isovr_interventions import (
    INTERVENTIONS,
    InterventionNotApplicable,
    generate_intervention_pair,
)


@pytest.fixture
def media():
    t, y, x = np.indices((6, 5, 6))
    frames = np.stack((t * 15 + y * 8 + x, t * 9 + x * 7, y * 10 + x * 3, 180 + t), axis=-1).astype(
        np.uint8
    )
    samples = np.arange(200, dtype=np.int16)
    audio = np.stack((samples, -samples), axis=-1)
    return frames, audio


@pytest.mark.parametrize("name", INTERVENTIONS)
def test_pairs_preserve_shape_timing_and_have_no_shared_arrays(name, media):
    frames, audio = media
    original_frames, original_audio = frames.copy(), audio.copy()
    clean, altered = generate_intervention_pair(
        name, frames, 24.0, audio=audio, sample_rate=100, seed=41
    )
    again_clean, again_altered = generate_intervention_pair(
        name, frames, 24.0, audio=audio, sample_rate=100, seed=41
    )

    for clip in (clean, altered):
        assert clip.frames.shape == frames.shape
        assert clip.frames.dtype == frames.dtype
        assert clip.audio.shape == audio.shape
        assert clip.audio.dtype == audio.dtype
        assert clip.fps == 24.0
        assert clip.sample_rate == 100
        assert not np.shares_memory(clip.frames, frames)
        assert not np.shares_memory(clip.audio, audio)
    assert not np.shares_memory(clean.frames, altered.frames)
    assert not np.shares_memory(clean.audio, altered.audio)
    np.testing.assert_array_equal(clean.frames, original_frames)
    np.testing.assert_array_equal(clean.audio, original_audio)
    np.testing.assert_array_equal(clean.frames, again_clean.frames)
    np.testing.assert_array_equal(clean.audio, again_clean.audio)
    np.testing.assert_array_equal(altered.frames, again_altered.frames)
    np.testing.assert_array_equal(altered.audio, again_altered.audio)
    if name == "av_desync":
        np.testing.assert_array_equal(altered.frames, frames)
    else:
        np.testing.assert_array_equal(altered.audio, audio)

    clean.frames[...] = 0
    clean.audio[...] = 0
    np.testing.assert_array_equal(frames, original_frames)
    np.testing.assert_array_equal(audio, original_audio)
    np.testing.assert_array_equal(altered.frames, again_altered.frames)
    np.testing.assert_array_equal(altered.audio, again_altered.audio)


def test_shuffle_reuses_every_frame_and_reversal_reverses(media):
    frames, _ = media
    _, shuffled = generate_intervention_pair("frame_shuffle", frames, 30, seed=7)
    matches = [
        [i for i, original in enumerate(frames) if np.array_equal(frame, original)]
        for frame in shuffled.frames
    ]
    order = [match[0] for match in matches]
    assert sorted(order) == list(range(len(frames)))
    assert order != list(range(len(frames)))
    _, reversed_clip = generate_intervention_pair("reversal", frames, 30)
    np.testing.assert_array_equal(reversed_clip.frames, frames[::-1])


def test_shuffle_always_reorders_two_frames_even_for_identity_draws(media):
    frames, _ = media
    for seed in range(10):
        _, shuffled = generate_intervention_pair("frame_shuffle", frames[:2], 30, seed=seed)
        np.testing.assert_array_equal(shuffled.frames, frames[1::-1])


def test_local_freeze_and_single_duplication_touch_only_selected_slots(media):
    frames, _ = media
    _, frozen = generate_intervention_pair("local_freeze", frames, 30, start=2, length=3)
    expected_freeze = frames.copy()
    expected_freeze[3:5] = frames[2]
    np.testing.assert_array_equal(frozen.frames, expected_freeze)

    _, duplicated = generate_intervention_pair(
        "single_frame_duplication", frames, 30, target_index=4
    )
    expected_duplicate = frames.copy()
    expected_duplicate[4] = frames[3]
    np.testing.assert_array_equal(duplicated.frames, expected_duplicate)
    assert sum(not np.array_equal(a, b) for a, b in zip(frames, duplicated.frames)) == 1


def test_jitter_shifts_each_frame_without_wrapping():
    frame = np.arange(20, dtype=np.uint8).reshape(4, 5)
    frames = np.stack([frame] * 8)
    _, altered = generate_intervention_pair("spatial_jitter", frames, 24, seed=23)
    possible = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            y = np.clip(np.arange(4) - dy, 0, 3)
            x = np.clip(np.arange(5) - dx, 0, 4)
            possible.append(frame[y[:, None], x[None, :]])
    for shifted in altered.frames:
        assert any(np.array_equal(shifted, candidate) for candidate in possible)
        assert not np.array_equal(shifted, frame)


@pytest.mark.parametrize("dtype,peak", [(np.uint8, 255), (np.uint16, 65535), (np.float32, 1)])
def test_blur_is_spatial_and_does_not_mix_frames(dtype, peak):
    frames = np.zeros((2, 5, 5, 1), dtype=dtype)
    frames[0, 2, 2, 0] = peak
    _, altered = generate_intervention_pair("blur", frames, 24, kernel_size=3)
    assert 0 < altered.frames[0, 2, 2, 0] < peak
    assert altered.frames[0, 2, 1, 0] > 0
    assert not altered.frames[1].any()
    assert altered.frames.dtype == dtype


@pytest.mark.parametrize("dtype,maximum", [(np.uint8, 255), (np.uint16, 65535)])
def test_color_shift_applies_channel_offsets_and_preserves_alpha(dtype, maximum):
    frames = np.full((2, 2, 2, 4), maximum // 2, dtype=dtype)
    _, altered = generate_intervention_pair("color_shift", frames, 24, offsets=(0.1, -0.05, 0.02))
    expected = np.rint(
        np.clip(frames[..., :3].astype(float) + np.array([0.1, -0.05, 0.02]) * maximum, 0, maximum)
    ).astype(dtype)
    np.testing.assert_array_equal(altered.frames[..., :3], expected)
    np.testing.assert_array_equal(altered.frames[..., 3], frames[..., 3])


def test_float_color_shift_clips_and_preserves_alpha():
    frames = np.array([[[[0.95, 0.02, 0.5, 0.7]]]], dtype=np.float32)
    _, altered = generate_intervention_pair("color_shift", frames, 24, offsets=(0.1, -0.1, 0.2))
    np.testing.assert_allclose(altered.frames[0, 0, 0], [1.0, 0.0, 0.7, 0.7], atol=1e-6)
    assert altered.frames.dtype == np.float32


@pytest.mark.parametrize("shift,expected", [(0.2, [0, 0, 1, 2, 3]), (-0.2, [3, 4, 5, 0, 0])])
def test_desync_pads_signed_pcm_without_changing_video(shift, expected):
    frames = np.zeros((3, 2, 2, 3), dtype=np.uint8)
    audio = np.arange(1, 6, dtype=np.int16)
    _, altered = generate_intervention_pair(
        "av_desync", frames, 24, audio=audio, sample_rate=10, shift_seconds=shift
    )
    np.testing.assert_array_equal(altered.frames, frames)
    np.testing.assert_array_equal(altered.audio, expected)


def test_desync_uses_pcm_silence_for_unsigned_multichannel_audio():
    frames = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    audio = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.uint8)
    _, altered = generate_intervention_pair(
        "av_desync", frames, 24, audio=audio, sample_rate=10, shift_seconds=0.1
    )
    np.testing.assert_array_equal(altered.audio, [[128, 128], [10, 20], [30, 40]])


def test_rejects_audio_desync_when_audio_is_absent(media):
    frames, _ = media
    with pytest.raises(InterventionNotApplicable, match="requires an audio track"):
        generate_intervention_pair("av_desync", frames, 24)


@pytest.mark.parametrize(
    "name,parameters,match",
    [
        ("local_freeze", {"start": -1}, "start"),
        ("local_freeze", {"length": 1}, "length"),
        ("local_freeze", {"start": 5, "length": 2}, "fit"),
        ("spatial_jitter", {"max_shift": 0}, "max_shift"),
        ("blur", {"kernel_size": 4}, "odd"),
        ("color_shift", {"offsets": (0.1, float("nan"), 0.2)}, "offsets"),
        ("color_shift", {"offsets": (0, 0, 0)}, "nonzero"),
        ("single_frame_duplication", {"target_index": 0}, "target_index"),
        ("single_frame_duplication", {"target_index": 6}, "target_index"),
        ("av_desync", {"shift_seconds": 0}, "one sample"),
        ("av_desync", {"shift_seconds": 2}, "shorter"),
    ],
)
def test_invalid_intervention_parameters_are_rejected(name, parameters, match, media):
    frames, audio = media
    with pytest.raises(ValueError, match=match):
        generate_intervention_pair(name, frames, 24, audio=audio, sample_rate=100, **parameters)


def test_invalid_common_inputs_are_rejected(media):
    frames, audio = media
    with pytest.raises(ValueError, match="unknown intervention"):
        generate_intervention_pair("unknown", frames, 24)
    for fps in (0, -1, float("nan"), float("inf"), 10**1000):
        with pytest.raises(ValueError, match="fps"):
            generate_intervention_pair("reversal", frames, fps)
    with pytest.raises(ValueError, match="seed"):
        generate_intervention_pair("reversal", frames, 24, seed=-1)
    with pytest.raises(ValueError, match="sample_rate"):
        generate_intervention_pair("reversal", frames, 24, audio=audio)
    with pytest.raises(ValueError, match="sample_rate requires audio"):
        generate_intervention_pair("reversal", frames, 24, sample_rate=100)
    with pytest.raises(ValueError, match="dtype"):
        generate_intervention_pair("reversal", frames.astype(np.int32), 24)
    with pytest.raises(ValueError, match="finite and in"):
        generate_intervention_pair("reversal", frames.astype(np.float32), 24)
    with pytest.raises(ValueError, match="non-empty"):
        generate_intervention_pair("reversal", frames[:0], 24)
    with pytest.raises(TypeError, match="unexpected keyword"):
        generate_intervention_pair("reversal", frames, 24, typo=1)


@pytest.mark.parametrize(
    "name", ["frame_shuffle", "reversal", "local_freeze", "single_frame_duplication"]
)
def test_temporal_operations_require_at_least_two_frames(name):
    frames = np.zeros((1, 3, 3, 3), dtype=np.uint8)
    with pytest.raises(InterventionNotApplicable, match="at least two frames"):
        generate_intervention_pair(name, frames, 24)


def test_spatial_and_color_inapplicability_are_clear():
    with pytest.raises(InterventionNotApplicable, match="spatial dimension"):
        generate_intervention_pair("spatial_jitter", np.zeros((2, 1, 1), dtype=np.uint8), 24)
    with pytest.raises(InterventionNotApplicable, match="three or four"):
        generate_intervention_pair("color_shift", np.zeros((2, 2, 2), dtype=np.uint8), 24)

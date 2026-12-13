"""Tests of linear stars-only images: preview stretch, image type and the window."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication

from support import (
    LARGE_SCENE,
    SMALL_SCENE,
    catalog_starfield,
    linear_catalog_starfield,
    linear_starfield,
    starfield,
    tsp,
)

# ----- stretch ---------------------------------------------------------------------------


@pytest.mark.parametrize("midtone", [0.5, 0.1, 0.0064, tsp.PREVIEW_MIDTONE_MIN])
def test_mtf_keeps_black_and_white_and_maps_the_midtone_to_half(midtone):
    assert tsp.mtf(np.array([0.0, midtone, 1.0]), midtone) == pytest.approx([0.0, 0.5, 1.0])


def test_mtf_with_balance_one_half_leaves_values_unchanged():
    values = np.linspace(0.0, 1.0, 101)
    assert np.allclose(tsp.mtf(values, 0.5), values, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("midtone", [0.3, 0.0064, tsp.PREVIEW_MIDTONE_MIN])
def test_inverse_mtf_undoes_mtf(midtone):
    values = np.random.default_rng(1).uniform(0.0, 1.0, 10_000)
    values[:3] = (0.0, 1e-7, 1.0)
    assert np.allclose(tsp.inverse_mtf(tsp.mtf(values, midtone), midtone), values, rtol=1e-9, atol=1e-12)


def test_stretch_image_matches_mtf_across_row_blocks():
    image = linear_starfield(*SMALL_SCENE)
    assert image.shape[0] > tsp.STRETCH_BLOCK_ROWS
    stretched = tsp.stretch_image(image, 0.01)
    assert stretched.dtype == np.float32
    assert np.array_equal(stretched, tsp.mtf(image, 0.01).astype(np.float32))


def test_preview_stretch_strength_runs_from_no_stretch_to_the_strongest():
    assert tsp.preview_stretch_midtone(0.0) == pytest.approx(0.5)
    assert tsp.preview_stretch_midtone(100.0) == pytest.approx(tsp.PREVIEW_MIDTONE_MIN)
    midtones = [tsp.preview_stretch_midtone(strength) for strength in range(0, 101, 5)]
    assert all(later < earlier for earlier, later in zip(midtones, midtones[1:]))
    for strength in (0.0, 12.0, 51.0, 100.0):
        assert tsp.preview_stretch_strength(tsp.preview_stretch_midtone(strength)) == pytest.approx(strength)
    # Balances outside the range give its ends.
    assert tsp.preview_stretch_strength(0.9) == 0.0
    assert tsp.preview_stretch_strength(1e-9) == 100.0


# ----- image type ------------------------------------------------------------------------

LINEAR_SCENES = {
    "sparse": lambda: linear_starfield(*LARGE_SCENE),
    "dense": lambda: linear_starfield(*SMALL_SCENE),
    "dense-bright": lambda: linear_catalog_starfield(*SMALL_SCENE)[0],
}


@pytest.mark.parametrize("scene", LINEAR_SCENES.values(), ids=LINEAR_SCENES.keys())
def test_linear_star_fields_look_linear(scene):
    assert tsp.looks_linear(tsp.star_pixel_levels(scene()))


@pytest.mark.parametrize(
    "image",
    [starfield(*SMALL_SCENE), catalog_starfield(*SMALL_SCENE)[0]],
    ids=["stars-only", "with-nebula"],
)
def test_stretched_images_do_not_look_linear(image):
    levels = tsp.star_pixel_levels(image)
    assert not tsp.looks_linear(levels)
    assert tsp.automatic_midtone(levels) == 0.5


@pytest.mark.parametrize("scene", LINEAR_SCENES.values(), ids=LINEAR_SCENES.keys())
def test_automatic_stretch_lifts_the_star_pixel_level_to_the_target(scene):
    levels = tsp.star_pixel_levels(scene())
    midtone = tsp.automatic_midtone(levels)
    assert tsp.PREVIEW_MIDTONE_MIN < midtone < 0.5
    assert tsp.mtf(levels.stretch, midtone) == pytest.approx(tsp.PREVIEW_STRETCH_TARGET)


def test_automatic_stretch_does_not_depend_on_how_many_stars_there_are():
    dense = tsp.automatic_midtone(tsp.star_pixel_levels(linear_starfield(*SMALL_SCENE)))
    sparse = tsp.automatic_midtone(tsp.star_pixel_levels(linear_starfield(*LARGE_SCENE)))
    assert tsp.preview_stretch_strength(sparse) == pytest.approx(
        tsp.preview_stretch_strength(dense), abs=2.0
    )


def test_an_image_without_star_pixels_is_measured_over_all_its_pixels():
    flat = np.full((60, 80, 3), 0.002, dtype=np.float32)
    levels = tsp.star_pixel_levels(flat)
    assert levels.stretch == pytest.approx(0.002) and levels.linear_guess == pytest.approx(0.002)


# ----- spikes on linear data -------------------------------------------------------------

# Size in image selection that gives a few dozen stars of the synthetic
# linear field spikes. Its stretched stars are smaller than the default
# minimum diameter.
LINEAR_SELECTION = {"min_diameter": 18.0, "feather": 3.0}


@pytest.fixture(scope="module")
def linear_render():
    """A linear field, its preview stretch, and spikes drawn on the stretch."""
    linear = linear_starfield(*SMALL_SCENE)
    midtone = tsp.automatic_midtone(tsp.star_pixel_levels(linear))
    stretched = tsp.stretch_image(linear, midtone)
    stars = tsp.DetectedStars(stretched)
    weights = stars.selection_weights(**LINEAR_SELECTION)
    result, _selection = tsp.render_spikes(
        stretched, stars, weights, strength=0.75, length=150.0, width=2.0, angle=0.0
    )
    return linear, stretched, result, midtone


def test_spikes_to_linear_returns_untouched_pixels_exactly(linear_render):
    linear, stretched, result, midtone = linear_render
    output = tsp.spikes_to_linear(linear, stretched, result, midtone)
    untouched = np.all(result == stretched, axis=2)
    assert untouched.mean() > 0.5
    assert np.array_equal(output[untouched], linear[untouched])
    assert np.all(output >= linear)
    assert not np.array_equal(output, linear)


def test_stretching_the_linear_result_gives_the_previewed_spikes(linear_render):
    linear, stretched, result, midtone = linear_render
    output = tsp.spikes_to_linear(linear, stretched, result, midtone)
    assert np.allclose(tsp.mtf(output, midtone), result, rtol=0.0, atol=2e-5)


def test_spike_light_is_small_in_linear_units(linear_render):
    linear, stretched, result, midtone = linear_render
    added = tsp.spikes_to_linear(linear, stretched, result, midtone) - linear
    # Away from the stars, the spikes stretched to visible levels are faint
    # linear light: far less than they add to the stretched view.
    faint = linear.max(axis=2) < 1e-3
    assert added[faint].max() < 0.5 * (result - stretched)[faint].max()
    assert added[faint].max() > 0.0


# ----- window ----------------------------------------------------------------------------


@pytest.fixture
def linear_window(open_window):
    """A window on a linear stars-only image, with stars selected for spikes."""
    driver = open_window(linear=True)
    driver.window.min_diameter_control.setValue(LINEAR_SELECTION["min_diameter"])
    driver.window.feather_control.setValue(LINEAR_SELECTION["feather"])
    driver.refresh_preview()
    assert driver.window.selection_count_label.text() != "0 stars selected"
    return driver


def push(driver) -> np.ndarray:
    """Push to the fake Siril and return the pushed image as Siril holds it."""
    driver.siril.pushed = None
    driver.window.push_to_siril()
    assert driver.wait_until(lambda: driver.siril.pushed is not None, timeout=120)
    return driver.siril.pushed


def expected_push(window) -> np.ndarray:
    """The full-resolution result for the window's settings, as sent to Siril."""
    parameters = window.spike_parameters()
    star_source = parameters.pop("star_source")
    stars = window.worker._star_sources[star_source]
    weights = stars.selection_weights(**parameters.pop("selection"))
    result, _selection = tsp.render_spikes(window.working_full, stars, weights, **parameters)
    if window.working_midtone is not None:
        result = tsp.spikes_to_linear(
            window.base_full, window.working_full, result, window.working_midtone
        )
    output = tsp.apply_effect_delta(window.raw_hwc, window.base_full, result, window.scale)
    return tsp.restore_layout(np.flipud(output), window.layout)


def preview_stretch_visible(window) -> bool:
    return window.image_form.isRowVisible(window.preview_stretch_control)


def wait_for_new_preview(driver) -> None:
    """
    Wait until a pending Preview stretch is applied and the preview of the
    resulting working image has arrived.
    """
    window = driver.window
    assert driver.wait_until(lambda: not window.stretch_timer.isActive())
    assert driver.wait_until(
        lambda: not window.timer.isActive()
        and window._preview_job_id in driver.previews
        and window.worker._star_image is window.working_full
    ), "no preview of the new working image"


@pytest.mark.parametrize("scene_size", [SMALL_SCENE, LARGE_SCENE], ids=["preview-full-size", "preview-reduced"])
def test_linear_image_opens_with_the_automatic_preview_stretch(open_window, scene_size):
    driver = open_window(scene_size, linear=True)
    window = driver.window
    assert window.image_type() == "linear"
    assert preview_stretch_visible(window)
    automatic = round(
        tsp.preview_stretch_strength(
            tsp.automatic_midtone(tsp.star_pixel_levels(window.base_full))
        )
    )
    assert window.preview_stretch_control.value() == automatic
    midtone = tsp.preview_stretch_midtone(automatic)
    assert window.working_midtone == midtone
    assert np.array_equal(window.working_full, tsp.stretch_image(window.base_full, midtone))
    # The preview, and the original it is compared with, show the stretch.
    expected_base = tsp.resize_preview(window.working_full, window._preview_resolution)
    assert np.array_equal(window.preview_base, expected_base)
    assert f"mtf 0 {midtone:.5f} 1" in window.preview_midtone_label.text()
    assert window.input_note.text() == "Use a linear stars-only image."


def test_stretched_image_opens_without_a_preview_stretch(driver):
    window = driver.window
    assert window.image_type() == "stretched"
    assert not preview_stretch_visible(window)
    assert window.working_full is window.base_full
    assert window.working_midtone is None
    assert window.input_note.text() == "Use a stretched (non-linear) stars-only image."


def test_send_adds_the_spikes_to_the_linear_data(linear_window):
    window = linear_window.window
    pushed = push(linear_window)
    assert np.array_equal(pushed, expected_push(window))
    assert linear_window.siril.undo_labels == ["Star spikes"]
    scene = linear_window.siril.data
    untouched = np.all(pushed == scene, axis=2)
    assert untouched.mean() > 0.5
    assert np.all(pushed >= scene)
    # Stretched with the preview stretch, the result shows the previewed
    # spikes: far brighter than the linear light they add.
    added = (pushed - scene).max()
    shown = (tsp.mtf(pushed, window.working_midtone) - tsp.mtf(scene, window.working_midtone)).max()
    assert 0.0 < added < shown


def test_changing_the_preview_stretch_measures_the_stars_again(linear_window):
    window = linear_window.window
    first_image = window.working_full
    first_stars = window.worker._star_sources["image"]
    stronger = window.preview_stretch_control.value() + 15.0
    window.preview_stretch_control.setValue(stronger)
    # The full-resolution stretch waits for the slider to settle.
    assert window.stretch_timer.isActive()
    assert window.working_full is first_image
    wait_for_new_preview(linear_window)
    assert window.working_full is not first_image
    assert window.working_midtone == tsp.preview_stretch_midtone(stronger)
    assert window.worker._star_sources["image"] is not first_stars
    assert f"{window.working_midtone:.5f}" in window.preview_midtone_label.text()
    assert np.array_equal(push(linear_window), expected_push(window))


def test_send_applies_a_preview_stretch_still_settling(linear_window):
    window = linear_window.window
    stronger = window.preview_stretch_control.value() + 10.0
    window.preview_stretch_control.setValue(stronger)
    assert window.stretch_timer.isActive()
    pushed = push(linear_window)
    assert window.working_midtone == tsp.preview_stretch_midtone(stronger)
    assert np.array_equal(pushed, expected_push(window))


def test_choosing_stretched_draws_spikes_on_the_image_itself(linear_window):
    window = linear_window.window
    linear_window.select_combo_data(window.image_type_combo, "stretched")
    assert not preview_stretch_visible(window)
    assert window.working_full is window.base_full
    assert window.working_midtone is None
    assert window.input_note.text() == "Use a stretched (non-linear) stars-only image."
    wait_for_new_preview(linear_window)
    assert np.array_equal(push(linear_window), expected_push(window))

    linear_window.select_combo_data(window.image_type_combo, "linear")
    assert preview_stretch_visible(window)
    assert window.working_midtone == window.preview_midtone()


def test_choosing_linear_shows_the_preview_stretch_at_once_with_the_original(driver):
    window = driver.window
    driver.window.show_original_button.setChecked(True)
    driver.select_combo_data(window.image_type_combo, "linear")
    assert window.working_midtone is not None
    assert driver.shows(window._original_image)
    assert np.array_equal(
        driver.window.preview_base,
        tsp.resize_preview(window.working_full, window._preview_resolution),
    )


def test_image_type_and_preview_stretch_are_not_saved(open_window):
    first = open_window(linear=True)
    window = first.window
    automatic = window.preview_stretch_control.value()
    window.preview_stretch_control.setValue(automatic + 20.0)
    window.save_settings_button.click()
    first.process_events()
    assert "image_type" not in window.saved_settings
    assert all("stretch" not in key for key in window.saved_settings)
    # Resetting the settings leaves the image's own controls alone.
    window.reset_button.click()
    window.reset_saved_button.click()
    first.process_events()
    assert window.image_type() == "linear"
    assert window.preview_stretch_control.value() == automatic + 20.0
    window.close()

    second = open_window(linear=True)
    assert second.window.preview_stretch_control.value() == automatic


def test_double_click_resets_the_preview_stretch_to_the_automatic_value(linear_window):
    window = linear_window.window
    control = window.preview_stretch_control
    automatic = control.value()
    assert (
        f"Double-click the slider to reset it to the automatic value, {automatic:.0f}%."
        in control.slider.toolTip()
    )
    control.setValue(automatic + 25.0)
    slider = control.slider
    position = QPointF(slider.width() / 2.0, slider.height() / 2.0)
    event = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        position,
        slider.mapToGlobal(position),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(slider, event)
    linear_window.process_events()
    assert control.value() == automatic


def test_catalog_brightness_on_a_linear_image(open_window):
    driver = open_window(catalog={}, linear=True)
    window = driver.window
    assert window.image_type() == "linear"
    assert window.star_source() == "catalog"
    assert window.catalog_unavailable_reason is None
    assert window.input_note.text() == "Use a linear, plate-solved stars-only image."
    stars = window.worker._star_sources["catalog"]
    assert not stars.flipped
    selected = int(np.count_nonzero(stars.selection_weights(10.0, 0.5) > tsp.SELECTION_EPSILON))
    assert selected > 0
    assert window.selection_count_label.text() == f"{selected} stars selected"
    assert np.array_equal(push(driver), expected_push(window))


def test_new_preview_stretch_reuses_the_catalog_search(open_window):
    driver = open_window(catalog={}, linear=True)
    window = driver.window
    searches = sum(1 for command in driver.siril.commands if command[0].startswith("@"))
    window.preview_stretch_control.setValue(window.preview_stretch_control.value() + 10.0)
    wait_for_new_preview(driver)
    assert window.worker._star_sources["catalog"].rows.size > 0
    assert sum(1 for command in driver.siril.commands if command[0].startswith("@")) == searches

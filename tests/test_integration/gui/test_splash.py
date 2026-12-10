"""GUI tests: the start-up splash screen, which shows the version and what is loading."""

import numpy as np

import raycrafter
from raycrafter.gui import splash
from raycrafter.gui.compile_notice import CompileNotice, announce_numba_compilation


def test_the_picture_of_the_bench_ships_with_the_package():
    assert splash.PICTURE.is_file()


def test_splash_picture_is_the_bench_with_a_card_and_a_status_band(application):
    plain = splash.draw_splash("0.0.1")
    assert plain.width() == splash.SPLASH_WIDTH_PX and plain.height() > 300
    sharp = splash.draw_splash("0.0.1", device_pixel_ratio=2.0)
    assert sharp.width() == 2 * splash.SPLASH_WIDTH_PX and sharp.devicePixelRatio() == 2.0
    # a different version is a different card
    other = splash.draw_splash("9.9.9")
    assert not np.array_equal(
        _pixels(plain.toImage().convertToFormat(plain.toImage().Format.Format_RGB32)),
        _pixels(other.toImage().convertToFormat(other.toImage().Format.Format_RGB32)),
    )


def _pixels(image):
    pointer = image.constBits()
    pointer.setsize(image.sizeInBytes())
    return np.frombuffer(pointer, dtype=np.uint8).copy()


def test_progress_prints_and_shows_each_step_on_the_splash(application, capsys):
    progress = splash.StartupProgress(raycrafter.__version__)
    progress.message("before the splash")  # only printed
    progress.show()
    try:
        progress.message("Loading the optics library (Optiland)...")
        assert progress.splash.message() == "Loading the optics library (Optiland)..."
    finally:
        progress.splash.close()
    out = capsys.readouterr().out
    assert "before the splash" in out and "Loading the optics library" in out


def test_progress_finish_closes_the_splash(application):
    from PyQt6.QtWidgets import QWidget

    progress = splash.StartupProgress("0.0.1")
    progress.show()
    window = QWidget()
    progress.finish(window)
    assert progress.splash is None
    progress.message("after")  # prints only; nothing to show on


def test_numba_compile_message_goes_to_the_splash_too():
    from numba import njit

    @njit
    def add_three(value):
        return value + 3

    heard = []
    with announce_numba_compilation(heard.append):
        add_three(1.0)
    assert heard == [CompileNotice.MESSAGE]


def test_bringing_the_application_to_the_front_never_fails(application):
    splash.activate_application()  # macOS: the system's call; elsewhere nothing

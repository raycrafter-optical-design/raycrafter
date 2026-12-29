"""The 3D view: the bench's lenses, rays and planes, which can be turned round (#52).

Shown by the 3D button, docked in place of the middle and right plots
(``raycrafter.gui.docked_views``, #499). It draws the scene that ``raycrafter.core.scene`` builds
(the same one the HTML report shows) with ``pyqtgraph.opengl``, and holds nothing of its
own but the camera. The main window gives it a new scene once changes have settled, never
during a drag; the camera stays where the user put it.

The axis runs left to right on screen, as in the side view: the bench's (x, y, z) are drawn
at OpenGL's (z, x, y), whose third axis is up (``to_view``).

The camera is a turntable: it goes round and up and down, but OpenGL's up stays up on
screen. A design folded upwards (a periscope) is then taller than it is wide whatever the
angle, and would fill a wide window badly. So the opening view (``DEFAULT_VIEW``) lays such
a design on its side, turning it a quarter turn about the optical axis (``lying``); the
named views (Side, Top, End) always show it upright, as their names say.
"""

from __future__ import annotations

import itertools

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QResizeEvent, QVector3D
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.scene import (
    APERTURE,
    AXIS,
    DETECTOR,
    LENS,
    MIRROR,
    MOUNT,
    OBSTRUCTION,
    PLANE,
    RAYS,
    STANDARD_VIEWS,
    Scene,
    SceneObject,
)
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, CONTROL_GAP_PX, rounded_button
from raycrafter.gui.tool_icons import attach_icon, detach_icon

DEFAULT_VIEW = "3D"
DETACH_TIP = "Detach: show the 3D view in its own window"
ATTACH_TIP = "Attach: put the 3D view back in the main window"
ICON_BUTTON_EXTRA_WIDTH_PX = 6  # the icon button is a little wider than it is high
FIELD_OF_VIEW_DEG = 30.0  # horizontal; narrow, so that a long bench is not much distorted
FIT_MARGIN = 1.08  # room left round the scene when a view is chosen
OBLIQUE_MIN_TURN_DEG = 20.0  # least turn from the side view that still looks 3D
OBLIQUE_MIN_ELEVATION_DEG = 15.0
LONG_SIDE_MAX_TURN_DEG = 60.0  # how far the scene's long side may turn from across the window
LINE_WIDTH_PX = {
    LENS: 1.5,
    APERTURE: 1.5,
    MIRROR: 1.5,
    OBSTRUCTION: 1.0,
    MOUNT: 0.8,
    DETECTOR: 2.0,
    RAYS: 1.2,
    PLANE: 1.5,
    AXIS: 1.0,
}
# Lines are drawn first, and the translucent meshes are then blended over them. The meshes
# ignore depth: otherwise whichever surface happened to be drawn first would hide the rays and
# lenses behind it, as glass should not.
LINE_DRAW_ORDER = 0
MESH_DRAW_ORDER = 1
MESH_GL_OPTIONS = {
    GL.GL_DEPTH_TEST: False,
    GL.GL_BLEND: True,
    GL.GL_CULL_FACE: False,
    "glBlendFuncSeparate": (
        GL.GL_SRC_ALPHA,
        GL.GL_ONE_MINUS_SRC_ALPHA,
        GL.GL_ONE,
        GL.GL_ONE_MINUS_SRC_ALPHA,
    ),
}


class PanningGLView(gl.GLViewWidget):
    """pyqtgraph's view, where Shift-drag (as well as Ctrl-drag) pans in the screen's plane."""

    interacted = pyqtSignal()  # the user moved the camera by hand
    resized = pyqtSignal()  # the drawing area has its new size (OpenGL's own resize)

    def resizeGL(self, width: int, height: int) -> None:
        super().resizeGL(width, height)
        self.resized.emit()

    def mousePressEvent(self, event) -> None:
        self.interacted.emit()
        super().mousePressEvent(event)

    def wheelEvent(self, event) -> None:
        self.interacted.emit()
        super().wheelEvent(event)

    def keyPressEvent(self, event) -> None:
        """Leave the keys that pyqtgraph does not use to the window: Escape attaches a detached
        view again, also once its picture has been clicked. pyqtgraph would swallow them."""
        super().keyPressEvent(event)
        if event.key() not in self.noRepeatKeys:
            event.ignore()

    def mouseMoveEvent(self, event) -> None:
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if shift and event.buttons() == Qt.MouseButton.LeftButton:
            position = event.position()
            if not hasattr(self, "mousePos"):
                self.mousePos = position
            difference = position - self.mousePos
            self.mousePos = position
            self.pan(difference.x(), difference.y(), 0, relative="view")
        else:
            super().mouseMoveEvent(event)


class View3D(QWidget):
    """A ``Scene`` drawn in 3D, with buttons for the standard views.

    At the top right is the button that detaches the view to a window of its own, or attaches
    it again. It only asks (``detach_toggled``); ``gui.docked_views`` moves the view and then
    says which it is (``set_detached``).

    Parameters
    ----------
    parent : QWidget, optional
        The widget it is docked in.
    """

    detach_toggled = pyqtSignal()  # the detach (or attach) button was pressed

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene: Scene | None = None
        self.lying = False  # drawn turned a quarter turn about the axis (see module docstring)
        self.scene_items: list = []

        self.fit_on_resize = False  # until the user moves the camera, a resize refits the scene
        self.gl_view = PanningGLView()
        self.gl_view.installEventFilter(self)
        self.gl_view.resized.connect(self._refit_if_untouched)
        self.gl_view.interacted.connect(self._stop_refitting)
        self.gl_view.setBackgroundColor(palette.PAPER)
        self.gl_view.opts["fov"] = FIELD_OF_VIEW_DEG

        buttons = QHBoxLayout()
        self.view_buttons: dict[str, QPushButton] = {}
        buttons.setSpacing(CONTROL_GAP_PX)
        for name in STANDARD_VIEWS:
            button = rounded_button(name)
            button.setProperty("plain", True)
            button.clicked.connect(lambda _checked=False, name=name: self.set_view(name))
            buttons.addWidget(button)
            self.view_buttons[name] = button
        buttons.addStretch(1)
        self.detach_button = rounded_button()
        self.detach_button.setProperty("plain", True)
        self.detach_button.setProperty("icononly", True)
        self.detach_button.setFixedWidth(BOX_HEIGHT_PX + ICON_BUTTON_EXTRA_WIDTH_PX)
        self.detach_button.clicked.connect(lambda _checked=False: self.detach_toggled.emit())
        self.set_detached(False)
        buttons.addWidget(self.detach_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)  # aligned with the plots beside it
        layout.addLayout(buttons)
        layout.addWidget(self.gl_view, stretch=1)

    def set_detached(self, detached: bool) -> None:
        """Show the button that attaches the view again (``detached``), or that detaches it."""
        tip = ATTACH_TIP if detached else DETACH_TIP
        self.detach_button.setIcon(attach_icon() if detached else detach_icon())
        self.detach_button.setToolTip(tip)
        self.detach_button.setAccessibleName(tip)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Leave out the last of the views' buttons where there is no room for their names, as
        beside an instrument's panel in a small window."""
        super().resizeEvent(event)
        room_px = self.width() - self.detach_button.width()
        for button in self.view_buttons.values():
            button.ensurePolished()  # until then its font is not the style sheet's
            room_px -= CONTROL_GAP_PX + button.sizeHint().width()
            button.setVisible(room_px >= 0)

    def show_scene(self, scene: Scene) -> None:
        """Replace what is drawn. The first scene is fitted to the window."""
        first = self.scene is None
        self.scene = scene
        if first or self.fit_on_resize:
            self.lying = is_tall(scene)  # the opening view; kept once the user moves
        self._draw()
        if first:
            self.set_view(DEFAULT_VIEW)
            self.fit_on_resize = True  # the window may not have its final size yet
        else:
            # The first scene can be smaller or bigger than the bench that settles after it
            # (autofocus, traced rays): until the user moves the camera, keep it all in view.
            self._refit_if_untouched()

    def _draw(self) -> None:
        """Replace the drawn items by the scene's, upright or lying as ``lying`` says."""
        assert self.scene is not None  # only called once there is a scene
        for item in self.scene_items:
            self.gl_view.removeItem(item)
        self.scene_items = [
            item for part in self.scene.objects for item in gl_items(part, self.lying)
        ]
        for item in self.scene_items:
            self.gl_view.addItem(item)

    def frame_next_scene(self) -> None:
        """Give the next scene the opening view (a different design is coming), as if the
        user had not moved the camera."""
        self.fit_on_resize = True

    def _refit_if_untouched(self) -> None:
        if self.fit_on_resize and self.scene is not None:
            self.set_view(DEFAULT_VIEW)

    def _stop_refitting(self) -> None:
        self.fit_on_resize = False

    def eventFilter(self, watched, event) -> bool:
        """Until the user has moved the camera, keep the opening view fitted to the drawing
        area. It is the drawing area's own size that counts, and the layout sets that after
        this widget's: at start-up the first fit is made for a stand-in size."""
        if watched is self.gl_view and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._refit_if_untouched()
        return False

    def set_view(self, name: str) -> None:
        """Look at the scene from one of STANDARD_VIEWS, fitted to the window."""
        azimuth, elevation = STANDARD_VIEWS[name]
        if self.scene is None:
            self.gl_view.setCameraPosition(azimuth=azimuth, elevation=elevation)
            return
        if name != DEFAULT_VIEW:
            self.fit_on_resize = False  # a view chosen by hand stays
        lying = name == DEFAULT_VIEW and is_tall(self.scene)
        if lying != self.lying:
            self.lying = lying
            self._draw()
        low, high = (to_view(corner, self.lying) for corner in self.scene.bounds())
        centre = 0.5 * (low + high)
        corners = np.array(list(itertools.product(*zip(low, high)))) - centre
        aspect = self.gl_view.width() / max(self.gl_view.height(), 1)
        if name == DEFAULT_VIEW:
            azimuth, elevation = best_oblique_angles(corners, aspect)
        distance = fitting_distance(corners, azimuth, elevation, aspect)
        self.gl_view.setCameraPosition(
            pos=QVector3D(*centre), distance=distance, azimuth=azimuth, elevation=elevation
        )


def to_view(points: np.ndarray, lying: bool = False) -> np.ndarray:
    """Bench coordinates (x, y, z) as OpenGL's (z, x, y): the axis across, y up.

    Lying, the bench is turned a quarter turn about its axis, to OpenGL's (z, y, -x): x up.
    """
    points = np.asarray(points)
    if lying:
        return np.stack([points[..., 2], points[..., 1], -points[..., 0]], axis=-1)
    return points[..., [2, 0, 1]]


def is_tall(scene: Scene) -> bool:
    """True if the scene reaches further up and down (bench y) than sideways (bench x): a
    design folded upwards, which the opening view lays on its side."""
    low, high = scene.bounds()
    return bool(high[1] - low[1] > high[0] - low[0])


def best_oblique_angles(corners: np.ndarray, aspect: float) -> tuple[float, float]:
    """The oblique (azimuth, elevation) in degrees that shows the scene largest in the window.

    The scene's longer horizontal side (the axis, or the way a folded bench runs) is kept
    within ``LONG_SIDE_MAX_TURN_DEG`` of lying across the window: seen end-on, a long bench
    would fit very small distances but hide its length. Within that, the angles that still
    look three-dimensional (some elevation, and some turn away from the side view) are
    searched for the smallest fitting distance, which depends on the window's aspect ratio.
    The camera is always upright, on the bench's -y side. Ties go to the standard view's
    angles.
    """
    standard_azimuth, standard_elevation = STANDARD_VIEWS[DEFAULT_VIEW]
    best = (standard_azimuth, standard_elevation)
    best_distance = fitting_distance(corners, *best, aspect)
    extent = corners.max(axis=0) - corners.min(axis=0)
    long_side = np.array([1.0, 0.0]) if extent[0] >= extent[1] else np.array([0.0, 1.0])
    for azimuth in np.arange(-175.0, -4.0, 5.0):  # -90 is the side view
        if abs(azimuth + 90.0) < OBLIQUE_MIN_TURN_DEG:
            continue
        right = np.array([-np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))])
        if abs(long_side @ right) < np.cos(np.radians(LONG_SIDE_MAX_TURN_DEG)):
            continue
        for elevation in np.arange(OBLIQUE_MIN_ELEVATION_DEG, 61.0, 5.0):
            distance = fitting_distance(corners, azimuth, elevation, aspect)
            if distance < best_distance * 0.98:  # a clear gain, not noise
                best, best_distance = (float(azimuth), float(elevation)), distance
    return best


def fitting_distance(
    corners: np.ndarray, azimuth_deg: float, elevation_deg: float, aspect: float
) -> float:
    """How far the camera must be from the centre to see every corner.

    ``corners`` are the corners of the scene's bounding box relative to the point looked at,
    in OpenGL coordinates; ``aspect`` is the window's width over its height.
    """
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    to_camera = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.cross(to_camera, right)
    tan_half_width = np.tan(np.radians(FIELD_OF_VIEW_DEG) / 2.0)
    tan_half_height = tan_half_width / aspect
    # A corner nearer the camera than the centre needs that much more distance.
    needed = np.maximum(
        np.abs(corners @ right) / tan_half_width, np.abs(corners @ up) / tan_half_height
    )
    return float(FIT_MARGIN * np.max(needed + corners @ to_camera))


def gl_items(part: SceneObject, lying: bool = False) -> list:
    """The OpenGL items that draw one object of the scene: its meshes, then its lines
    (laid on its side if ``lying``, see ``to_view``)."""
    colour = QColor(part.colour)
    red, green, blue = colour.redF(), colour.greenF(), colour.blueF()
    items: list = []
    for mesh in part.meshes:
        item = gl.GLMeshItem(
            vertexes=to_view(mesh.vertices, lying),
            faces=mesh.faces,
            color=(red, green, blue, part.opacity),
            smooth=False,
            shader=None,  # flat colour: pyqtgraph's lighting darkens faces to near black
            glOptions=MESH_GL_OPTIONS,
        )
        item.setDepthValue(MESH_DRAW_ORDER)
        items.append(item)
    if part.lines:
        # All of an object's polylines as one item of separate segments (pairs of points).
        segments = np.concatenate(
            [np.repeat(to_view(line, lying), 2, axis=0)[1:-1] for line in part.lines]
        )
        item = gl.GLLinePlotItem(
            pos=segments,
            color=(red, green, blue, 1.0),
            width=LINE_WIDTH_PX[part.kind],
            mode="lines",
            antialias=True,
            glOptions="translucent",
        )
        item.setDepthValue(LINE_DRAW_ORDER)
        items.append(item)
    return items

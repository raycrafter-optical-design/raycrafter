"""The look of the GUI: the Qt style sheet, the app icon and small plotting helpers.

Colours come from ``raycrafter.palette``, shared with the HTML report.
"""

from __future__ import annotations

import math
import tempfile
import textwrap
from collections.abc import Iterable
from pathlib import Path
from string import Template

import numpy as np
import pyqtgraph as pg
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPointF, Qt
from PyQt6.QtGui import (
    QColor,
    QFontDatabase,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)
from pyqtgraph.graphicsItems.ScatterPlotItem import drawSymbol

from raycrafter import palette

# Serif faces for lettering that should look printed; the first one installed is used.
SERIF_FAMILIES = ("EB Garamond", "Baskerville", "Palatino Linotype", "Palatino", "Georgia")
PLOT_BOTTOM_GAP_PX = 5  # space between each plot's bottom axis label and its border
LEGEND_MARGINS_PX = (3, 1, 3, 1)  # inside a legend's border: left, top, right, bottom
PLOT_RIGHT_GAP_PX = 16  # space right of each plot, so a tick label on its right edge is not cut
NOTES_TOOLTIP_WIDTH = 90  # characters in a line of a tooltip that gives a result's notes
# The smallest size of each analysis plot: small, so that the window fits a laptop screen of
# 1366 x 768 at 150 % (911 x 512 here). A plot larger than its pane loses its lower axis.
PLOT_MIN_SIZE_PX = (200, 100)
CONTEXT_BAR_BOX_HEIGHT_PX = 22  # the context bar's number boxes, drop-downs and word buttons
TOOL_ICON_SIZE_PX = 38  # shared by the tool palette and its menus
TOOL_PALETTE_RISE_PX = 10  # how far the tool palette reaches up into the context bar
MEDALLION_BUTTON_SIZE_PX = 32  # the context bar's round buttons (see tool_icons)

# A $name stands for the colour of that name in raycrafter.palette (lower case there, upper
# case here). style_sheet also fills in the generated arrow images.
STYLE_SHEET = """
QWidget { font-size: 13px; }
QMainWindow, QDialog { background: $window; }
QToolButton#focusButton { border: none; padding: 0px 15px 0px 2px; background: transparent; }
QToolButton#focusButton::menu-button { width: 14px; border: none; }
QToolButton#focusButton::menu-arrow { image: url($spin_down); width: 10px; height: 7px; }
QToolButton#focusButton:hover, QToolButton#focusButton:focus { background: $panel; }
QToolButton#lockFocusButton { background: transparent; border: none; border-radius: 4px;
    padding: 0px; }
QToolButton#lockFocusButton:hover { background: $paper; }
QToolButton#lockFocusButton:checked { background: $tool_chosen; }
QStatusBar { background: $paper; color: $text; border-top: 1px solid $border_soft; }
QWidget#footerRow { background: $paper; border-top: 1px solid $border_soft; }
QStatusBar#footer { border: none; }
QMenu { background: $paper; color: $text; border: 1px solid $border; border-radius: 6px;
        padding: 4px; }
QMenu::item { padding: 4px 22px; border-radius: 4px; }
QMenu::item:selected { background: $accent; color: $paper; }
QMenu::item:disabled { color: $text_disabled; background: transparent; }
QMenu#plotMenu { icon-size: 36px; }
QMenu#plotMenu::item { padding: 2px 12px 2px 2px; }
QMenu#plotMenu::item:selected { background: $paper; color: $text; }
QMenu#plotMenu::item:disabled { color: $text_disabled; }
QPushButton#focusZoom { padding: 0; border: none; background: transparent; }
QPushButton#focusZoom:hover { background: $accent_tint; }
QPushButton#focusZoom:pressed { background: $tool_chosen; }
QComboBox#focusField { padding: 1px 4px; border: none; background: transparent;
    color: $accent_dark; font-weight: bold; }
QComboBox#focusField:hover { background: $accent_tint; }
QComboBox#focusField::drop-down { border: none; width: 18px; }
QComboBox#focusField::down-arrow, QTabBar QComboBox::down-arrow {
    image: url($spin_down); width: 11px; height: 7px; }
QFrame#plotOptions { background: $paper; border: 1px solid $border; }
QMenu#toolMenu { icon-size: ${tool_icon_size}px; }
QMenu#toolMenu::item { padding: 2px 8px 2px 0px; }
QMenu#toolMenu::item:checked:!selected { background: $tool_chosen; }
QMenu::separator { height: 1px; background: $border_soft; margin: 4px 6px; }
QToolTip { background: $paper; color: $text; border: 1px solid $border; }
QFrame#controls { background: $panel; border: 1px solid $border; border-radius: 8px; }
QFrame#controls QLabel { border: none; background: transparent; }
/* The aberrations panel beside the side view (#323): framed as the side view's plot is. */
QFrame#aberrationPanel { background: $paper; border: 1px solid $border; border-radius: 6px; }
QFrame#aberrationPanel QScrollArea, QWidget#aberrationContent { background: transparent; }
QCheckBox::indicator { width: 14px; height: 14px; image: url($box); }
QCheckBox::indicator:checked { image: url($tick); }
QCheckBox::indicator:disabled { image: url($box_dim); }
QCheckBox::indicator:checked:disabled { image: url($tick_dim); }
QCheckBox::indicator:hover:enabled, QCheckBox::indicator:focus { background: $accent_tint; }
QCheckBox#aberrationTitle { font-weight: 600; color: $text; }
QToolButton#closeButton { border: none; border-radius: 4px; padding: 2px; }
QToolButton#closeButton:hover { background: $accent_tint; }
QScrollArea#gapsTable { border: 1px solid $border; border-radius: 5px; background: $paper; }
QWidget#gapsTableContent { background: $paper; }
QLabel#gapsHeading { font-weight: 600; color: $text_secondary; padding: 3px 0px; }
QProgressBar#gapsBar { background: $paper; border: 1px solid $border; border-radius: 4px; }
QProgressBar#gapsBar::chunk { background: $accent; border-radius: 3px; }
QFrame#gapsRule { background: $border_soft; border: none; }
QScrollArea#gapsMessage, QScrollArea#gapsMessage > QWidget > QWidget { background: transparent; }
/* The search for lenses (gui.search_window, #593): sheets of paper on the parchment. */
QFrame#searchPaper { background: $paper; border: 1px solid $border; border-radius: 6px; }
QScrollArea#searchScroller { border: none; background: transparent; }
QScrollArea#searchScroller > QWidget > QWidget { background: transparent; }
QFrame#searchedPanel { background: $paper; border: 1px solid $medallion_ring; border-radius: 6px; }
QListWidget#designList { background: $paper; border: 1px solid $border; border-radius: 6px;
    outline: 0; }
QListWidget#designList QScrollBar:vertical { width: 10px; background: $paper; border: none; }
QListWidget#designList QScrollBar::handle:vertical { background: $border; border-radius: 3px;
    min-height: 24px; margin: 1px 2px; }
QListWidget#designList QScrollBar::add-line:vertical, QListWidget#designList QScrollBar::sub-line:vertical {
    height: 0px; }
QListWidget#designList QScrollBar::add-page:vertical, QListWidget#designList QScrollBar::sub-page:vertical {
    background: none; }
QScrollArea#searchScroller QScrollBar:vertical { width: 10px; background: transparent; border: none; }
QScrollArea#searchScroller QScrollBar::handle:vertical { background: $border; border-radius: 3px;
    min-height: 24px; margin: 1px 2px; }
QScrollArea#searchScroller QScrollBar::add-line:vertical, QScrollArea#searchScroller QScrollBar::sub-line:vertical {
    height: 0px; }
QScrollArea#searchScroller QScrollBar::add-page:vertical, QScrollArea#searchScroller QScrollBar::sub-page:vertical {
    background: none; }
QPushButton#mainButton { color: $paper; background: $accent_dark; border-color: $accent_dark;
    font-weight: bold; padding: 6px 18px; }
QPushButton#mainButton:hover, QPushButton#mainButton:focus { background: $accent; }
QPushButton#mainButton:disabled { color: $text_disabled; background: $window;
    border-color: $border; }
QPushButton#foldButton { background: transparent; border: 1px solid transparent; padding: 5px 8px 5px 4px;
    font-weight: 600; color: $text_secondary; text-align: left; }
QPushButton#foldButton:hover { background: $accent_tint; }
QPushButton#foldButton:focus { border-color: $accent; }
QPushButton#stepButton { background: transparent; border: none; border-radius: 9px;
    padding: 2px 8px; color: $accent_dark; }
QPushButton#stepButton:hover, QPushButton#stepButton:focus { background: $accent_tint; }
QPushButton#stepButton:disabled { color: $text_disabled; background: transparent; }
QPushButton#stepButton[now="true"]:disabled { background: $text; color: $paper; }
QLineEdit[slim="true"] { padding: 0px 6px; border-radius: 6px; }
QScrollArea#figureList { border: 1px solid $border; border-radius: 5px; }
QWidget#figureChoices { background: $paper; }
QWidget#figureChoices QCheckBox { padding: 5px; border-radius: 4px; }
QWidget#figureChoices QCheckBox:hover:enabled, QWidget#figureChoices QCheckBox:focus {
    background: $tool_chosen; }
QPushButton#writeSvg:enabled { color: $paper; background: $accent_dark; border-color: $accent_dark;
    font-weight: bold; }
QPushButton#writeSvg:enabled:hover { background: $accent; }
/* The field's colour: its square in the middle, with no room given to a menu arrow. */
QPushButton#colourButton { padding: 0px; }
QPushButton#colourButton::menu-indicator { image: none; width: 0px; }
QPushButton#slimButton { padding: 0px 10px; border-radius: 6px; }
QPushButton { background: $paper; border: 1px solid $border; border-radius: 4px; padding: 6px 10px; }
QPushButton:hover { background: $accent_tint; }
QPushButton:disabled { color: $text_disabled; background: $window; }
/* The analysis modes (gui.analysis_modes): joined buttons, the outer ends rounded, the mode in
   use latched. */
QPushButton#modeButton { padding: 0px 9px; border-radius: 0px; border-left-width: 0px;
    background: $panel; color: $text_secondary; }
QPushButton#modeButton[position="first"] { border-left-width: 1px;
    border-top-left-radius: 6px; border-bottom-left-radius: 6px; }
QPushButton#modeButton[position="last"] { border-top-right-radius: 6px;
    border-bottom-right-radius: 6px; }
QPushButton#modeButton:hover { background: $accent_tint; color: $text; }
QPushButton#modeButton:checked { background: $text; color: $paper; }
QWidget#searchFields QPushButton#modeButton:focus { color: $accent_dark; background: $accent_tint; }
QWidget#searchFields QPushButton#modeButton:checked:focus { background: $accent_dark; color: $paper; }
QPushButton#modeButton:disabled { background: $window; color: $text_disabled; }
/* Bench and 3D (gui.docked_views): each a button of its own, rounded all round, in dark blue, as
   each is switched on and off; the joined ones are a choice of one. */
QPushButton#modeButton[position="alone"] { border-left-width: 1px; border-radius: 6px; }
QPushButton#modeButton[docked="true"], QPushButton#modeButton[docked="true"]:hover {
    color: $view_button_ink; }
QPushButton#modeButton[docked="true"]:checked { background: $view_button_ink; color: $paper; }
/* The 3D view's own buttons: shaped as Bench and 3D, uncoloured. */
QPushButton#modeButton[plain="true"] { background: $paper; color: $text; }
QPushButton#modeButton[plain="true"]:hover { background: $accent_tint; }
QPushButton#modeButton[icononly="true"] { padding: 0px; }
QFrame#lessonBar { background: $accent_tint; border: 1px solid $accent; border-radius: 6px; }
QFrame#lessonBar QLabel { background: transparent; font-weight: 600; color: $accent_dark; }
QPushButton#switchToLessonButton { background: $accent; color: $paper;
    border: 1px solid $accent_dark;
    font-weight: 600; }
QPushButton#switchToLessonButton:hover { background: $accent_dark; }
QComboBox { background: $paper; border: 1px solid $border; border-radius: 4px; padding: 4px 8px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 24px;
                       border: none; border-left: 1px solid $border_soft; }
QComboBox::down-arrow { image: url($down_arrow); width: 10px; height: 10px; }
QComboBox QAbstractItemView {
    background: $paper; color: $text; border: 1px solid $border; outline: 0;
    selection-background-color: $accent; selection-color: $paper;
}
QComboBox QAbstractItemView::item { padding: 4px 8px; }
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {
    background: $accent; color: $paper;
}
QLineEdit { background: $paper; border: 1px solid $border; border-radius: 4px; padding: 4px 6px; }
QLineEdit:focus { border: 1px solid $accent; }
QTreeView { background: $paper; border: 1px solid $border; border-radius: 4px; outline: 0; }
QTreeView::item { padding: 2px 0px; }
QTreeView#lensTree::item { padding: 4px 3px; border-bottom: 1px solid $table_rule; }
/* A styled scroll bar takes its own room; macOS's own lies over the numbers at the right. */
QTreeView#lensTree QScrollBar:vertical { width: 10px; background: $paper; border: none; }
QTreeView#lensTree QScrollBar::handle:vertical { background: $border; border-radius: 3px;
    min-height: 24px; margin: 1px 2px; }
QTreeView#lensTree QScrollBar::add-line:vertical, QTreeView#lensTree QScrollBar::sub-line:vertical {
    height: 0px; }
QTreeView#lensTree QScrollBar::add-page:vertical, QTreeView#lensTree QScrollBar::sub-page:vertical {
    background: none; }
QLabel#panelValue { color: $accent_dark; font-weight: bold; }
QTreeView#benchTree::item { padding: 5px 7px; }
QTreeView#benchTree::item:selected, QTreeView#lensTree::item:selected {
    background: $tool_chosen; color: $text; }
QTreeView::item:selected { background: $accent; color: $paper; }
QHeaderView::section { background: $panel; color: $text_secondary; border: none;
                       border-bottom: 1px solid $border_soft; padding: 4px 6px; }

QTreeView#benchTree QHeaderView::section { border-right: 1px solid $table_rule; }
QToolButton#deleteButton { border: none; border-radius: 4px; padding: 2px; }
QToolButton#deleteButton:hover { background: $accent_tint; }
QLabel#sliderLabel { color: $text_secondary; }
QLabel#hintLabel { color: $text_muted; font-size: 11px; }
QTabWidget::pane { border: none; }
QWidget#columnRule { background: $border_soft; }
QWidget#dockedViews { background: $paper; }
QTabWidget::tab-bar { alignment: left; }
QTabBar { font-size: 11px; }
QTabBar::tab { background: transparent; color: $text_muted; padding: 1px 7px 2px 7px; min-width: 64px;
               margin-right: 2px; border-bottom: 2px solid transparent; }
/* Integrated plot headings, with one row for the title and controls. */
QTabWidget#analysisPane QTabBar { background: $paper; border: none; }
QPushButton#plotSelector { font: bold 15px "$serif_family"; color: $text;
    background: transparent; border: none; padding: 3px 20px 3px 6px; }
QPushButton#plotSelector:disabled { background: transparent; color: $text; padding-right: 3px; }
QTabBar QPushButton#modeButton { font-size: 12px; padding: 0px 7px; }
QTabBar QCheckBox, QTabBar QComboBox { font-size: 12px; }
QPushButton#plotSelector:enabled:hover, QPushButton#plotSelector:focus { background: $accent_tint; }
QPushButton#plotSelector::menu-indicator { image: url($spin_down); width: 11px; height: 7px;
    subcontrol-position: center right; right: 4px; }
QTabBar::tab:hover { color: $text; }
QTabBar::tab:selected { color: $text; border-bottom: 2px solid $accent; }
QTabBar::tab:disabled { color: $text_disabled; }

/* The tool palette and the context bar: compact and flat, as in a graphics editor. */
QToolBar#contextBar { background: transparent; border: none;
                      spacing: 6px; }
QToolBar#contextBar::separator { width: 1px; background: $border; margin: 12px 2px; }
QPushButton#sourceButton { background: $panel; border: 1px solid $border; border-radius: 6px;
    padding: 0px; font-family: "$serif_family"; }
QPushButton#sourceButton:hover { background: $accent_tint; }
QPushButton#sourceButton:checked { background: $text; color: $paper; }
QWidget#fieldEditor { background: $paper; }
QWidget#fieldTableHeadings { border-bottom: 1px solid $border_soft; }
QWidget#fieldTableHeadings QLabel { font-weight: 600; }
QListWidget#fieldTable { background: $paper; border: none; border-bottom: 1px solid $border_soft; }
QScrollArea#illuminationEditor { border: none; background: $paper; }
/* The lens and parts drawers continue the tool palette: its colour, rounded right-hand corners
   (tool_palette.CORNER_RADIUS_PX) and, cast by CatalogueDrawer, its shadow. */
QWidget#catalogueDrawer { background: $bar; border: 1px solid $border; border-left: none;
    border-top-right-radius: 10px; border-bottom-right-radius: 10px; }
/* The palette paints its own rounded body and the chosen tool's tile (tool_palette), and
   starts its buttons below the part of it that reaches into the context bar. */
QToolBar#toolPalette { background: transparent; border: none;
                       spacing: 0px; padding: ${palette_top_padding}px 1px 4px 1px; }
QToolBar QToolButton { border: none; border-radius: 5px; padding: 3px; color: $text; }
QToolBar QToolButton:hover { background: $hover; }
QToolBar QToolButton:checked { background: $pressed; }
/* Transparent ink drawings on a flat field. */
QToolBar#toolPalette::separator { height: 1px; background: $border; margin: 4px 8px; }
QToolBar#toolPalette QToolButton { font-family: "$serif_family"; font-size: 12px; min-width: ${tool_icon_size}px;
    max-width: ${tool_icon_size}px; max-height: ${tool_icon_size}px;
    padding: 0px; border: none; border-radius: 4px;
    background: transparent; }
QToolBar#toolPalette QToolButton:hover, QToolBar#toolPalette QToolButton:checked,
QToolBar#toolPalette QToolButton:pressed { background: transparent; }
/* The context bar is lettered in serif, like the tool labels. */
QToolBar#contextBar QLabel, QToolBar#contextBar QToolButton, QToolBar#contextBar QPushButton,
QToolBar#contextBar QComboBox, QToolBar#contextBar QDoubleSpinBox,
QToolBar#contextBar QCheckBox {
    font-family: "$serif_family"; font-size: 13px; }
QToolBar#contextBar QLabel, QToolBar#contextBar QCheckBox { color: $text; }
/* The controls lie on the bench's grid: darker edges set them off, and the one under the pointer
   has a blue edge (#488). Greyed-out ones keep the pale edge. */
QToolBar#contextBar QDoubleSpinBox, QToolBar#contextBar QComboBox { border-color: $bar_edge; }
QToolBar#contextBar QDoubleSpinBox:hover, QToolBar#contextBar QDoubleSpinBox:focus,
QToolBar#contextBar QComboBox:hover { border-color: $accent; }
QToolBar#contextBar QDoubleSpinBox:disabled, QToolBar#contextBar QComboBox:disabled {
    border-color: $border; }
/* The min-height is room for the f's tail: where the font lacks the glyph (Linux) another draws
   it, deeper than the label would be, and its foot was cut off. */
QToolBar#contextBar QComboBox#fieldSelector {
    font-size: 16px; font-weight: bold; background: transparent; border: none;
    padding-left: 5px; }  /* the first letter is in line with the side view's y axis */
QToolBar#contextBar QComboBox#fieldSelector:hover { background: $paper; }
/* One field: the name stays dark, as a title; only the arrow is greyed. */
QToolBar#contextBar QComboBox#fieldSelector:disabled { color: $text; background: transparent; }
QToolBar#contextBar QComboBox#fieldSelector::down-arrow:disabled { image: url($down_arrow_dim); }
QToolBar#contextBar QLabel#italicF { font-family: 'Times New Roman'; font-style: italic;
                                     font-size: 20px; color: $text; min-height: 34px; }
QToolBar#contextBar QLabel#diameterSign { font-size: 15px; color: $text; }
/* The field editor's two checkboxes under the settings: a little room above each (Rob, 261221). */
QCheckBox#settingCheck { margin-top: 3px; }
/* Buttons with words are pills. */
QToolBar#contextBar QToolButton, QToolBar#contextBar QPushButton { border: 1px solid $bar_edge;
    border-radius: 11px; background: $panel; padding: 0px 2px; min-height: 20px;
    max-height: 20px; }
/* Room inside a pill's ends for its words ("Remove" was cramped against them, Rob 261209). */
QToolBar#contextBar QPushButton { padding: 0px 9px; }
/* The pills in the side view's corner (#449, #498): the y/z section button and Fold. */
QPushButton#viewPill { border: 1px solid $border; border-radius: 9px; background: $panel;
    padding: 0px 8px; min-height: 16px; max-height: 16px; font-size: 11px; color: $text; }
QPushButton#viewPill:hover { background: $paper; border-color: $medallion_ring; }
QPushButton#viewPill:disabled { color: $text_disabled; background: transparent; }
QToolBar#contextBar QToolButton:hover, QToolBar#contextBar QPushButton:hover {
    background: $paper; border-color: $accent; }
QToolBar#contextBar QToolButton:pressed, QToolBar#contextBar QToolButton:checked {
    background: $pressed; }
QToolBar#contextBar QToolButton:disabled, QToolBar#contextBar QPushButton:disabled {
    color: $text_disabled; background: transparent; border-color: $border; }
QToolBar#contextBar QToolButton::menu-indicator { image: none; }
/* Round buttons: the medallion is the whole button, and its drawing shows the state. */
QToolBar#contextBar QToolButton#signButton {
    border: none; background: transparent;
    padding: 0px; min-width: 32px; max-width: 32px; min-height: 32px; max-height: 32px;
    border-radius: 16px; }
QToolBar#contextBar QToolButton#signButton:hover { background: $paper; }
/* Their height is set in code (gui.bar_controls.BOX_HEIGHT_PX): slim, as Rob asked. */
QToolBar QDoubleSpinBox, QToolBar QComboBox, QDoubleSpinBox[slim="true"],
QComboBox[slim="true"] { padding: 0px 6px; border-radius: 6px; }
/* combobox-popup: 0 drops an ordinary list below the box, tall enough for every item: the
   macOS style otherwise lays the popup over the box and showed only one row. */
QToolBar QComboBox { combobox-popup: 0; }
QToolBar QComboBox::drop-down, QComboBox[slim="true"]::drop-down { width: 16px; border: none; }
QToolBar QComboBox::down-arrow, QComboBox[slim="true"]::down-arrow { width: 9px; height: 9px; }
QToolBar QComboBox QAbstractItemView { font-family: "$serif_family"; font-size: 13px; }
QToolBar QComboBox QAbstractItemView::item { padding: 0px 8px; height: 24px; }
/* The field editor's number boxes too (sized: ``field_editor._size_box``, Rob 261209): the native macOS box is about
   21 px high and is cut off when made taller. Spin box arrows drawn in the right-hand padding,
   so the text field keeps its width: Qt's macOS style otherwise collapses a styled spin box's
   text field to 1 px. They sit inside the border (origin: padding), with corners 1 px tighter
   than the box's, so that the rounded corners do not clip them. */
QAbstractSpinBox {
    background: $paper; border: 1px solid $border; border-radius: 6px; padding-right: 18px; }
QAbstractSpinBox:focus { border-color: $accent; }
QAbstractSpinBox:disabled { color: $text_disabled; background: $panel; }
QAbstractSpinBox::up-button {
    subcontrol-origin: padding; subcontrol-position: top right;
    width: 17px; border: none; border-top-right-radius: 5px; }
QAbstractSpinBox::down-button {
    subcontrol-origin: padding; subcontrol-position: bottom right;
    width: 17px; border: none; border-bottom-right-radius: 5px; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: $accent_tint; }
QAbstractSpinBox::up-button:pressed, QAbstractSpinBox::down-button:pressed { background: $tool_chosen; }
QAbstractSpinBox::up-arrow { image: url($spin_up); width: 12px; height: 8px; }
QAbstractSpinBox::down-arrow { image: url($spin_down); width: 12px; height: 8px; }
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off { image: url($spin_up_dim); }
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off { image: url($spin_down_dim); }
/* The boxes for typing a gap on the bench, a value in the field table and a tunable lens's focal
   length: no arrows. */
QDoubleSpinBox#gapEditor, QDoubleSpinBox#fieldCellEditor, QDoubleSpinBox#focalLengthBox {
    padding-right: 0px; }
QDoubleSpinBox#gapEditor::up-button, QDoubleSpinBox#gapEditor::down-button,
QDoubleSpinBox#fieldCellEditor::up-button, QDoubleSpinBox#fieldCellEditor::down-button,
QDoubleSpinBox#focalLengthBox::up-button, QDoubleSpinBox#focalLengthBox::down-button {
    width: 0px; }
QDoubleSpinBox#gapEditor::up-arrow, QDoubleSpinBox#gapEditor::down-arrow,
QDoubleSpinBox#fieldCellEditor::up-arrow, QDoubleSpinBox#fieldCellEditor::down-arrow,
QDoubleSpinBox#focalLengthBox::up-arrow, QDoubleSpinBox#focalLengthBox::down-arrow {
    width: 0px; height: 0px; }
QSlider::groove:horizontal { height: 3px; background: $border; border-radius: 1px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 1px; }
QSlider::handle:horizontal { background: $medallion; border: 1px solid $medallion_ring;
    width: 11px; height: 11px; margin: -5px 0px; border-radius: 6px; }
QSlider::handle:horizontal:hover { border-color: $accent; }
QSlider::sub-page:horizontal:disabled { background: $border; }
QSlider::handle:horizontal:disabled { background: $window; border-color: $border; }
QProgressBar#agentBusyBar { background: $paper; border: 1px solid $border; border-radius: 4px;
    max-height: 8px; }
QProgressBar#agentBusyBar::chunk { background: $accent; border-radius: 3px; width: 20px; }
"""


def colour_with_alpha(colour: str, alpha: int) -> QColor:
    """A QColor from a hex string with the given alpha (0-255)."""
    qt_colour = pg.mkColor(colour)
    qt_colour.setAlpha(alpha)
    return qt_colour


def _checkbox_image(*, checked: bool, dim: bool) -> str:
    """A fine square with a pen stroke that narrows as it leaves the box."""
    pixmap = QPixmap(56, 56)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    ink = QColor(palette.TEXT_DISABLED if dim else palette.TEXT_SECONDARY)
    painter.setPen(QPen(ink, 4))
    painter.drawRect(4, 7, 44, 44)
    if checked:
        stroke = QPainterPath(QPointF(10, 25))
        stroke.quadTo(17, 26, 23, 33)
        stroke.quadTo(36, 14, 55, 0)
        stroke.quadTo(35, 22, 24, 43)
        stroke.quadTo(15, 35, 10, 25)
        painter.fillPath(stroke, ink)
    painter.end()
    path = Path(tempfile.gettempdir()) / f"raycrafter_checkbox_{checked}_{dim}.png"
    pixmap.save(str(path))
    return path.as_posix()


def write_arrow_image(*, spin: bool = False, up: bool = False, dim: bool = False) -> str:
    """Keep combo arrows straight. Give spinner arrows a curved, tapering ink stroke."""
    pixmap = QPixmap(48, 32) if spin else QPixmap(20, 20)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if spin:
        if not up:
            painter.translate(0, 32)
            painter.scale(1, -1)
        stroke = QPainterPath(QPointF(3, 24))
        stroke.cubicTo(11, 23, 18, 13, 24, 5)
        stroke.cubicTo(30, 13, 37, 23, 45, 24)
        stroke.cubicTo(42, 30, 32, 26, 24, 15)
        stroke.cubicTo(16, 26, 6, 30, 3, 24)
        painter.fillPath(stroke, QColor(palette.TEXT_DISABLED if dim else palette.TOOL_INK))
        name = "spin_up" if up else "spin_down"
        if dim:
            name += "_dim"
    else:
        name = "combo_arrow_dim" if dim else "combo_arrow"
        colour = QColor(palette.TEXT_SECONDARY)
        if dim:
            colour = QColor(0, 0, 0, 128)  # 50 % black: nothing to choose
        painter.setPen(
            QPen(
                colour,
                2.4,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPolyline(QPolygonF([QPointF(4, 7), QPointF(10, 13), QPointF(16, 7)]))
    painter.end()
    arrow_path = Path(tempfile.gettempdir()) / f"raycrafter_{name}.png"
    pixmap.save(str(arrow_path))
    return arrow_path.as_posix()


def force_light_colour_scheme(app: QApplication) -> None:
    """Make Qt use its light palette whatever the operating system's light/dark setting is.

    The style sheet paints light backgrounds but leaves most text colours to the palette. With
    Windows 11 in dark mode the palette gives white text, so buttons became white on white.
    The whole design is light, so we pin the scheme instead of following the system.
    """
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)


def app_palette() -> QPalette:
    """Qt's palette in RayCrafter's colours, for what the style sheet leaves to the palette
    (check boxes, dialogs, scroll bars, most text)."""
    roles = QPalette.ColorRole
    colours = {
        roles.Window: palette.WINDOW,
        roles.WindowText: palette.TEXT,
        roles.Base: palette.PAPER,
        roles.AlternateBase: palette.PANEL,
        roles.Text: palette.TEXT,
        roles.PlaceholderText: palette.TEXT_MUTED,
        roles.Button: palette.PANEL,
        roles.ButtonText: palette.TEXT,
        roles.ToolTipBase: palette.PAPER,
        roles.ToolTipText: palette.TEXT,
        roles.Highlight: palette.ACCENT,
        roles.HighlightedText: palette.PAPER,
        roles.Accent: palette.ACCENT,
        roles.Link: palette.ACCENT_DARK,
        # The shades Qt bevels its own controls with, lightest to darkest.
        roles.Light: palette.PAPER,
        roles.Midlight: palette.BORDER_SOFT,
        roles.Mid: palette.BORDER,
        roles.Dark: palette.TEXT_MUTED,
        roles.Shadow: palette.TEXT_SECONDARY,
    }
    qt_palette = QPalette()
    for role, colour in colours.items():
        qt_palette.setColor(role, QColor(colour))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        qt_palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(palette.TEXT_DISABLED))
    return qt_palette


def serif_family() -> str:
    """The first of ``SERIF_FAMILIES`` that this computer has, else Qt's name for any serif."""
    installed = set(QFontDatabase.families())
    return next((family for family in SERIF_FAMILIES if family in installed), "serif")


def plot_choices(group: QButtonGroup, choices: tuple[str, ...]) -> QWidget:
    """Joined, exclusive view buttons for a plot heading, in choice order."""
    controls = QWidget()
    row = QHBoxLayout(controls)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(0)
    for number, name in enumerate(choices):
        button = QPushButton(name)
        button.setObjectName("modeButton")
        button.setCheckable(True)
        position = "first" if number == 0 else "last" if number == len(choices) - 1 else "middle"
        button.setProperty("position", position)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        group.addButton(button, number)
        row.addWidget(button)
    group.button(0).setChecked(True)
    return controls


def check_box(text: str) -> QCheckBox:
    """A check box with room for all of its text. Make every check box with this.

    On macOS a layout makes a check box 2 px narrower than it asks for (the style's "layout
    item rectangle", meant for the native box, not our drawn one), which cut its last letter.
    The attribute, which does nothing elsewhere, turns that off.
    """
    box = QCheckBox(text)
    box.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
    return box


def section_label(text: str, size_px: int = 17) -> QLabel:
    """A printed section title for the input and results columns."""
    label = QLabel(text)
    label.setStyleSheet(f'font: bold {size_px}px "{serif_family()}"; color: {palette.TEXT};')
    return label


def style_sheet() -> str:
    """The application style sheet, with the colours and generated arrow images filled in."""
    values = {name.lower(): value for name, value in vars(palette).items() if name.isupper()}
    values["tool_icon_size"] = TOOL_ICON_SIZE_PX
    values["palette_top_padding"] = 4 + TOOL_PALETTE_RISE_PX
    values["serif_family"] = serif_family()
    for name, checked in (("box", False), ("tick", True)):
        values[name] = _checkbox_image(checked=checked, dim=False)
        values[name + "_dim"] = _checkbox_image(checked=checked, dim=True)
    values["down_arrow"] = write_arrow_image()
    values["down_arrow_dim"] = write_arrow_image(dim=True)
    for key, up in (("spin_up", True), ("spin_down", False)):
        values[key] = write_arrow_image(spin=True, up=up)
        values[key + "_dim"] = write_arrow_image(spin=True, up=up, dim=True)
    return Template(STYLE_SHEET).substitute(values)


def join_with_gaps(x_segments: list, y_segments: list) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate several polylines into one pair of arrays, separated by NaN.

    pyqtgraph draws a single curve much faster than many, and ``connect="finite"`` breaks
    the line at each NaN, so all rays (or outlines) can live in one curve item.
    """
    x_parts, y_parts = [], []
    for x_values, y_values in zip(x_segments, y_segments):
        x_parts += [np.asarray(x_values, dtype=float), [np.nan]]
        y_parts += [np.asarray(y_values, dtype=float), [np.nan]]
    return np.concatenate(x_parts), np.concatenate(y_parts)


class WheelIgnorer(QObject):
    """Event filter that swallows mouse-wheel and trackpad scroll events.

    A plot is a QGraphicsView, which scrolls its contents on a wheel event even though its
    scrollbars are hidden. The scroll range is a few pixels, so a two-finger swipe over a plot
    visibly shifts the whole picture. Plots do not zoom or pan, so the wheel does nothing here.
    """

    def eventFilter(self, watched_object: QObject, event: QEvent) -> bool:
        """Return True for wheel events, so Qt never scrolls the plot; pass other events on."""
        return event.type() == QEvent.Type.Wheel


TITLE_ROW_PX = 30  # the height pyqtgraph gives a plot's title, of one line


class TitleWidthCap(QObject):
    """Event filter that keeps a plot's title from making the plot wider than its panel.

    A long title (an "unavailable" reason) sets the plot's minimum width. The plot then spills
    past the panel's edge, and the legend, last tick label and axis label are cut off (#297).
    The title is capped at what is left of the panel's width instead, and one that is longer goes on
    to a second line: the plot gives up the height, and no word is cut off.
    """

    def __init__(self, widget: pg.PlotWidget) -> None:
        super().__init__(widget)
        self.widget = widget
        widget.installEventFilter(self)
        # The y axis gets wider when its tick labels do (a result arrives after the panel is
        # shown, and a wider font gives wider ticks), which leaves less room for the title.
        widget.getPlotItem().getAxis("left").geometryChanged.connect(self.cap_title)
        # Every new text asks its label for its size: then it is wrapped.
        self.label = widget.getPlotItem().titleLabel
        self.measure_label = self.label.updateMin
        self.label.updateMin = self.wrap_title

    def eventFilter(self, watched_object: QObject, event: QEvent) -> bool:
        """Cap the title at the panel's width when the panel is resized; never swallow events."""
        if event.type() == QEvent.Type.Resize:
            self.cap_title()
        return False

    def cap_title(self) -> None:
        """Limit the title's width to the panel's inside width less the y axis and right gap."""
        plot = self.widget.getPlotItem()
        axis = plot.getAxis("left")
        # The axis's geometryChanged also fires while the plot is being torn down, after Qt has
        # deleted the axis or the plot: there is nothing to cap then.
        if sip.isdeleted(axis) or sip.isdeleted(plot.titleLabel):
            return
        beside_title = axis.width() + PLOT_RIGHT_GAP_PX
        room = max(1, self.widget.contentsRect().width() - beside_title)
        if plot.titleLabel.maximumWidth() != room:
            plot.titleLabel.setMaximumWidth(room)
            # The plot item shrinks only when told to fit the view again: a smaller minimum
            # width does not shrink it by itself.
            self.label.updateMin()
            self.widget.centralWidget.setGeometry(self.widget.range)

    def wrap_title(self) -> None:
        """Break a title wider than its room into lines, and give it the height they need."""
        text = self.label.item
        room = self.label.maximumWidth()
        text.setTextWidth(-1)  # its own width
        wraps = text.boundingRect().width() > room > 1
        if wraps:
            options = text.document().defaultTextOption()
            options.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            text.document().setDefaultTextOption(options)
            text.setTextWidth(room)
        if self.label.isVisible() and self.label.maximumHeight() > 0:
            height = (
                max(TITLE_ROW_PX, math.ceil(text.boundingRect().height()))
                if wraps
                else TITLE_ROW_PX
            )
            self.label.setMaximumHeight(height)
            self.widget.getPlotItem().layout.setRowFixedHeight(0, height)
        self.measure_label()


def style_plot(
    widget: pg.PlotWidget, x_label: str = "", y_label: str = "", zoomable: bool = False
) -> None:
    """Give a plot widget the shared look: no mouse interaction, light grid, labelled axes.

    The wheel is also switched off, so a trackpad swipe cannot move the plot. A ``zoomable``
    plot keeps both: the wheel zooms it and dragging pans it.
    """
    widget.setStyleSheet("QGraphicsView { border: none; }")
    plot = widget.getPlotItem()
    plot.setMouseEnabled(zoomable, zoomable)
    plot.hideButtons()
    plot.setMenuEnabled(False)
    # Lifts the x label off the border, and keeps the last tick label (half of it sticks out
    # beyond the axis) inside the widget.
    plot.layout.setContentsMargins(0, 0, PLOT_RIGHT_GAP_PX, PLOT_BOTTOM_GAP_PX)
    plot.showGrid(x=True, y=True, alpha=0.15)
    plot.setLabel("bottom", x_label)
    plot.setLabel("left", y_label)
    # Never let pyqtgraph rescale an axis and add "(x0.001)" to its label: the labels give the unit.
    for axis_name in ("bottom", "left"):
        plot.getAxis(axis_name).enableAutoSIPrefix(False)
    TitleWidthCap(widget)  # a long title must not widen the plot past its panel (#297)
    # Wheel events are sent to the viewport, so the filter goes there. It is parented to the
    # viewport so that it lives as long as the plot does.
    if not zoomable:
        widget.viewport().installEventFilter(WheelIgnorer(widget.viewport()))


class LegendSample(pg.ItemSample):
    """A legend's sample with the symbol on its line: pyqtgraph draws the line at y = 11 and
    the symbol at y = 10, which shows in a legend, though not on a plot."""

    def paint(self, painter, *args) -> None:
        options = self.item.opts
        symbol = options.get("symbol")
        if not (symbol and isinstance(self.item, pg.PlotDataItem) and self.item.isVisible()):
            super().paint(painter, *args)
            return
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        painter.setPen(pg.mkPen(options["pen"]))
        painter.drawLine(0, 11, 20, 11)
        dots = self.item.scatter.opts
        painter.translate(10, 11)
        drawSymbol(painter, symbol, dots["size"], pg.mkPen(dots["pen"]), pg.mkBrush(dots["brush"]))


def add_legend(plot: pg.PlotItem, **options) -> pg.LegendItem:
    """A plot's legend (``PlotItem.addLegend`` and its options) with a tight border.

    Every legend is made here: pyqtgraph's own pads it by 12 px all round (Rob 261214).
    """
    legend = plot.addLegend(sampleType=LegendSample, **options)
    legend.layout.setContentsMargins(*LEGEND_MARGINS_PX)
    return legend


def scaled_font(font, scale: float):
    """A copy of a QFont, scaled in whichever unit (pixels or points) it is specified in."""
    scaled = type(font)(font)
    if scaled.pixelSize() > 0:
        scaled.setPixelSize(max(1, round(scaled.pixelSize() * scale)))
    else:
        scaled.setPointSizeF(scaled.pointSizeF() * scale)
    return scaled


class SquareView(QObject):
    """Event filter that keeps a plot's inside square, centred, with the axes against it: for a
    square picture drawn with its aspect locked, which would otherwise leave gaps to the axes."""

    def __init__(self, widget: pg.PlotWidget) -> None:
        super().__init__(widget)
        self.widget = widget
        widget.installEventFilter(self)
        for axis_name in ("left", "bottom"):  # their tick labels change their size
            widget.getPlotItem().getAxis(axis_name).geometryChanged.connect(self.fit)

    def eventFilter(self, watched_object: QObject, event: QEvent) -> bool:
        """Fit again when the plot is resized; never swallow events."""
        if event.type() == QEvent.Type.Resize:
            self.fit()
        return False

    def fit(self) -> None:
        """Share the room the square does not take between the margins round it."""
        # An axis can emit geometryChanged while its parent view is being torn down.
        if sip.isdeleted(self.widget):
            return
        plot = self.widget.getPlotItem()
        inside = self.widget.contentsRect()
        title_px = plot.titleLabel.maximumHeight() if plot.titleLabel.isVisible() else 0
        room_x = inside.width() - plot.getAxis("left").width() - PLOT_RIGHT_GAP_PX
        room_y = inside.height() - plot.getAxis("bottom").height() - PLOT_BOTTOM_GAP_PX - title_px
        side = max(1, min(room_x, room_y))
        spare_x, spare_y = max(0, room_x - side), max(0, room_y - side)
        margins = (
            spare_x // 2,
            spare_y // 2,
            PLOT_RIGHT_GAP_PX + spare_x - spare_x // 2,
            PLOT_BOTTOM_GAP_PX + spare_y - spare_y // 2,
        )
        if plot.layout.getContentsMargins() != margins:
            plot.layout.setContentsMargins(*margins)


def notes_tooltip(notes: Iterable[str]) -> str:
    """A result's notes as a tooltip, one under the other: a long one is broken into lines, as
    Qt shows plain text on one line however long."""
    return "\n".join(textwrap.fill(note, NOTES_TOOLTIP_WIDTH) for note in notes)


def label_axes_inside(
    widget: pg.PlotWidget,
    x_label: str,
    y_label: str,
    colour: str = palette.TEXT,
    fill: str | None = palette.PAPER,
) -> tuple[pg.TextItem, pg.TextItem]:
    """Put the axes' names inside the plot, at the far end of each axis (x bottom right, y top
    left, turned along its axis), in place of the usual labels beside the axes, so that the plot gains their room
    (Rob 261213, for the field of view plot). They stay at the corners as the plot is resized.
    The two names (x, y) are returned, for a plot whose unit changes."""
    plot = widget.getPlotItem()
    for axis_name in ("bottom", "left"):
        plot.getAxis(axis_name).showLabel(False)
    view = plot.getViewBox()
    x_text = pg.TextItem(x_label, color=colour, anchor=(1, 1), fill=fill)
    # The y name turned a quarter turn anticlockwise, along its axis, so it reads bottom to top
    # as usual (Rob 261213). Its anchor is its own top right (its end), so it hangs down inside.
    y_text = pg.TextItem(y_label, color=colour, anchor=(1, 0), fill=fill, angle=90)
    for text in (x_text, y_text):
        text.setParentItem(view)  # in the view's pixels, not the data: it does not pan or zoom
        text.setZValue(10)

    def place() -> None:
        rect = view.boundingRect()
        x_text.setPos(rect.right() - 2, rect.bottom() - 2)
        y_text.setPos(rect.left() + 2, rect.top() + 2)

    view.sigResized.connect(place)
    place()
    return x_text, y_text

"""A design with a collimated output has no image: the report leaves out the cards of what needs
one, with no word of them (Rob, 261206)."""

import html
import re

import pytest

from raycrafter.core import availability, examples
from raycrafter.core.model import OpticalModel
from raycrafter.report import build_report_html, report_sections

NEEDS_AN_IMAGE = (
    "encircled_energy",
    "incident_angles",
    "through_focus",
    "mtf",
    "focal_rays",
)


def page_of(state) -> str:
    model = OpticalModel(empty=True)
    model.state = state
    return build_report_html(model)


def without_eye(make):
    """The telescope on its own: with the eye as the last lens it has a focus on the retina."""
    state = make()
    state.elements = state.elements[:-1]
    state.image_z = state.last_back_z() + 200.0
    return state


@pytest.mark.parametrize(
    "state",
    [
        lambda: without_eye(examples.keplerian_telescope),
        lambda: without_eye(examples.galilean_telescope),
        examples.galilean_beam_expander,
    ],
)
def test_afocal_designs_have_no_card_that_needs_an_image(state):
    design = state()
    page = page_of(design)
    reasons = [reason for reason in availability.unavailable_reasons(design).values() if reason]
    assert reasons
    for reason in reasons:  # nor any word of them, e.g. in a section's heading
        assert html.escape(reason) not in page, reason
    for key in NEEDS_AN_IMAGE:
        assert f'data-card="{key}"' not in page, key
    assert "unavailable" not in page.split("<script")[0]
    assert 'data-card="wavefront_vs_field"' in page  # meaningful against a plane wave
    assert 'data-card="psf"' in page and "x angle" in page  # the far field (#596)


@pytest.mark.parametrize("make", [examples.keplerian_telescope, examples.basic_microscope])
def test_a_focal_design_keeps_them(make):
    """The telescopes as the examples have them, looked through by an eye, focus on its retina."""
    page = page_of(make())
    for key in ("encircled_energy", "through_focus", "mtf"):
        assert f'data-card="{key}"' in page, key


def test_an_afocal_design_header_links_only_to_cards_it_has():
    """Its focus indicator says "not assessed" but has no through-focus card to link to."""
    page = page_of(without_eye(examples.keplerian_telescope))
    links = set(re.findall(r'href="#(card-[^"]+)"', page))
    assert links and links <= report_sections.card_ids(page)
    assert "Focus against the depth of focus: not assessed" in page
    assert 'href="#card-through_focus"' not in page

"""The setup hero coat sits behind the heading: it is a sibling of the setup content, not inside it."""

import re
from pathlib import Path

from tests.test_run_limits_phase6_ui import Markup, rendered_form


STATIC = Path(__file__).parents[1] / 'src/giraffe/static'


def test_render_new_places_hero_coat_as_main_child_before_setup_content():
    nodes = Markup(rendered_form()).nodes
    top = [node for node in nodes if not node['parents']]
    ids = [node.get('id') or node.get('class') for node in top]
    coat, content = (next(i for i, node in enumerate(top) if pred(node)) for pred in (
        lambda n: 'hero-coat' in n.get('class', '').split(),
        lambda n: n.get('id') == 'run-setup-content'))
    assert coat < content, ids
    assert top[coat]['tag'] == 'div'
    content_node = top[content]
    inside = [n for n in nodes if any(p is content_node for p in n['parents'])]
    assert not [n for n in inside if 'hero-coat' in n.get('class', '').split()]
    assert any(n.get('id') == 'setup-title' for n in inside)
    assert any(n.get('id') == 'setup-workspace' for n in top)


def test_css_lifts_page_content_over_coat_and_hides_coat_with_setup():
    css = (STATIC / 'styles.css').read_text()
    assert re.search(r'^main > \*:not\(\.hero-coat\)\s*\{[^}]*position:\s*relative;[^}]*z-index:\s*1;', css, re.M)
    assert re.search(r'^main:has\(> #run-setup-content\[hidden\]\) > \.hero-coat\s*\{\s*display:\s*none;', css, re.M)

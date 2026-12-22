"""Prepare the Markdown sources copied into the Sphinx source tree.

MyST resolves links between documents, but not links in raw HTML or links to files outside the documentation.
This script rewrites those links in place:

- links to the README-only paths (``./docs/source/``) in Welcome.md (a copy of the repository README),
- ``href="xxx.md"`` in raw HTML to ``xxx.html``,
- links to repository files outside ``docs/`` (examples, tests, .github, ...) to GitHub URLs.

It also removes the "Documentation" table from Welcome.md, which duplicates the sidebar navigation.
"""

import glob
import os
import re
import sys
from urllib.parse import urlsplit

GITHUB_TREE = "https://github.com/intel/neural-compressor/tree/main/"

# Markdown link target or raw HTML href pointing outside docs/: ../../xxx, /xxx (not /docs/ or //host) or ./examples/xxx
_REPO_LINK = re.compile(r"(\]\(|href=\")(?:\.\./\.\./|/(?!/|docs/)|\./(?=examples/))([^)\"#][^)\"]*)")
_HTML_MD_HREF = re.compile(r"href=\"([^\"#]+)\.md(#[^\"]*)?\"")


def _html_md_href_to_html(match):
    """Rewrite a relative ``href="xxx.md"`` to ``xxx.html``; leave absolute URLs untouched."""
    target = match.group(1)
    parts = urlsplit(target)
    if parts.scheme or parts.netloc:
        return match.group(0)
    return 'href="{}.html{}"'.format(target, match.group(2) or "")


def _drop_section(text, title):
    """Remove a level-2 Markdown section, from its heading to the next level-2 heading."""
    return re.sub(r"^## {}\n.*?(?=^## )".format(re.escape(title)), "", text, flags=re.S | re.M)


def prepare_welcome(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = text.replace("./docs/source/", "./")
    text = _drop_section(text, "Documentation")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def prepare_markdown(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    new_text = _REPO_LINK.sub(lambda m: m.group(1) + GITHUB_TREE + m.group(2), text)
    new_text = _HTML_MD_HREF.sub(_html_md_href_to_html, new_text)
    if new_text != text:
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_text)


def main(doc_dir):
    prepare_welcome(os.path.join(doc_dir, "Welcome.md"))
    for path in glob.glob(os.path.join(doc_dir, "**", "*.md"), recursive=True):
        prepare_markdown(path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("python {} <docs/source folder in the Sphinx source tree>".format(sys.argv[0]))
        sys.exit(1)
    main(sys.argv[1])

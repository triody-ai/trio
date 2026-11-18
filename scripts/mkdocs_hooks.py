"""What MkDocs is told to do to a page before it is built (mkdocs.yml's `hooks:`).

A page's raw <img> names its file relative to the page's own file, as GitHub reads it.  With
directory URLs a page `a/b.md` is served at `a/b/`, a directory below its file, and MkDocs rewrites
the links of Markdown but not those of raw HTML; so a relative `src` is moved up one directory.

A chapter of zero-to-cesium is set as zero-to-sglang sets its own: its content is wrapped in
`.z2c-doc`, which `docs/zero-to-cesium/course.css` styles and nothing else on the site carries.
"""

import re

RELATIVE_SRC = re.compile(r'(<img\b[^>]*?\bsrc=")(?![a-z][a-z0-9+.-]*:|/|#)(?:\./)?([^"]+")', re.IGNORECASE)
COURSE = "zero-to-cesium/"


def on_page_markdown(markdown, page, config, files):
    if not config["use_directory_urls"] or page.file.name == "index":
        return markdown
    return RELATIVE_SRC.sub(r"\1../\2", markdown)


def on_page_content(html, page, config, files):
    if not page.file.src_uri.startswith(COURSE) or page.file.name == "index":
        return html
    return f'<div class="z2c-doc">\n{html}\n</div>'

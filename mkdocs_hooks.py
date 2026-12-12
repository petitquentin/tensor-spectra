"""MkDocs hook: point links that leave the documentation site at the repository on GitHub."""

from __future__ import annotations

import logging
import os
import posixpath
import re
import subprocess
from pathlib import Path

log = logging.getLogger("mkdocs.hooks.links")

REPO_URL = "https://github.com/petitquentin/tensor-spectra"
# Branch the GitHub links point to; the docs workflow sets it to the branch being built.
SOURCE_REF = os.environ.get("DOCS_SOURCE_REF", "main")

_LINK = re.compile(r"(!?)\[(?P<text>[^\]]*)\]\((?P<target>[^)\s]+)\)")
_FENCE = re.compile(r"^(```|~~~)")

_tracked: set[str] = set()
_root = Path()


def on_config(config):
    """Record the repository root and the files git tracks there."""
    global _tracked, _root
    _root = Path(config.config_file_path).parent
    listing = subprocess.run(
        ["git", "ls-files"], cwd=_root, capture_output=True, text=True, check=True
    )
    _tracked = set(listing.stdout.splitlines())
    return config


def _rewrite(match, page, files, docs_dir):
    target = match.group("target")
    if re.match(r"^[a-z][a-z0-9+.-]*:|^#|^/", target):
        return match.group(0)  # absolute URL, anchor, or site-absolute path
    path, _, anchor = target.partition("#")
    page_dir = posixpath.dirname(page.file.src_uri)
    in_docs = posixpath.normpath(posixpath.join(page_dir, path))
    file = files.get_file_from_path(in_docs)
    if file is not None and file.inclusion.is_included():
        return match.group(0)  # a page or asset of the site: MkDocs resolves it
    repo_path = posixpath.normpath(posixpath.join(docs_dir, page_dir, path))
    if repo_path in _tracked or any(t.startswith(repo_path.rstrip("/") + "/") for t in _tracked):
        kind = "blob" if repo_path in _tracked else "tree"
        url = f"{REPO_URL}/{kind}/{SOURCE_REF}/{repo_path}" + (f"#{anchor}" if anchor else "")
        return f"{match.group(1)}[{match.group('text')}]({url})"
    log.info("%s: %s is not in the repository; kept as plain text", page.file.src_uri, target)
    return match.group("text")


def on_page_markdown(markdown, page, config, files):
    """Rewrite links to repository files outside the site; unlink files git does not track."""
    docs_dir = Path(config.docs_dir).resolve().relative_to(_root.resolve()).as_posix()
    out, fenced = [], False
    for line in markdown.split("\n"):
        if _FENCE.match(line.lstrip()):
            fenced = not fenced
        if not fenced:
            line = _LINK.sub(lambda m: _rewrite(m, page, files, docs_dir), line)
        out.append(line)
    return "\n".join(out)

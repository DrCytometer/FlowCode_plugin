"""
Update notice for installs made with the FlowCode plugin's installers.

The installers keep two git clones in ~/Honeychrome: Honeychrome on its
``autospectral`` branch (``honeychrome``) and this plugin's repository
(``FlowCode_plugin``), and copy the plugin files from the second into the
plugins folder. This module reads the commit each clone is on straight from
its .git folder (no git program needed) and asks GitHub for the latest commit
of the same branch. A clone that is missing, on another branch or cloned from
another repository is skipped, so a developer's own checkout is never
reported as out of date.

No Qt here: the tab runs ``latest_commits`` on a background thread with a short
timeout, and any network failure gives an empty answer instead of an error.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

#: Seconds to wait for GitHub before giving up silently.
REQUEST_TIMEOUT_S = 5

#: label -> (GitHub owner/repository, branch the installers follow).
TRACKED = {
    'Honeychrome': ('Cytkit/honeychrome', 'autospectral'),
    'FlowCode plugin': ('DrCytometer/FlowCode_plugin', 'main'),
}


def honeychrome_clone() -> Path | None:
    """The git clone Honeychrome is running from (an editable install keeps
    the package in <clone>/src/honeychrome), or None."""
    try:
        import honeychrome
        root = Path(honeychrome.__file__).resolve().parents[2]
    except (ImportError, AttributeError, IndexError, TypeError):
        return None
    return root if (root / '.git').is_dir() else None


def flowcode_clone() -> Path | None:
    """The FlowCode_plugin clone the installers keep, or None."""
    root = Path.home() / 'Honeychrome' / 'FlowCode_plugin'
    return root if (root / '.git').is_dir() else None


def _origin_url(git_dir: Path) -> str:
    """The url of the clone's 'origin' remote, from .git/config ('' if none)."""
    try:
        lines = (git_dir / 'config').read_text(errors='replace').splitlines()
    except OSError:
        return ''
    in_origin = False
    for line in lines:
        text = line.strip()
        if text.startswith('['):
            in_origin = text.replace(' ', '') == '[remote"origin"]'
        elif in_origin and text.startswith('url'):
            return text.partition('=')[2].strip()
    return ''


def local_commit(clone: Path | None, repo: str, branch: str) -> str | None:
    """The full commit hash the clone is on, when it is a clone of ``repo``
    (owner/name) with ``branch`` checked out; otherwise None."""
    if clone is None:
        return None
    git_dir = clone / '.git'
    url = _origin_url(git_dir).lower().removesuffix('.git').rstrip('/')
    if not url.endswith(repo.lower()):
        return None
    try:
        head = (git_dir / 'HEAD').read_text().strip()
    except OSError:
        return None
    ref = f'refs/heads/{branch}'
    if head != f'ref: {ref}':
        return None
    try:
        return (git_dir / ref).read_text().strip() or None
    except OSError:
        pass
    try:
        packed = (git_dir / 'packed-refs').read_text().splitlines()
    except OSError:
        return None
    for line in packed:
        sha, _, name = line.partition(' ')
        if name.strip() == ref:
            return sha.strip() or None
    return None


def remote_commit(repo: str, branch: str, timeout: float = REQUEST_TIMEOUT_S) -> str | None:
    """The latest commit hash of ``branch`` on GitHub, or None when GitHub
    cannot be reached in ``timeout`` seconds or answers with anything else."""
    request = urllib.request.Request(
        f'https://api.github.com/repos/{repo}/commits/{branch}',
        headers={'Accept': 'application/vnd.github.sha', 'User-Agent': 'Honeychrome-FlowCode'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            sha = response.read(100).decode('ascii', errors='replace').strip()
    except Exception:
        return None
    return sha if len(sha) == 40 and all(c in '0123456789abcdef' for c in sha) else None


def installed_commits() -> dict[str, str]:
    """{label: commit} for each tracked clone that is present, on its branch
    and from its repository. Reads local files only."""
    clones = {'Honeychrome': honeychrome_clone(), 'FlowCode plugin': flowcode_clone()}
    found = {}
    for label, (repo, branch) in TRACKED.items():
        sha = local_commit(clones[label], repo, branch)
        if sha:
            found[label] = sha
    return found


def latest_commits(labels, timeout: float = REQUEST_TIMEOUT_S) -> dict[str, str]:
    """{label: latest commit on GitHub} for the given labels; labels GitHub
    did not answer for are left out. Network: run off the GUI thread."""
    latest = {}
    for label in labels:
        repo, branch = TRACKED[label]
        sha = remote_commit(repo, branch, timeout)
        if sha:
            latest[label] = sha
    return latest


def outdated(installed: dict[str, str], latest: dict[str, str]) -> dict[str, tuple[str, str]]:
    """{label: (installed, latest)} for each clone whose commit differs from GitHub's."""
    return {label: (sha, latest[label]) for label, sha in installed.items()
            if label in latest and latest[label] != sha}


def notice_html(stale: dict[str, tuple[str, str]]) -> str:
    """The banner text: what is out of date, a link to each change list, and how to update."""
    parts = []
    for label, (have, new) in stale.items():
        repo, branch = TRACKED[label]
        name = f'{label} ({branch})' if label == 'Honeychrome' else label
        parts.append(f'{name}: <a href="https://github.com/{repo}/compare/{have}...{new}">'
                     f'{have[:7]} \u2192 {new[:7]}</a>')
    return ('<b>Update available.</b> ' + '; '.join(parts)
            + '. Close Honeychrome and run <b>Update Honeychrome</b> from your Desktop.')

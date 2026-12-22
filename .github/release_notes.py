"""Keeps the "not in this release yet" note at the top of a release's notes in step with its packages.

    release_notes.py missing mac-arm64[,win-x64] notes.md   put the note (listing those packages) at the top
    release_notes.py added mac-arm64[,...] notes.md          take those packages off the note; drop it when none are left

Used by release.yml (a package whose build never ran) and release-add.yml (once it has been added).
"""
import re
import sys

NAMES = {"mac-arm64": "Apple Silicon Mac", "mac-x64": "Intel Mac", "win-x64": "Windows"}
BLOCK = re.compile(r"<!-- missing-packages: ([a-z0-9,-]*) -->.*?<!-- /missing-packages -->\n*", re.S)


def block(targets: list[str]) -> str:
    names = " and ".join(NAMES.get(t, t) for t in targets)
    many = len(targets) > 1
    it, is_ = ("them", "they are") if many else ("it", "it is")
    return (f"<!-- missing-packages: {','.join(targets)} -->\n"
            f"> **Not in this release yet:** the {names} {'packages' if many else 'package'}. GitHub had no build "
            f"machine free for {it} when this release was made; {is_} added here as soon as {it.replace('them', 'they')} "
            f"{'have' if many else 'has'} built and passed the self-test. Until then, Veltr's updater on "
            f"{'those computers' if many else 'that computer'} says there is no package yet, and the install script "
            f"stops with an error.\n"
            f"<!-- /missing-packages -->\n\n")


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] not in ("missing", "added"):
        print(__doc__)
        return 2
    action, targets, path = argv[1], [t for t in argv[2].split(",") if t], argv[3]
    text = open(path, encoding="utf-8").read()
    m = BLOCK.search(text)
    listed = [t for t in m.group(1).split(",") if t] if m else []
    if action == "missing":
        left = sorted(set(listed) | set(targets))
    else:
        left = [t for t in listed if t not in targets]
    text = BLOCK.sub("", text, count=1)
    if left:
        text = block(left) + text
    open(path, "w", encoding="utf-8").write(text)
    print(f"still missing: {', '.join(left) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

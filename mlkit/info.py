"""Show the built-in cheat sheet: mk.INFO() or mk.INFO("topic")."""
from importlib.resources import files


def _load():
    return files("mlkit").joinpath("CHEATSHEET.md").read_text(encoding="utf-8")


def _entries(text):
    """Split the cheat sheet into entries; each starts with a **bold title** line."""
    entries, current = [], []
    for line in text.splitlines():
        if line.startswith("**") or line.startswith("## ") or line.strip() == "---":
            if current and current[0].startswith("**"):
                entries.append("\n".join(current).strip())
            current = [line] if line.startswith("**") else []
        elif current:
            current.append(line)
    if current and current[0].startswith("**"):
        entries.append("\n".join(current).strip())
    return entries


def _display(text, markdown):
    if markdown:
        try:
            from IPython import get_ipython
            from IPython.display import Markdown, display
            if get_ipython() is not None:
                display(Markdown(text))
                return
        except ImportError:
            pass
    print(text)


def INFO(topic=None, markdown=True):
    """Show the cheat sheet: a short description of each task with its code.

    mk.INFO()            -> the full cheat sheet
    mk.INFO("pca")       -> only entries mentioning "pca" (title, text or code)
    mk.INFO(markdown=False) -> plain text instead of formatted output
    Returns the shown text as a string (None is not returned, so you can save it).
    """
    text = _load()
    if topic:
        word = topic.lower()
        found = [e for e in _entries(text) if word in e.lower()]
        if found:
            text = "\n\n".join(found)
        else:
            titles = [e.splitlines()[0] for e in _entries(text)]
            text = (f"No entries match '{topic}'. Available entries:\n\n"
                    + "\n".join(f"- {t}" for t in titles))
    _display(text, markdown)

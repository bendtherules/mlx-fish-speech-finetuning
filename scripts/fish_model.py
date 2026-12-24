"""Locate Fish S2 Pro model weights on disk."""

from pathlib import Path


def resolve_model(model: str) -> str:
    """Return a local directory for ``model``.

    Args:
        model: an existing local directory, or a HF repo id such as
            ``"mlx-community/fish-audio-s2-pro-bf16"``.

    Returns:
        The directory as a string. A local directory is returned unchanged (symlinks are not
        resolved, so ``~/models/fish-s2-pro-bf16`` stays as written). A repo id is looked up in
        the HF cache first with no network access; only if it is missing there is it downloaded.

    Example:
        >>> resolve_model("mlx-community/fish-audio-s2-pro-bf16")  # doctest: +SKIP
        '/Users/me/.cache/huggingface/hub/models--mlx-community--fish-audio-s2-pro-bf16/snapshots/eccd57b...'

    Edge cases: a path that does not exist and does not look like ``org/name`` raises
    ``FileNotFoundError``.
    """
    p = Path(model).expanduser()
    if p.is_dir():
        return str(p)
    if model.count("/") != 1 or model.startswith(("/", ".", "~")):
        raise FileNotFoundError(f"Model directory not found and not a HF repo id: {model}")

    from huggingface_hub import snapshot_download

    try:
        # Offline first: the cache is the normal home of these weights.
        return snapshot_download(model, local_files_only=True)
    except Exception:
        return snapshot_download(model)

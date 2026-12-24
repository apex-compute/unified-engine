"""Shared model cache: one copy of model checkpoints and weight bins per host.

~/model_cache/<X>/<entry> holds what models/<m>/<X>_bin/<entry> needs and
does not compile: Hugging Face snapshots, downloaded checkpoints and
generated weight bins. CI on every host reads them from there instead of
keeping a copy in each repo checkout.

link_model_cache() symlinks every cache entry into the repo's bin dirs.
A real file or dir already in a bin dir wins (a local copy made for a
special reason); everything a run compiles stays local. <m> is the longest
model dir name that <X> starts with: gemma3_if8 -> models/gemma3/gemma3_if8_bin.
A cache dir named <m>__<subdir> links into models/<m>/<subdir>/ instead, for
models that keep their downloads somewhere else: bonsai__source ->
models/bonsai/source (the pinned Bonsai .gguf), bonsai__tokenizer ->
models/bonsai/tokenizer (its Hugging Face tokenizer cache).
Updates to the cache are made by hand; the cache is never written by a run.
"""
import os

MODEL_CACHE = os.environ.get("ANDROMEDA_MODEL_CACHE", os.path.expanduser("~/model_cache"))


def link_model_cache(models_dir: str, cache_dir: str = MODEL_CACHE, verbose: bool = True) -> int:
    """Symlink cache entries into models_dir/<m>/<X>_bin/; returns the number of links made."""
    if not os.path.isdir(cache_dir) or not os.path.isdir(models_dir):
        return 0
    models = sorted((d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))),
                    key=len, reverse=True)
    made = 0
    for x in sorted(os.listdir(cache_dir)):
        src_dir = os.path.join(cache_dir, x)
        if not os.path.isdir(src_dir):
            continue
        if "__" in x:
            model, subdir = x.split("__", 1)
            if model not in models or not subdir:
                continue
            bin_dir = os.path.join(models_dir, model, subdir)
        else:
            model = next((m for m in models if x == m or x.startswith(m + "_")), None)
            if model is None:
                continue
            bin_dir = os.path.join(models_dir, model, f"{x}_bin")
        os.makedirs(bin_dir, exist_ok=True)
        for entry in os.listdir(src_dir):
            src, dst = os.path.join(src_dir, entry), os.path.join(bin_dir, entry)
            if os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src):
                continue
            if os.path.lexists(dst) and not (os.path.islink(dst) and not os.path.exists(dst)):
                if verbose:
                    print(f"[model_cache] local {os.path.relpath(dst, models_dir)} kept (not from {cache_dir})")
                continue
            if os.path.islink(dst):
                os.unlink(dst)  # dangling link
            os.symlink(src, dst)
            made += 1
    if verbose and made:
        print(f"[model_cache] linked {made} entries from {cache_dir} into {models_dir}")
    return made


if __name__ == "__main__":
    import sys
    link_model_cache(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))

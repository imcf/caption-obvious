"""Out-of-memory fallback: halve the batch size, then move to the CPU. Run: pixi run test"""
import sys

sys.argv = ["test"]
from caption_obvious import app  # noqa: E402

calls = []


def fake(media, model, language, hint, device, compute, batch, *rest, **kwargs):
    calls.append((device, batch))
    if len(calls) < 4:
        raise RuntimeError("CUDA out of memory. Tried to allocate 16.00 MiB")
    return {"notes": []}


app._plan_gpu = lambda model, batch: ("cuda", batch, "")  # no real GPU needed
app._transcribe_one = fake
result = app._with_memory_fallback("x.mp3", "base", "en", "", "cuda", "auto", 4, 20, 5, lambda *a: None)
assert calls == [("cuda", 4), ("cuda", 2), ("cuda", 1), ("cpu", 1)], calls
assert result["notes"][-1] == "GPU memory was short, ran on the CPU", result

calls.clear()
app._transcribe_one = lambda *a, **k: (_ for _ in ()).throw(ValueError("bad file"))
try:
    app._with_memory_fallback("x.mp3", "base", "en", "", "cuda", "auto", 4, 20, 5, lambda *a: None)
    raise AssertionError("non-memory errors must not be retried")
except ValueError:
    pass

# Batch size planned from free GPU memory: turbo needs 3.8 GB plus 0.2 GB per item.
assert app.fit_batch("large-v3-turbo", 16, 11.0) == 16
assert app.fit_batch("large-v3-turbo", 16, 5.0) == 6
assert app.fit_batch("large-v3-turbo", 16, 3.3) == 0  # does not fit: CPU
assert app.fit_batch("some/hf-model", 8, 5.0) == 0  # unknown models count as large

print("ok")

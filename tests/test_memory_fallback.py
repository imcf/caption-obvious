"""Out-of-memory fallback: halve the batch size, then move to the CPU. Run: pixi run test"""
import sys

sys.argv = ["test"]
from caption_obvious import app  # noqa: E402

calls = []


def fake(media, model, language, hint, device, compute, batch, *rest):
    calls.append((device, batch))
    if len(calls) < 4:
        raise RuntimeError("CUDA out of memory. Tried to allocate 16.00 MiB")
    return {"notes": []}


app._transcribe_one = fake
result = app._with_memory_fallback("x.mp3", "base", "en", "", "cuda", "auto", 4, 20, 5, lambda *a: None)
assert calls == [("cuda", 4), ("cuda", 2), ("cuda", 1), ("cpu", 1)], calls
assert result["notes"][-1] == "GPU memory was short, ran on the CPU", result

calls.clear()
app._transcribe_one = lambda *a: (_ for _ in ()).throw(ValueError("bad file"))
try:
    app._with_memory_fallback("x.mp3", "base", "en", "", "cuda", "auto", 4, 20, 5, lambda *a: None)
    raise AssertionError("non-memory errors must not be retried")
except ValueError:
    pass
print("ok")

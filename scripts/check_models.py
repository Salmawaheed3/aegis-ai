"""Check that Ollama is running and the MVP models are available, then benchmark them.
Usage: python -m scripts.check_models"""
import time

from pydantic import BaseModel

from app.core.config import get_settings
from app.data.db import init_db
from app.models.gateway import get_gateway


class Probe(BaseModel):
    region: str
    trend: str


def main() -> None:
    init_db()
    s, gw = get_settings(), get_gateway()
    h = gw.health()
    print(f"Ollama reachable: {h.get('reachable')}  | installed: {h.get('models')}")
    for m, ok in h["required_models"].items():
        print(f"  {'OK     ' if ok else 'MISSING'} {m}" + ("" if ok else f"   ->  ollama pull {m}"))
    if not h["ready"]:
        return

    print(f"\nBenchmark LLM {s.llm['model']} (first call includes model load time)...")
    for i in range(2):
        t0 = time.perf_counter()
        out = gw.chat_json([{"role": "user", "content": "Riyadh revenue grew 18% in Q3. Return the region and trend (up/down)."}],
                           Probe, caller="benchmark")
        print(f"  run {i + 1}: {time.perf_counter() - t0:.1f}s  structured output OK -> {out.model_dump()}")

    t0 = time.perf_counter()
    text = gw.chat([{"role": "user", "content": "Write 120 words about retail analytics."}], caller="benchmark")
    dt = time.perf_counter() - t0
    print(f"  free text: {dt:.1f}s for ~{len(text.split())} words (~{len(text.split()) * 1.3 / dt:.1f} tokens/s)")

    t0 = time.perf_counter()
    vec = gw.embed(["Dammam sales declined after the distributor contract ended."] * 8, caller="benchmark")
    print(f"\nEmbedding {s.embedding['model']}: 8 texts in {time.perf_counter() - t0:.1f}s, dim={len(vec[0])}")


if __name__ == "__main__":
    main()

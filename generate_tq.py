#!/usr/bin/env python3
"""TurboQuant equivalent of mlx_lm.generate with --kv-bits."""

import sys
import time
import argparse

import mlx.core as mx
from mlx_lm import load
from turboquant_mlx.cache import TurboQuantKVCache
from turboquant_mlx.patch import apply_patch


def generate(model, tokenizer, prompt, cache_list, max_tokens=2048, verbose=False):
    input_ids = mx.array(tokenizer.encode(prompt))[None]
    prompt_tokens = input_ids.shape[1]

    # Prefill
    t0 = time.perf_counter()
    logits = model(input_ids, cache=cache_list)
    mx.eval(logits)
    prefill_time = time.perf_counter() - t0

    token = mx.argmax(logits[:, -1, :], axis=-1)
    tokens = [token.item()]

    # Decode
    t0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        logits = model(token.reshape(1, 1), cache=cache_list)
        mx.eval(logits)
        token = mx.argmax(logits[:, -1, :], axis=-1)
        tok_id = token.item()
        tokens.append(tok_id)
        if tok_id == tokenizer.eos_token_id:
            break
    decode_time = time.perf_counter() - t0

    text = tokenizer.decode(tokens)
    n_decode = len(tokens)

    print(text)

    if verbose:
        cache_bytes = 0
        for c in cache_list:
            try:
                cache_bytes += c.nbytes
            except Exception:
                pass
        tq_caches = [c for c in cache_list if isinstance(c, TurboQuantKVCache)]
        bits_label = f"TurboQuant {tq_caches[0].quant_bits}-bit" if tq_caches else "standard"
        tok_s = n_decode / decode_time if decode_time > 0 else 0
        prompt_tok_s = prompt_tokens / prefill_time if prefill_time > 0 else 0
        print(f"\n{'=' * 50}")
        print(f"Prompt tokens:  {prompt_tokens}")
        print(f"Output tokens:  {n_decode}")
        print(f"Prefill:        {prefill_time:.2f}s ({prompt_tok_s:.1f} tok/s)")
        print(f"Decode:         {decode_time:.2f}s ({tok_s:.1f} tok/s)")
        print(f"KV cache:       {cache_bytes / (1024*1024):.1f} MB ({bits_label})")


def main():
    parser = argparse.ArgumentParser(description="mlx_lm.generate with TurboQuant KV cache")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--kv-bits", type=int, default=4, choices=[2, 3, 4])
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-kv-size", type=int, default=0,
                        help="max KV cache size (rotating buffer, 0=unlimited)")
    parser.add_argument("--keep", type=int, default=0,
                        help="number of initial tokens to preserve when rotating")
    parser.add_argument("--verbose", type=str, default="false")
    parser.add_argument("--fused", action="store_true", help="enable fused Metal attention patch")
    args = parser.parse_args()

    verbose = args.verbose.lower() in ("true", "1", "yes")

    if verbose:
        print(f"Loading {args.model}...")
    model, tokenizer = load(args.model)

    if args.fused:
        apply_patch()

    # Use the model's own make_cache() to get the right cache type per layer
    # (e.g. ArraysCache for SSM/Mamba layers, KVCache for attention layers),
    # then swap only the KVCache entries for TurboQuantKVCache.
    from mlx_lm.models.cache import KVCache, QuantizedKVCache
    if hasattr(model, "make_cache"):
        cache_list = model.make_cache()
    else:
        num_layers = len(model.layers)
        cache_list = [KVCache() for _ in range(num_layers)]

    for i, c in enumerate(cache_list):
        if isinstance(c, (KVCache, QuantizedKVCache)):
            cache_list[i] = TurboQuantKVCache(
                bits=args.kv_bits, max_size=args.max_kv_size, keep=args.keep,
            )

    generate(model, tokenizer, args.prompt, cache_list, args.max_tokens, verbose)


if __name__ == "__main__":
    main()

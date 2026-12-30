# sml-gpt

[![CI](https://github.com/sjqtentacles/sml-gpt/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-gpt/actions/workflows/ci.yml)

**GPT-2 inference in pure Standard ML** — a working, dependency-free GPT-2 that
runs *byte-identically* on both MLton and Poly/ML.

This is the capstone that assembles four small, independently-tested libraries:

| Library | Role |
|---|---|
| [`sml-tensor`](https://github.com/sjqtentacles/sml-tensor) | n-d arrays, matmul |
| [`sml-transformer`](https://github.com/sjqtentacles/sml-transformer) | softmax, LayerNorm, GELU, multi-head causal attention, block |
| [`sml-safetensors`](https://github.com/sjqtentacles/sml-safetensors) | read weights from a `.safetensors` file (via [`sml-float`](https://github.com/sjqtentacles/sml-float)) |
| [`sml-bytebpe`](https://github.com/sjqtentacles/sml-bytebpe) | GPT-2 byte-level BPE tokenizer |

The forward pass is GPT-2 exact: token embeddings (`wte`) + learned positional
embeddings (`wpe`); N pre-LayerNorm transformer blocks (HF `Conv1D` weight layout
`y = x@W + b`, `gelu_new`); a final LayerNorm (`ln_f`); and a **tied** LM head
(`logits = x @ wteᵀ`, reusing the token-embedding matrix).

## Installation

```
smlpkg add github.com/sjqtentacles/sml-gpt
smlpkg sync
```

`smlpkg sync` fetches the whole dependency tree (sml-tensor, sml-transformer,
sml-safetensors, sml-bytebpe and their deps). Or just clone and `make`.

## Determinism

The whole point is that a float-heavy transformer can be made **byte-identical**
across two SML compilers:

- Numeric layers are compared within an epsilon; the only transcendentals are
  `Math.exp`/`tanh`/`sqrt` (both compilers share the same `libm`).
- Generation is over **integer token ids** (greedy = arg-max, first index on a
  tie — matching NumPy), so the headline output has no float formatting at all.
- Sampling (temperature + top-k) uses an **`IntInf` Park-Miller PRNG** (seeded through
  a SplitMix64 scramble), so the
  sampled sequence is identical on MLton (32-bit `int`) and Poly/ML (63-bit `int`)
  despite their different native word sizes.

## Library API (`signature GPT`)

```sml
type config = {nLayer:int, nHead:int, nEmbd:int, nCtx:int, vocab:int, eps:real}
val fromSafetensors : {nHead:int, eps:real} -> Safetensors.model -> gpt
val config          : gpt -> config
val logits          : gpt -> int list -> Tensor.t          (* [T, vocab] *)
val generateGreedy  : gpt -> {maxNew:int} -> int list -> int list
val generateSample  : gpt -> {maxNew:int, temperature:real, topK:int, seed:int}
                          -> int list -> int list
```

`nLayer`/`nEmbd`/`nCtx`/`vocab` are inferred from the weight shapes; `nHead`/`eps`
are supplied (they aren't recoverable from shapes alone).

`fromSafetensors` checks every weight's shape. Both generators raise `Gpt` at once
if `length tokens + maxNew > nCtx + 1` or `maxNew < 0`: there is no sliding window.

## Example

`make example` builds and runs [`examples/demo.sml`](examples/demo.sml), which
loads the same tiny 2-layer GPT-2 fixture the test suite uses
(`test/tiny.safetensors`), runs a forward pass and greedy generation, and
round-trips a string through a small hand-built `Bytebpe` tokenizer (output is
byte-identical under MLton and Poly/ML — generation is over integer token ids,
never printed floats):

```
Tiny GPT-2 fixture (test/tiny.safetensors):
  nLayer = 2
  nHead  = 2
  nEmbd  = 4
  nCtx   = 16
  vocab  = 8

forward pass on prompt [1,3,5] -> logits shape [3,8]
greedy generation, 6 new tokens: [0,3,0,3,0,3]

ByteBpe round-trip on "low": encode -> [4], decode -> "low"
```

## CLI

```
make cli
bin/gpt <model.safetensors> <vocab.json> <merges.txt> <nHead> <nNew> <prompt...>
```

The CLI is the only part that does IO — it reads the files and hands the bytes to
the pure libraries. To run **real GPT-2 124M**, download its
[`model.safetensors`](https://huggingface.co/gpt2/tree/main), `vocab.json` and
`merges.txt`, then:

```
bin/gpt model.safetensors vocab.json merges.txt 12 40 "Alan Turing theorized that"
```

(No KV-cache — each step reprocesses the context — so it's a demo, not a server.)

## Testing

```
make test       # MLton
make test-poly  # Poly/ML
```

58 assertions, green on MLton and Poly/ML with byte-identical output. The test
loads a **tiny 2-layer GPT-2** (`test/tiny.safetensors`, written by
`tools/gen_reference.py`) through the real `sml-safetensors` reader and checks:

1. the config is inferred from the weight shapes;
2. the next-token **logits match a NumPy reference** within epsilon;
3. **greedy generation reproduces the NumPy token ids exactly** (the byte-identical
   cross-compiler golden — integers, never printed logits);
4. **sampled generation reproduces a NumPy/Python reference exactly**, spreads over
   seeds, and `topK = 1` reduces to greedy;
5. malformed weights and impossible requests raise `Gpt`.

This exercises the entire stack: safetensors load → weight-name mapping →
embeddings → transformer blocks → final LN → tied LM head → decoding. CI needs no
Python and vendors no large weights (the tiny model is ~4 KB).

## License

MIT

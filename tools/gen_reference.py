#!/usr/bin/env python3
# Reference (oracle) for sml-gpt's end-to-end tests.
# Run:  python3 tools/gen_reference.py     (dev-time only; needs NumPy)
#
# Builds a TINY GPT-2 (2 layers, n_embd 4, 2 heads, vocab 8) with deterministic
# weights, writes them to test/tiny.safetensors under the exact HF GPT-2 tensor
# names, and emits test/golden.sml with the config, a prompt, the next-token
# logits for that prompt, and the greedy continuation. The SML library loads the
# SAME blob and must reproduce the logits (within epsilon) and the generated
# token ids (exactly). Weights are k/32.0 with |k|<=6, which is exact in float32,
# so the on-disk f32 equals what SML decodes to `real` -- the only rounding is in
# the forward arithmetic (exp/tanh/matmul), absorbed by the epsilon.
import json, os, struct
import numpy as np

NL, NH, NE, DFF, VOCAB, NCTX, EPS = 2, 2, 4, 16, 8, 16, 1e-5

def grid_seeded(seed, shape):
    n = int(np.prod(shape))
    raw = np.array([((i * 31 + seed * 17) % 13) - 6 for i in range(n)], dtype=np.float64)
    return (raw / 32.0).reshape(shape)

# ---- assemble weights (each tensor a distinct seed) ----
tensors = {}
s = 1
def T(name, shape):
    global s
    tensors[name] = grid_seeded(s, shape).astype(np.float32); s += 1

T("wte.weight", (VOCAB, NE))
T("wpe.weight", (NCTX, NE))
for l in range(NL):
    T(f"h.{l}.ln_1.weight", (NE,));           T(f"h.{l}.ln_1.bias", (NE,))
    T(f"h.{l}.attn.c_attn.weight", (NE, 3*NE)); T(f"h.{l}.attn.c_attn.bias", (3*NE,))
    T(f"h.{l}.attn.c_proj.weight", (NE, NE));   T(f"h.{l}.attn.c_proj.bias", (NE,))
    T(f"h.{l}.ln_2.weight", (NE,));           T(f"h.{l}.ln_2.bias", (NE,))
    T(f"h.{l}.mlp.c_fc.weight", (NE, DFF));   T(f"h.{l}.mlp.c_fc.bias", (DFF,))
    T(f"h.{l}.mlp.c_proj.weight", (DFF, NE)); T(f"h.{l}.mlp.c_proj.bias", (NE,))
T("ln_f.weight", (NE,)); T("ln_f.bias", (NE,))

# ---- reference forward pass (matches sml-transformer.block exactly) ----
def w32(name): return tensors[name].astype(np.float64)   # f32 value as f64
def layernorm(x, g, b):
    mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * g + b
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def softmax(x): m = x.max(-1, keepdims=True); e = np.exp(x - m); return e / e.sum(-1, keepdims=True)
def attention(x, wq, bq, wp, bp):
    Tn, C = x.shape; hd = C // NH
    qkv = x @ wq + bq; q, k, v = np.split(qkv, 3, axis=-1)
    hs = lambda z: z.reshape(Tn, NH, hd).transpose(1, 0, 2)
    q, k, v = hs(q), hs(k), hs(v)
    sc = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
    mask = np.triu(np.ones((Tn, Tn)), 1).astype(bool)
    sc = np.where(mask[None], -1e10, sc)
    a = (softmax(sc) @ v).transpose(1, 0, 2).reshape(Tn, C)
    return a @ wp + bp
def block(x, l):
    p = f"h.{l}."
    a = x + attention(layernorm(x, w32(p+"ln_1.weight"), w32(p+"ln_1.bias")),
                      w32(p+"attn.c_attn.weight"), w32(p+"attn.c_attn.bias"),
                      w32(p+"attn.c_proj.weight"), w32(p+"attn.c_proj.bias"))
    m = gelu(layernorm(a, w32(p+"ln_2.weight"), w32(p+"ln_2.bias")) @ w32(p+"mlp.c_fc.weight")
             + w32(p+"mlp.c_fc.bias")) @ w32(p+"mlp.c_proj.weight") + w32(p+"mlp.c_proj.bias")
    return a + m
def forward(tokens):
    x = w32("wte.weight")[tokens] + w32("wpe.weight")[:len(tokens)]
    for l in range(NL): x = block(x, l)
    x = layernorm(x, w32("ln_f.weight"), w32("ln_f.bias"))
    return x @ w32("wte.weight").T                      # tied LM head -> [T, vocab]
def generate_greedy(tokens, n):
    toks = list(tokens)
    for _ in range(n):
        toks.append(int(np.argmax(forward(toks)[-1])))  # argmax: first max index
    return toks[len(tokens):]

# ---- reference sampler (temperature + top-k; SplitMix64-scrambled Park-Miller) ----
def generate_sample(tokens, n, temperature, top_k, seed):
    M64 = 2 ** 64 - 1
    z = (seed + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    state = 1 + z % (2 ** 31 - 2)
    toks = list(tokens)
    for _ in range(n):
        state = state * 16807 % (2 ** 31 - 1)
        u = state / (2 ** 31 - 1)
        lg = forward(toks)[-1] / temperature
        top = np.argsort(-lg, kind="stable")[:top_k]
        cum = np.cumsum(softmax(lg[top]))
        toks.append(int(top[min(int(np.sum(cum <= u)), len(top) - 1)]))
    return toks[len(tokens):]

PROMPT = [1, 3, 5]
MAXNEW = 6
SAMPLES = [(0, 0.8, 3), (42, 0.8, 3), (-42, 0.8, 3), (7, 100.0, 8), (2147483647, 1.0, 8)]
logits_last = forward(PROMPT)[-1]
gen = generate_greedy(PROMPT, MAXNEW)
samples = [(s, t, k, generate_sample(PROMPT, 12, t, k, s)) for s, t, k in SAMPLES]

# ---- write test/tiny.safetensors ----
def build_safetensors(tens):
    data = b""; header = {}
    for name, arr in tens.items():
        buf = arr.astype("<f4").tobytes(); off = len(data)
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [off, off + len(buf)]}
        data += buf
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hj)) + hj + data

here = os.path.dirname(__file__)
with open(os.path.join(here, "..", "test", "tiny.safetensors"), "wb") as f:
    f.write(build_safetensors(tensors))

def sml_reals(xs):
    return "[" + ", ".join(("~%.10g" % -v) if v < 0 else ("%.10g" % v) for v in xs) + "]"

with open(os.path.join(here, "..", "test", "golden.sml"), "w") as f:
    w = f.write
    w("(* GENERATED by tools/gen_reference.py -- do not edit by hand.\n")
    w("   Golden config/logits/generation for the tiny GPT-2 in test/tiny.safetensors. *)\n\n")
    w("structure Golden =\nstruct\n")
    w("  (* config: nLayer, nHead, nEmbd, nCtx, vocab *)\n")
    w("  val config = {nLayer=%d, nHead=%d, nEmbd=%d, nCtx=%d, vocab=%d}\n" % (NL, NH, NE, NCTX, VOCAB))
    w("  val eps : real = 1E~5\n")
    w("  val prompt : int list = [%s]\n" % ",".join(map(str, PROMPT)))
    w("  val maxNew : int = %d\n" % MAXNEW)
    w("  (* next-token logits for `prompt` (last position), shape [vocab] *)\n")
    w("  val logitsLast : real list = " + sml_reals(logits_last) + "\n")
    w("  (* greedy continuation (argmax), %d ids *)\n" % MAXNEW)
    w("  val genGreedy : int list = [%s]\n" % ",".join(map(str, gen)))
    w("  (* sampled continuations of `prompt`: seed, temperature, topK, 12 ids *)\n")
    w("  val genSamples : (int * real * int * int list) list =\n    [ ")
    w("\n    , ".join("(%s, %.1f, %d, [%s])" % (str(s).replace("-", "~"), t, k, ",".join(map(str, ids)))
                     for s, t, k, ids in samples))
    w(" ]\n")
    w("end\n")

print("wrote test/tiny.safetensors (%d bytes) and test/golden.sml" %
      os.path.getsize(os.path.join(here, "..", "test", "tiny.safetensors")))
print("prompt", PROMPT, "-> next-token argmax", int(np.argmax(logits_last)))
print("greedy continuation:", gen)
print("logits[last]:", np.round(logits_last, 5).tolist())

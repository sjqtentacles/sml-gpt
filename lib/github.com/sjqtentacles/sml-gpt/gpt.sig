(* gpt.sig -- GPT-2 inference in pure Standard ML: the capstone that assembles
   sml-tensor + sml-transformer (the math), sml-safetensors (the weights) and
   sml-bytebpe (the tokenizer) into a working GPT-2.

   The forward pass follows GPT-2 exactly: token embeddings (`wte`) plus learned
   positional embeddings (`wpe`); N pre-LayerNorm transformer blocks (from
   sml-transformer, HF `Conv1D` weight layout `y = x@W + b`, `gelu_new`); a final
   LayerNorm (`ln_f`); and a **tied** LM head (logits `= x @ wteᵀ`, reusing the
   token-embedding matrix). Everything is deterministic: logits are compared
   within an epsilon and generation is over integer token ids, so greedy output
   is byte-identical under MLton and Poly/ML. *)

signature GPT =
sig
  type gpt

  (* Model dimensions. `nLayer`, `nEmbd`, `nCtx`, `vocab` are inferred from the
     weight shapes; `nHead` and `eps` are not (they are supplied to `fromSafetensors`). *)
  type config = { nLayer : int, nHead : int, nEmbd : int, nCtx : int, vocab : int, eps : real }

  exception Gpt of string

  (* Build a model from loaded safetensors weights, using the standard HF GPT-2
     tensor names (`wte.weight`, `wpe.weight`, `h.N.ln_1.weight`,
     `h.N.attn.c_attn.weight`, ..., `ln_f.weight`). Raises `Gpt` if a required
     tensor is missing, a shape is inconsistent, a layer number is skipped,
     `nHead` is not a positive divisor of `nEmbd`, or `eps` is negative
     or not finite. *)
  val fromSafetensors : {nHead : int, eps : real} -> Safetensors.model -> gpt

  val config : gpt -> config

  (* Forward pass over a sequence of token ids, returning the logits tensor of
     shape [length tokens, vocab]. Raises `Gpt` on an empty sequence, a token id
     out of range, or a sequence longer than `nCtx`. *)
  val logits : gpt -> int list -> Tensor.t

  (* Greedy decoding: repeatedly append the arg-max next token (first index on a
     tie, matching NumPy), `maxNew` times; returns the newly generated ids.
     Raises `Gpt`, before computing anything, if `maxNew` is negative or
     `length tokens + maxNew > nCtx + 1` (the last new token is never fed back). *)
  val generateGreedy : gpt -> {maxNew : int} -> int list -> int list

  (* Sampled decoding with temperature + top-k, deterministic given `seed` (a
     self-contained PRNG). `topK = 1` reduces to greedy. `temperature` must be
     > 0 and finite. Returns the newly generated ids; raises `Gpt` as
     `generateGreedy` does. *)
  val generateSample :
      gpt -> {maxNew : int, temperature : real, topK : int, seed : int} -> int list -> int list
end

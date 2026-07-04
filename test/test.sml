(* Tests for sml-gpt. Loads the tiny GPT-2 in test/tiny.safetensors (written by
   tools/gen_reference.py) through the real sml-safetensors reader, runs the
   forward pass, and checks:
     * config inferred from the weight shapes;
     * next-token logits vs a NumPy reference (within epsilon);
     * greedy generation reproduces the NumPy token ids EXACTLY (the byte-identical
       cross-compiler golden -- integers, never printed logits);
     * sampled generation is deterministic given a seed, and topK=1 == greedy.
   This exercises the whole stack: safetensors load -> weight-name mapping ->
   embeddings -> transformer blocks -> final LN -> tied LM head -> decoding. *)

structure Tests =
struct
  open Harness
  structure G = Gpt
  structure S = Safetensors
  structure T = Tensor

  fun readBytes path =
      let val s = BinIO.openIn path
          val b = BinIO.inputAll s
      in BinIO.closeIn s; b end

  fun approxListEq eps (a, b) =
      length a = length b andalso ListPair.all (fn (x, y) => Real.abs (x - y) <= eps) (a, b)

  fun run () =
    let
      val model = S.parse (readBytes "test/tiny.safetensors")
      val gpt = G.fromSafetensors {nHead = #nHead Golden.config, eps = Golden.eps} model
      val c = G.config gpt

      val () = section "config (inferred from shapes + supplied nHead/eps)"
      val () = checkInt "nLayer" (#nLayer Golden.config, #nLayer c)
      val () = checkInt "nHead"  (#nHead Golden.config,  #nHead c)
      val () = checkInt "nEmbd"  (#nEmbd Golden.config,  #nEmbd c)
      val () = checkInt "nCtx"   (#nCtx Golden.config,   #nCtx c)
      val () = checkInt "vocab"  (#vocab Golden.config,  #vocab c)

      val () = section "forward pass: next-token logits (vs NumPy, epsilon)"
      val lg = G.logits gpt Golden.prompt
      val () = checkIntList "logits shape [T, vocab]"
                 ([length Golden.prompt, #vocab Golden.config], T.shape lg)
      val lastRow = List.nth (T.toRows lg, length Golden.prompt - 1)
      val () = check "logits[last] matches NumPy within 1e-5"
                 (approxListEq 1E~5 (Golden.logitsLast, lastRow))

      val () = section "greedy generation (exact integer token ids)"
      val () = checkIntList "generateGreedy matches NumPy argmax sequence"
                 (Golden.genGreedy, G.generateGreedy gpt {maxNew = Golden.maxNew} Golden.prompt)

      val () = section "sampled generation (deterministic; topK=1 == greedy)"
      val s1 = G.generateSample gpt {maxNew=5, temperature=0.8, topK=3, seed=42} Golden.prompt
      val s2 = G.generateSample gpt {maxNew=5, temperature=0.8, topK=3, seed=42} Golden.prompt
      val () = checkIntList "same seed -> same sequence" (s1, s2)
      val () = checkIntList "topK=1 reduces to greedy"
                 (G.generateGreedy gpt {maxNew=5} Golden.prompt,
                  G.generateSample gpt {maxNew=5, temperature=1.0, topK=1, seed=7} Golden.prompt)
    in
      Harness.run ()
    end
end

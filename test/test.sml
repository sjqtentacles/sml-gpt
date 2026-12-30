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

      val () = section "sampled generation: seeds"
      fun sample (seed, temperature, topK, maxNew) =
          G.generateSample gpt {maxNew=maxNew, temperature=temperature, topK=topK, seed=seed}
                           Golden.prompt
      val () = List.app
                 (fn (seed, t, k, ids) =>
                     checkIntList ("matches the Python reference, seed " ^ Int.toString seed)
                       (ids, sample (seed, t, k, length ids)))
                 Golden.genSamples
      (* at a high temperature all 8 tokens are about equally likely, so over 160
         consecutive seeds each should come first about 20 times *)
      val firsts = List.concat (List.tabulate (160, fn s => sample (s, 100.0, 8, 1)))
      fun count t = length (List.filter (fn x => x = t) firsts)
      val () = check "first token is spread over small seeds"
                 (List.all (fn t => count t >= 8 andalso count t <= 40) (List.tabulate (8, fn t => t)))
      val () = check "seeds s and ~s give different sequences"
                 (sample (42, 100.0, 8, 12) <> sample (~42, 100.0, 8, 12))
      fun extreme m = length (sample (getOpt (m, 0), 1.0, 8, 3))
      val () = checkInt "smallest int as seed" (3, extreme Int.minInt)
      val () = checkInt "largest int as seed" (3, extreme Int.maxInt)

      val () = section "requests that cannot be met raise Gpt at once"
      fun message f = (ignore (f ()); "no exception")
                      handle G.Gpt m => m | e => "other exception " ^ exnName e
      fun greedy (n, prompt) () = G.generateGreedy gpt {maxNew = n} prompt
      fun sampled (n, t) () = sample (0, t, 8, n)
      val () = checkInt "3 + 14 tokens fit nCtx 16" (14, length (greedy (14, Golden.prompt) ()))
      val () = checkString "3 + 15 do not"
                 ("prompt of 3 tokens plus maxNew 15 exceeds nCtx 16", message (greedy (15, Golden.prompt)))
      val () = checkString "nor sampled"
                 ("prompt of 3 tokens plus maxNew 15 exceeds nCtx 16", message (sampled (15, 1.0)))
      val () = checkString "largest maxNew does not overflow"
                 ("prompt of 0 tokens plus maxNew 1073741823 exceeds nCtx 16",
                  message (greedy (1073741823, [])))
      val () = checkIntList "maxNew 0 gives nothing" ([], greedy (0, Golden.prompt) ())
      val () = checkString "negative maxNew" ("maxNew must be >= 0", message (greedy (~1, Golden.prompt)))
      val () = checkString "negative maxNew, sampled" ("maxNew must be >= 0", message (sampled (~1, 1.0)))
      val () = List.app
                 (fn (name, t) => checkString ("temperature " ^ name)
                    ("temperature must be > 0 and finite", message (sampled (1, t))))
                 [("0", 0.0), ("negative", ~1.0), ("NaN", 0.0 / 0.0), ("infinite", 1.0 / 0.0)]

      val () = section "malformed weights raise Gpt at load"
      (* a safetensors image of all-zero F32 tensors *)
      fun image tensors =
          let fun bytes s = 4 * List.foldl op* 1 s
              fun entry ((name, s), (off, acc)) =
                  (off + bytes s,
                   ("\"" ^ name ^ "\":{\"dtype\":\"F32\",\"shape\":["
                    ^ String.concatWith "," (List.map Int.toString s) ^ "],\"data_offsets\":["
                    ^ Int.toString off ^ "," ^ Int.toString (off + bytes s) ^ "]}") :: acc)
              val (total, entries) = List.foldl entry (0, []) tensors
              val header = "{" ^ String.concatWith "," (List.rev entries) ^ "}"
              fun lenByte i = Word8.fromInt (case i of 0 => size header mod 256
                                                     | 1 => size header div 256 | _ => 0)
          in S.parse (Word8Vector.concat
                        [Word8Vector.tabulate (8, lenByte), Byte.stringToBytes header,
                         Word8Vector.tabulate (total, fn _ => 0w0)])
          end
      fun layer l = List.map (fn (n, s) => ("h." ^ Int.toString l ^ "." ^ n, s))
            [ ("ln_1.weight", [4]), ("ln_1.bias", [4]),
              ("attn.c_attn.weight", [4,12]), ("attn.c_attn.bias", [12]),
              ("attn.c_proj.weight", [4,4]), ("attn.c_proj.bias", [4]),
              ("ln_2.weight", [4]), ("ln_2.bias", [4]),
              ("mlp.c_fc.weight", [4,6]), ("mlp.c_fc.bias", [6]),
              ("mlp.c_proj.weight", [6,4]), ("mlp.c_proj.bias", [4]) ]
      val outer = [ ("wte.weight", [8,4]), ("wpe.weight", [5,4]),
                    ("ln_f.weight", [4]), ("ln_f.bias", [4]) ]
      val whole = outer @ layer 0
      fun load (nHead, eps) tensors = G.fromSafetensors {nHead = nHead, eps = eps} (image tensors)
      fun reshape (name, s) = List.map (fn (n, s0) => (n, if n = name then s else s0)) whole
      val () = checkInt "the well-formed image loads" (5, #nCtx (G.config (load (2, 1E~5) whole)))
      val () = checkInt "a causal-mask buffer is ignored"
                 (1, #nLayer (G.config (load (2, 1E~5) (whole @ [("h.0.attn.bias", [1,1,5,5])]))))
      val () = List.app
                 (fn (name, s, want) =>
                     checkString (name ^ " " ^ String.concatWith "x" (List.map Int.toString s))
                       ("weight \"" ^ name ^ "\": " ^ want,
                        message (fn () => load (2, 1E~5) (reshape (name, s)))))
                 [ ("wte.weight", [8], "shape [8], expected two dimensions"),
                   ("wte.weight", [8,0], "empty shape [8,0]"),
                   ("wpe.weight", [5,1], "shape [5,1], expected [5,4]"),
                   ("wpe.weight", [5], "shape [5], expected two dimensions"),
                   ("h.0.ln_1.weight", [3], "shape [3], expected [4]"),
                   ("h.0.ln_1.bias", [1], "shape [1], expected [4]"),
                   ("h.0.attn.c_attn.weight", [12,4], "shape [12,4], expected [4,12]"),
                   ("h.0.attn.c_attn.bias", [1], "shape [1], expected [12]"),
                   ("h.0.attn.c_proj.weight", [4,8], "shape [4,8], expected [4,4]"),
                   ("h.0.attn.c_proj.bias", [1], "shape [1], expected [4]"),
                   ("h.0.ln_2.weight", [5], "shape [5], expected [4]"),
                   ("h.0.ln_2.bias", [1], "shape [1], expected [4]"),
                   ("h.0.mlp.c_fc.weight", [6,6], "shape [6,6], expected [4,6]"),
                   ("h.0.mlp.c_fc.bias", [1], "shape [1], expected [6]"),
                   ("h.0.mlp.c_proj.weight", [4,4], "shape [4,4], expected [6,4]"),
                   ("h.0.mlp.c_proj.bias", [1], "shape [1], expected [4]"),
                   ("ln_f.weight", [1], "shape [1], expected [4]"),
                   ("ln_f.bias", [1], "shape [1], expected [4]") ]
      val () = checkString "a gap in the layers"
                 ("weight \"h.2.ln_1.weight\" present, but \"h.1.ln_1.weight\" is missing",
                  message (fn () => load (2, 1E~5) (whole @ layer 2)))
      val () = checkString "nHead 0" ("nHead must be >= 1", message (fn () => load (0, 1E~5) whole))
      val () = checkString "nHead ~2" ("nHead must be >= 1", message (fn () => load (~2, 1E~5) whole))
      val () = checkString "nHead 3" ("nEmbd not divisible by nHead",
                                      message (fn () => load (3, 1E~5) whole))
      val () = List.app
                 (fn (name, e) => checkString ("eps " ^ name)
                    ("eps must be >= 0 and finite", message (fn () => load (2, e) whole)))
                 [("negative", ~1E~5), ("NaN", 0.0 / 0.0), ("infinite", 1.0 / 0.0)]
      val () = checkInt "eps 0 is accepted" (5, #nCtx (G.config (load (2, 0.0) whole)))
    in
      Harness.run ()
    end
end

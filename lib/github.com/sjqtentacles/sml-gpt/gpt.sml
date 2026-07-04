(* gpt.sml -- GPT-2 inference, assembling sml-tensor + sml-transformer (math),
   sml-safetensors (weights) and sml-bytebpe (tokenizer, used by the CLI).

   Forward pass (GPT-2 exact): x = wte[tokens] + wpe[0:T]; N pre-LN transformer
   blocks (sml-transformer.block, HF Conv1D `y=x@W+b`, gelu_new); final LayerNorm
   `ln_f`; tied LM head `logits = x @ wteᵀ`. Deterministic: greedy decoding is
   integer arg-max; sampling uses an IntInf Park-Miller PRNG so the sequence is
   identical on MLton (32-bit int) and Poly/ML (63-bit int). *)

structure Gpt :> GPT =
struct
  structure Tf = Transformer
  structure St = Safetensors

  type config = { nLayer : int, nHead : int, nEmbd : int, nCtx : int, vocab : int, eps : real }
  type gpt = { cfg : config, wte : Tensor.t, wpe : Tensor.t,
               blocks : Tf.blockWeights list, lnfG : Tensor.t, lnfB : Tensor.t }

  exception Gpt of string

  (* ---- load a named tensor from safetensors as a Tensor.t ---- *)
  fun getTensor model name =
      let val {shape, data, ...} =
              St.get model name
              handle St.Safetensors m => raise Gpt ("weight \"" ^ name ^ "\": " ^ m)
      in Tensor.fromList shape (Vector.foldr (fn (x, a) => x :: a) [] data) end

  fun fromSafetensors {nHead, eps} model =
      let val wte = getTensor model "wte.weight"
          val wpe = getTensor model "wpe.weight"
          val wteShape = Tensor.shape wte
          val vocab = List.nth (wteShape, 0)
          val nEmbd = List.nth (wteShape, 1)
          val nCtx = List.nth (Tensor.shape wpe, 0)
          fun layerExists l = St.contains model ("h." ^ Int.toString l ^ ".ln_1.weight")
          fun countLayers l = if layerExists l then countLayers (l + 1) else l
          val nLayer = countLayers 0
          val () = if nLayer = 0 then raise Gpt "no transformer layers (missing h.0.*)" else ()
          val () = if nEmbd mod nHead <> 0 then raise Gpt "nEmbd not divisible by nHead" else ()
          fun layerWeights l =
              let val p = "h." ^ Int.toString l ^ "."
              in { eps = eps, nHeads = nHead,
                   ln1g = getTensor model (p ^ "ln_1.weight"),  ln1b = getTensor model (p ^ "ln_1.bias"),
                   wQkv = getTensor model (p ^ "attn.c_attn.weight"), bQkv = getTensor model (p ^ "attn.c_attn.bias"),
                   wProj = getTensor model (p ^ "attn.c_proj.weight"), bProj = getTensor model (p ^ "attn.c_proj.bias"),
                   ln2g = getTensor model (p ^ "ln_2.weight"),  ln2b = getTensor model (p ^ "ln_2.bias"),
                   wFc = getTensor model (p ^ "mlp.c_fc.weight"), bFc = getTensor model (p ^ "mlp.c_fc.bias"),
                   wFcProj = getTensor model (p ^ "mlp.c_proj.weight"), bFcProj = getTensor model (p ^ "mlp.c_proj.bias") }
                  : Tf.blockWeights
              end
          val cfg = { nLayer = nLayer, nHead = nHead, nEmbd = nEmbd,
                      nCtx = nCtx, vocab = vocab, eps = eps }
      in { cfg = cfg, wte = wte, wpe = wpe,
           blocks = List.tabulate (nLayer, layerWeights),
           lnfG = getTensor model "ln_f.weight", lnfB = getTensor model "ln_f.bias" }
      end

  fun config (g : gpt) = #cfg g

  (* ---- forward pass -> logits [T, vocab] ---- *)
  fun logits (g : gpt) tokens =
      let val {cfg, wte, wpe, blocks, lnfG, lnfB} = g
          val nTok = length tokens
          val () = if nTok = 0 then raise Gpt "empty token sequence" else ()
          val () = if nTok > #nCtx cfg
                   then raise Gpt ("sequence length " ^ Int.toString nTok ^ " exceeds nCtx "
                                   ^ Int.toString (#nCtx cfg)) else ()
          val () = List.app (fn t => if t < 0 orelse t >= #vocab cfg
                                     then raise Gpt ("token id out of range: " ^ Int.toString t)
                                     else ()) tokens
          val x0 = Tensor.add (Tf.embed wte tokens) (Tf.sliceRows (0, nTok) wpe)
          val xN = List.foldl (fn (bw, x) => Tf.block bw x) x0 blocks
          val xf = Tf.layerNorm {eps = #eps cfg, g = lnfG, b = lnfB} xN
      in Tensor.matmul xf (Tensor.transpose wte) end

  (* ---- arg-max (first index on a tie, matching NumPy) ---- *)
  fun argmaxList [] = raise Gpt "argmax of empty logits"
    | argmaxList (x :: xs) =
        let fun go (i, bi, bv, []) = bi
              | go (i, bi, bv, y :: ys) =
                  if y > bv then go (i + 1, i, y, ys) else go (i + 1, bi, bv, ys)
        in go (1, 0, x, xs) end
  fun lastRow t = List.last (Tensor.toRows t)

  fun generateGreedy g {maxNew} tokens =
      let fun loop (0, acc, _) = List.rev acc
            | loop (n, acc, ctx) =
                let val nxt = argmaxList (lastRow (logits g ctx))
                in loop (n - 1, nxt :: acc, ctx @ [nxt]) end
      in loop (maxNew, [], tokens) end

  (* ---- deterministic sampling (temperature + top-k) ---- *)
  (* Park-Miller minimal-standard PRNG in IntInf, so the stream is identical on
     MLton and Poly/ML (whose native int widths differ). *)
  val prngM = 2147483647                                    (* 2^31 - 1 *)
  fun seedState seed = 1 + IntInf.fromInt (Int.abs seed mod (prngM - 1))
  fun prngUnif s =
      let val s' = IntInf.mod (s * 16807, IntInf.fromInt prngM)
      in (s', Real.fromLargeInt s' / Real.fromLargeInt (IntInf.fromInt prngM)) end

  fun msort cmp xs =
      let fun merge ([], ys) = ys
            | merge (xs, []) = xs
            | merge (x :: xs, y :: ys) =
                (case cmp (x, y) of GREATER => y :: merge (x :: xs, ys)
                                  | _       => x :: merge (xs, y :: ys))
          fun split (a :: b :: r) = let val (p, q) = split r in (a :: p, b :: q) end
            | split r = (r, [])
      in case xs of [] => [] | [x] => [x]
         | _ => let val (a, b) = split xs in merge (msort cmp a, msort cmp b) end
      end

  fun sampleIdx u pairs =
      let fun go (_, [(i, _)]) = i
            | go (acc, (i, p) :: rest) =
                let val acc' = acc + p in if u < acc' then i else go (acc', rest) end
            | go (_, []) = raise Gpt "sampleIdx: empty"
      in go (0.0, pairs) end

  fun generateSample g {maxNew, temperature, topK, seed} tokens =
      let val () = if temperature <= 0.0 then raise Gpt "temperature must be > 0" else ()
          val () = if topK < 1 then raise Gpt "topK must be >= 1" else ()
          val vocab = #vocab (#cfg g)
          val k = Int.min (topK, vocab)
          fun step (ctx, st) =
              let val scaledV = Vector.fromList
                                  (List.map (fn z => z / temperature) (lastRow (logits g ctx)))
                  val paired = List.tabulate (Vector.length scaledV,
                                 fn i => (i, Vector.sub (scaledV, i)))   (* O(vocab), not O(vocab^2) *)
                  val top = List.take (msort (fn (a, b) => Real.compare (#2 b, #2 a)) paired, k)
                  val mx = List.foldl Real.max (#2 (hd top)) (List.map #2 top)
                  val exps = List.map (fn (i, z) => (i, Math.exp (z - mx))) top
                  val den = List.foldl op+ 0.0 (List.map #2 exps)
                  val probs = List.map (fn (i, e) => (i, e / den)) exps
                  val (st', u) = prngUnif st
              in (sampleIdx u probs, st') end
          fun loop (0, acc, _, _) = List.rev acc
            | loop (n, acc, ctx, st) =
                let val (nxt, st') = step (ctx, st)
                in loop (n - 1, nxt :: acc, ctx @ [nxt], st') end
      in loop (maxNew, [], tokens, seedState seed) end
end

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

  fun shapeStr s = "[" ^ String.concatWith "," (List.map Int.toString s) ^ "]"

  (* ---- load a named tensor of known shape from safetensors as a Tensor.t ---- *)
  fun getShape model name =
      St.shapeOf model name
      handle St.Safetensors m => raise Gpt ("weight \"" ^ name ^ "\": " ^ m)
  fun getTensor model name want =
      let val got = getShape model name
          val () = if got = want then ()
                   else raise Gpt ("weight \"" ^ name ^ "\": shape " ^ shapeStr got
                                   ^ ", expected " ^ shapeStr want)
          val {data, ...} =
              St.get model name
              handle St.Safetensors m => raise Gpt ("weight \"" ^ name ^ "\": " ^ m)
      in Tensor.fromList want (Vector.foldr (fn (x, a) => x :: a) [] data) end

  (* both dimensions of a rank-2 weight, each at least 1 *)
  fun matrixShape model name =
      case getShape model name of
          s as [r, c] =>
            if r >= 1 andalso c >= 1 then (r, c)
            else raise Gpt ("weight \"" ^ name ^ "\": empty shape " ^ shapeStr s)
        | s => raise Gpt ("weight \"" ^ name ^ "\": shape " ^ shapeStr s
                          ^ ", expected two dimensions")

  (* Layers are counted by `h.N.ln_1.weight`, so a tensor of a later layer means
     that one in between is missing. *)
  fun checkNoLaterLayer model nLayer =
      let val known = List.tabulate (nLayer, Int.toString)
          fun check name =
              case String.fields (fn c => c = #".") name of
                  "h" :: l :: _ =>
                    if l <> "" andalso CharVector.all Char.isDigit l
                       andalso not (List.exists (fn k => k = l) known)
                    then raise Gpt ("weight \"" ^ name ^ "\" present, but \"h."
                                    ^ Int.toString nLayer ^ ".ln_1.weight\" is missing")
                    else ()
                | _ => ()
      in List.app check (St.names model) end

  fun fromSafetensors {nHead, eps} model =
      let val () = if nHead < 1 then raise Gpt "nHead must be >= 1" else ()
          val () = if eps >= 0.0 andalso Real.isFinite eps then ()
                   else raise Gpt "eps must be >= 0 and finite"
          val (vocab, nEmbd) = matrixShape model "wte.weight"
          val (nCtx, _) = matrixShape model "wpe.weight"
          fun layerExists l = St.contains model ("h." ^ Int.toString l ^ ".ln_1.weight")
          fun countLayers l = if layerExists l then countLayers (l + 1) else l
          val nLayer = countLayers 0
          val () = if nLayer = 0 then raise Gpt "no transformer layers (missing h.0.*)" else ()
          val () = checkNoLaterLayer model nLayer
          val () = if nEmbd mod nHead <> 0 then raise Gpt "nEmbd not divisible by nHead" else ()
          val wte = getTensor model "wte.weight" [vocab, nEmbd]
          val wpe = getTensor model "wpe.weight" [nCtx, nEmbd]
          fun layerWeights l =
              let fun get name = getTensor model ("h." ^ Int.toString l ^ "." ^ name)
                  val (_, dFf) = matrixShape model ("h." ^ Int.toString l ^ ".mlp.c_fc.weight")
              in { eps = eps, nHeads = nHead,
                   ln1g = get "ln_1.weight" [nEmbd],  ln1b = get "ln_1.bias" [nEmbd],
                   wQkv = get "attn.c_attn.weight" [nEmbd, 3 * nEmbd],
                   bQkv = get "attn.c_attn.bias" [3 * nEmbd],
                   wProj = get "attn.c_proj.weight" [nEmbd, nEmbd],
                   bProj = get "attn.c_proj.bias" [nEmbd],
                   ln2g = get "ln_2.weight" [nEmbd],  ln2b = get "ln_2.bias" [nEmbd],
                   wFc = get "mlp.c_fc.weight" [nEmbd, dFf], bFc = get "mlp.c_fc.bias" [dFf],
                   wFcProj = get "mlp.c_proj.weight" [dFf, nEmbd],
                   bFcProj = get "mlp.c_proj.bias" [nEmbd] }
                  : Tf.blockWeights
              end
          val cfg = { nLayer = nLayer, nHead = nHead, nEmbd = nEmbd,
                      nCtx = nCtx, vocab = vocab, eps = eps }
      in { cfg = cfg, wte = wte, wpe = wpe,
           blocks = List.tabulate (nLayer, layerWeights),
           lnfG = getTensor model "ln_f.weight" [nEmbd],
           lnfB = getTensor model "ln_f.bias" [nEmbd] }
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

  (* Reject a request that cannot finish before computing any of it. The last new
     token is never fed back, so nCtx + 1 tokens in all are possible. *)
  fun checkLength (g : gpt) maxNew tokens =
      let val nTok = length tokens
          val nCtx = #nCtx (#cfg g)
      in if maxNew < 0 then raise Gpt "maxNew must be >= 0"
         else if maxNew > 0 andalso maxNew > nCtx + 1 - nTok
         then raise Gpt ("prompt of " ^ Int.toString nTok ^ " tokens plus maxNew "
                         ^ Int.toString maxNew ^ " exceeds nCtx " ^ Int.toString nCtx)
         else ()
      end

  fun generateGreedy g {maxNew} tokens =
      let val () = checkLength g maxNew tokens
          fun loop (0, acc, _) = List.rev acc
            | loop (n, acc, ctx) =
                let val nxt = argmaxList (lastRow (logits g ctx))
                in loop (n - 1, nxt :: acc, ctx @ [nxt]) end
      in loop (maxNew, [], tokens) end

  (* ---- deterministic sampling (temperature + top-k) ---- *)
  (* Park-Miller minimal-standard PRNG in IntInf, so the stream is identical on
     MLton and Poly/ML (whose native int widths differ). *)
  val prngM = 2147483647                                    (* 2^31 - 1 *)
  (* The first draw is proportional to the state, so nearby seeds are spread over
     the whole range first (SplitMix64's output function, on the seed's
     two's-complement 64 bits). *)
  fun seedState seed =
      let val z0 = Word64.+ (Word64.fromInt seed, 0wx9E3779B97F4A7C15)
          val z1 = Word64.* (Word64.xorb (z0, Word64.>> (z0, 0w30)), 0wxBF58476D1CE4E5B9)
          val z2 = Word64.* (Word64.xorb (z1, Word64.>> (z1, 0w27)), 0wx94D049BB133111EB)
          val z3 = Word64.xorb (z2, Word64.>> (z2, 0w31))
      in 1 + IntInf.mod (Word64.toLargeInt z3, IntInf.fromInt (prngM - 1)) end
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
      let val () = if temperature > 0.0 andalso Real.isFinite temperature then ()
                   else raise Gpt "temperature must be > 0 and finite"
          val () = if topK < 1 then raise Gpt "topK must be >= 1" else ()
          val () = checkLength g maxNew tokens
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

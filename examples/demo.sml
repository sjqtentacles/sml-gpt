(* demo.sml - load the tiny 2-layer GPT-2 fixture used by the test suite
   (test/tiny.safetensors, ~4 KB), run a forward pass and greedy generation,
   then round-trip a string through a small hand-built byte-level BPE
   tokenizer. Deterministic: generation is over integer token ids (never
   printed floats), so output is byte-identical under MLton and Poly/ML. *)

structure G = Gpt
structure S = Safetensors
structure T = Tensor
structure BPE = Bytebpe

fun readBytes path =
    let val s = BinIO.openIn path
        val b = BinIO.inputAll s
    in BinIO.closeIn s; b end

val model = S.parse (readBytes "test/tiny.safetensors")
val gpt   = G.fromSafetensors {nHead = 2, eps = 1E~5} model
val cfg   = G.config gpt

val () = print "Tiny GPT-2 fixture (test/tiny.safetensors):\n"
val () = print ("  nLayer = " ^ Int.toString (#nLayer cfg) ^ "\n")
val () = print ("  nHead  = " ^ Int.toString (#nHead cfg) ^ "\n")
val () = print ("  nEmbd  = " ^ Int.toString (#nEmbd cfg) ^ "\n")
val () = print ("  nCtx   = " ^ Int.toString (#nCtx cfg) ^ "\n")
val () = print ("  vocab  = " ^ Int.toString (#vocab cfg) ^ "\n")

val prompt = [1, 3, 5]
val lg = G.logits gpt prompt
val () = print ("\nforward pass on prompt [" ^ String.concatWith "," (List.map Int.toString prompt)
               ^ "] -> logits shape [" ^ String.concatWith "," (List.map Int.toString (T.shape lg)) ^ "]\n")

val gen = G.generateGreedy gpt {maxNew = 6} prompt
val () = print ("greedy generation, 6 new tokens: ["
               ^ String.concatWith "," (List.map Int.toString gen) ^ "]\n")

val tok = BPE.make { vocab = [("l", 0), ("o", 1), ("lo", 2), ("w", 3), ("low", 4)]
                    , merges = [("l", "o"), ("lo", "w")] }
val ids = BPE.encode tok "low"
val () = print ("\nByteBpe round-trip on \"low\": encode -> ["
               ^ String.concatWith "," (List.map Int.toString ids) ^ "], decode -> \""
               ^ BPE.decode tok ids ^ "\"\n")

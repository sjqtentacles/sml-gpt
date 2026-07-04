(* gpt -- a tiny CLI around sml-gpt. This is the ONLY part of the project that
   does IO: it reads the weights + tokenizer files, hands the bytes to the pure
   libraries, greedily generates, and prints the result.

   usage: gpt <model.safetensors> <vocab.json> <merges.txt> <nHead> <nNew> <prompt...>

   e.g. real GPT-2 124M:  gpt model.safetensors vocab.json merges.txt 12 40 "Hello, I am" *)

structure GptCli =
struct
  fun readBytes path =
      let val s = BinIO.openIn path
          val b = BinIO.inputAll s
      in BinIO.closeIn s; b end
  fun readText path =
      let val s = TextIO.openIn path
          val t = TextIO.inputAll s
      in TextIO.closeIn s; t end

  fun die msg = (TextIO.output (TextIO.stdErr, msg ^ "\n"); OS.Process.exit OS.Process.failure)

  fun intArg name s =
      case Int.fromString s of SOME n => n | NONE => die (name ^ ": expected an integer, got " ^ s)

  fun main () =
      case CommandLine.arguments () of
          modelPath :: vocabPath :: mergesPath :: nHeadS :: nNewS :: rest =>
            let
              val nHead = intArg "nHead" nHeadS
              val nNew  = intArg "nNew" nNewS
              val prompt = String.concatWith " " rest
              val tok = Bytebpe.fromGpt2 { vocab = readText vocabPath, merges = readText mergesPath }
              val model = Safetensors.parse (readBytes modelPath)
              val gpt = Gpt.fromSafetensors {nHead = nHead, eps = 1E~5} model
              val ids = Bytebpe.encode tok prompt
              val () = if null ids then die "prompt encoded to no tokens" else ()
              val gen = Gpt.generateGreedy gpt {maxNew = nNew} ids
              val text = Bytebpe.decode tok (ids @ gen)
            in
              print (text ^ "\n")
            end
        | _ => die "usage: gpt <model.safetensors> <vocab.json> <merges.txt> <nHead> <nNew> <prompt...>"

  val () =
      main ()
      handle Gpt.Gpt m => die ("gpt: " ^ m)
           | Safetensors.Safetensors m => die ("safetensors: " ^ m)
           | Bytebpe.Bytebpe m => die ("tokenizer: " ^ m)
           | IO.Io {name, ...} => die ("io: cannot read " ^ name)
end

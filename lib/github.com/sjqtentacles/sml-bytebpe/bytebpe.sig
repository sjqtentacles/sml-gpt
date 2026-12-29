(* bytebpe.sig -- GPT-2 byte-level BPE tokenizer in pure Standard ML.

   The GPT-2 tokenizer is byte-level BPE: text is UTF-8 encoded, every byte is
   mapped to a printable "unicode" character (`bytesToUnicode`), the text is
   pre-tokenized by GPT-2's fixed regex, and each piece is merged by the ranked
   BPE merges into vocabulary tokens. Because it operates on bytes, it never
   produces an unknown token and `decode o encode = id` for any input.

   Construct a tokenizer either from an already-parsed vocab + ordered merges
   (`make`, handy for tests and custom vocabularies) or from the contents of a
   GPT-2 `vocab.json` + `merges.txt` (`fromGpt2`, which parses them via sml-json).
   `encode`/`decode` are pure and deterministic -- token ids are integers, so the
   headline output is byte-identical under MLton and Poly/ML.

   Pre-tokenizer scope: `\p{L}`/`\p{N}` are classified for ASCII letters/digits;
   any non-ASCII codepoint is treated as "other" (the `[^\s\p{L}\p{N}]` class).
   This reproduces GPT-2 exactly for ASCII text and for symbols/emoji/punctuation
   (which are not letters/numbers), but NOT for non-ASCII letters or digits. *)

signature BYTEBPE =
sig
  type tokenizer

  exception Bytebpe of string

  (* Build from an explicit vocabulary (token -> id) and merge list in rank
     order (rank = list position; earlier = higher priority). *)
  val make : {vocab : (string * int) list, merges : (string * string) list} -> tokenizer

  (* Build from GPT-2 file *contents*: `vocab` is the text of `vocab.json`
     (a JSON object token -> id), `merges` is the text of `merges.txt` (a header
     line starting with `#`, which may be missing, then one `tokenA tokenB` merge
     per line, in rank order; only the first line can be a header). *)
  val fromGpt2 : {vocab : string, merges : string} -> tokenizer

  (* Encode text to GPT-2 token ids / decode ids back to text. *)
  val encode : tokenizer -> string -> int list
  val decode : tokenizer -> int list -> string

  (* GPT-2's byte<->unicode map (bijection on 0..255). `byteToUnicode` sends a
     byte to its codepoint; `unicodeToByte` inverts it (raises for a codepoint
     not in the image). *)
  val byteToUnicode : int -> int
  val unicodeToByte : int -> int

  (* GPT-2's fixed pre-tokenization split (exposed for inspection/testing);
     the pieces are substrings of the input and concatenate to it. The input
     may be any byte string: a byte that is not part of valid UTF-8 counts as one
     character of the "other" class. *)
  val pretokenize : string -> string list

  val vocabSize : tokenizer -> int
end

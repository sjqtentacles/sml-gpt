(* bytebpe.sml -- GPT-2 byte-level BPE tokenizer.

   encode: pre-tokenize (GPT-2's fixed regex, hand-rolled) -> for each piece, map
   its UTF-8 bytes through GPT-2's byte->unicode table to symbol strings -> apply
   the ranked BPE merges -> look each final symbol up in the vocab. decode inverts
   it. Pure and deterministic (ids are integers), so output is byte-identical
   across MLton and Poly/ML. Lookups use a sorted-vector binary search, so loading
   the full 50k-merge GPT-2 tables is practical. *)

structure Bytebpe :> BYTEBPE =
struct
  structure U = Unicode
  structure J = Json

  exception Bytebpe of string

  (* ---------- GPT-2 byte <-> unicode (bytes_to_unicode) ---------- *)
  fun isPrintableByte b =
      (33 <= b andalso b <= 126) orelse
      (161 <= b andalso b <= 172) orelse
      (174 <= b andalso b <= 255)

  val byteCpVec =                       (* byte (0..255) -> codepoint *)
      let val arr = Array.array (256, 0)
          fun go (b, n) =
              if b > 255 then ()
              else if isPrintableByte b then (Array.update (arr, b, b); go (b + 1, n))
              else (Array.update (arr, b, 256 + n); go (b + 1, n + 1))
      in go (0, 0); Array.vector arr end

  fun byteToUnicode b =
      if 0 <= b andalso b <= 255 then Vector.sub (byteCpVec, b)
      else raise Bytebpe ("byteToUnicode: byte out of range: " ^ Int.toString b)

  val cpToByteList =                    (* codepoint -> byte (256 entries) *)
      Vector.foldli (fn (b, cp, acc) => (cp, b) :: acc) [] byteCpVec
  fun unicodeToByte cp =
      case List.find (fn (c, _) => c = cp) cpToByteList of
          SOME (_, b) => b
        | NONE => raise Bytebpe ("unicodeToByte: codepoint not in image: " ^ Int.toString cp)

  val byteSymVec =                      (* byte -> its 1-symbol string (UTF-8) *)
      Vector.tabulate (256, fn b => U.encodeUtf8 [byteToUnicode b])

  (* ---------- sorted-vector maps (binary search) ---------- *)
  fun msort cmp xs =
      let fun merge ([], ys) = ys
            | merge (xs, []) = xs
            | merge (x :: xs, y :: ys) =
                (case cmp (x, y) of GREATER => y :: merge (x :: xs, ys)
                                  | _       => x :: merge (xs, y :: ys))
          fun split (a :: b :: r) = let val (p, q) = split r in (a :: p, b :: q) end
            | split r = (r, [])
      in case xs of
             [] => [] | [x] => [x]
           | _ => let val (a, b) = split xs in merge (msort cmp a, msort cmp b) end
      end
  fun sortedVec keyCmp kvs =
      Vector.fromList (msort (fn ((k1, _), (k2, _)) => keyCmp (k1, k2)) kvs)
  fun bsearch keyCmp m key =
      let fun go (lo, hi) =
              if lo >= hi then NONE
              else let val mid = (lo + hi) div 2
                       val (k, v) = Vector.sub (m, mid)
                   in case keyCmp (key, k) of
                          EQUAL   => SOME v
                        | LESS    => go (lo, mid)
                        | GREATER => go (mid + 1, hi)
                   end
      in go (0, Vector.length m) end

  type tokenizer =
    { vocab : (string * int) vector,    (* token  -> id,   sorted by token *)
      rev   : (int * string) vector,    (* id     -> token, sorted by id    *)
      ranks : (string * int) vector }   (* "a b"  -> rank, sorted by key    *)

  fun make {vocab, merges} =
      let val v = sortedVec String.compare vocab
          val r = sortedVec Int.compare (List.map (fn (t, i) => (i, t)) vocab)
          fun withRank (_, []) = []
            | withRank (i, (a, b) :: rest) = (a ^ " " ^ b, i) :: withRank (i + 1, rest)
          val ranks = sortedVec String.compare (withRank (0, merges))
      in { vocab = v, rev = r, ranks = ranks } end

  fun vocabSize (t : tokenizer) = Vector.length (#vocab t)

  (* ---------- pre-tokenization (GPT-2 fixed pattern, hand-rolled) ---------- *)
  datatype cls = LET | NUM | SPC | OTH
  fun classify cp =
      if cp = 32 orelse (9 <= cp andalso cp <= 13) then SPC
      else if 48 <= cp andalso cp <= 57 then NUM
      else if (65 <= cp andalso cp <= 90) orelse (97 <= cp andalso cp <= 122) then LET
      else OTH
  fun isRun LET = true | isRun NUM = true | isRun OTH = true | isRun SPC = false

  (* The character at byte offset i of `text`: its codepoint and byte length.
     A byte that starts no valid UTF-8 sequence stands alone, as codepoint ~1
     (which `classify` calls OTH), so any byte string can be tokenized. *)
  fun charAt (text, i) =
      let val b = Char.ord (String.sub (text, i))
          val n = if b < 0xC0 then 1 else if b < 0xE0 then 2
                  else if b < 0xF0 then 3 else 4
      in if b < 0x80 then (b, 1)
         else if i + n > String.size text then (~1, 1)
         else case (U.decodeUtf8 (String.substring (text, i, n))
                    handle U.Malformed _ => []) of
                  [cp] => (cp, n)
                | _    => (~1, 1)
      end

  fun pretokenize text =
      let fun chars (i, acc) =
              if i >= String.size text then List.rev acc
              else let val (c, n) = charAt (text, i)
                   in chars (i + n, (c, i) :: acc) end
          val arr = Vector.fromList (chars (0, []))   (* (codepoint, offset) *)
          val len = Vector.length arr
          fun cp i = #1 (Vector.sub (arr, i))
          fun offset i = if i < len then #2 (Vector.sub (arr, i)) else String.size text
          fun cls i = classify (cp i)
          fun runEnd (c, p) = if p < len andalso cls p = c then runEnd (c, p + 1) else p
          val ordc = Char.ord
          fun contraction i =        (* cp i = 39 ('); SOME end or NONE *)
              if i + 1 >= len then NONE
              else let val c1 = cp (i + 1)
                   in if c1 = ordc #"s" orelse c1 = ordc #"t"
                         orelse c1 = ordc #"m" orelse c1 = ordc #"d" then SOME (i + 2)
                      else if (c1 = ordc #"r" orelse c1 = ordc #"v")
                              andalso i + 2 < len andalso cp (i + 2) = ordc #"e" then SOME (i + 3)
                      else if c1 = ordc #"l" andalso i + 2 < len
                              andalso cp (i + 2) = ordc #"l" then SOME (i + 3)
                      else NONE
                   end
          fun matchClass i =
              let (* the pattern's ` ?` is U+0020 only, not any white space *)
                  val leadSpace = cp i = 32 andalso i + 1 < len andalso isRun (classify (cp (i + 1)))
                  val base = if leadSpace then i + 1 else i
              in if base < len andalso isRun (classify (cp base))
                 then runEnd (classify (cp base), base + 1)
                 else if cls i = SPC then
                        let val j = runEnd (SPC, i) in
                          if j = len then j                 (* trailing whitespace: whole run *)
                          else if j - 1 > i then j - 1      (* leave last space for next token *)
                          else i + 1                        (* lone space before non-space *)
                        end
                 else i + 1
              end
          fun matchAt i =
              if cp i = 39 then (case contraction i of SOME e => e | NONE => matchClass i)
              else matchClass i
          fun loop (i, acc) =
              if i >= len then List.rev acc
              else let val e0 = matchAt i
                       val e = if e0 <= i then i + 1 else e0
                       val piece = String.substring (text, offset i, offset e - offset i)
                   in loop (e, piece :: acc) end
      in if len = 0 then [] else loop (0, []) end

  (* ---------- BPE merge (GPT-2 algorithm) ---------- *)
  fun getPairs (a :: (rest as b :: _)) = (a, b) :: getPairs rest
    | getPairs _ = []
  fun mergePair (first, second) word =
      let fun go [] = []
            | go [x] = [x]
            | go (x :: y :: rest) =
                if x = first andalso y = second then (x ^ y) :: go rest
                else x :: go (y :: rest)
      in go word end
  fun minPair ranks pairs =
      List.foldl
        (fn ((a, b), best) =>
            case bsearch String.compare ranks (a ^ " " ^ b) of
                NONE => best
              | SOME r =>
                  (case best of
                       SOME (br, _) => if r < br then SOME (r, (a, b)) else best
                     | NONE => SOME (r, (a, b))))
        NONE pairs
  fun bpe ranks word =
      if length word < 2 then word
      else case minPair ranks (getPairs word) of
               NONE => word
             | SOME (_, pair) => bpe ranks (mergePair pair word)

  (* ---------- encode / decode ---------- *)
  fun encodePiece (t : tokenizer) piece =
      let val syms = List.map (fn c => Vector.sub (byteSymVec, Char.ord c)) (String.explode piece)
      in List.map
           (fn s => case bsearch String.compare (#vocab t) s of
                        SOME id => id
                      | NONE => raise Bytebpe ("encode: token not in vocab: " ^ s))
           (bpe (#ranks t) syms)
      end
  fun encode t text = List.concat (List.map (encodePiece t) (pretokenize text))

  fun decode (t : tokenizer) ids =
      let val strs = List.map
                       (fn id => case bsearch Int.compare (#rev t) id of
                                     SOME s => s
                                   | NONE => raise Bytebpe ("decode: id not in vocab: " ^ Int.toString id))
                       ids
          val cps = U.decodeUtf8 (String.concat strs)
      in String.implode (List.map (fn cp => Char.chr (unicodeToByte cp)) cps) end

  (* ---------- GPT-2 file loading ---------- *)
  fun fromGpt2 {vocab, merges} =
      let val vfields =
              case J.parseJson vocab of
                  CharParsec.Ok (J.JObj fs) => fs
                | CharParsec.Ok _ => raise Bytebpe "vocab.json: expected a JSON object"
                | CharParsec.Err e => raise Bytebpe ("vocab.json: " ^ CharParsec.errorToString e)
          val vlist =
              List.map (fn (k, J.JInt n) =>
                             (k, IntInf.toInt n handle Overflow => raise Bytebpe "vocab.json: id out of range")
                         | (k, _) => raise Bytebpe ("vocab.json: non-integer id for token: " ^ k))
                       vfields
          (* Only the first line can be the `#version` header: further down, a
             line starting with # is a merge whose left token does. *)
          fun dropHeader (l :: ls) = if String.isPrefix "#" l then ls else l :: ls
            | dropHeader [] = []
          val mlist =
              List.map
                (fn line =>
                    case String.tokens (fn c => c = #" ") line of
                        [a, b] => (a, b)
                      | _ => raise Bytebpe ("merges.txt: expected 'a b', got: " ^ line))
                (dropHeader
                   (String.tokens (fn c => c = #"\n" orelse c = #"\r") merges))  (* tolerate CRLF *)
      in make {vocab = vlist, merges = mlist} end
end

# Position review and full FEN

After recognition, tap any square to replace or remove its piece. The review
board stays in canonical a8-to-h1 order, with White at the bottom, regardless of
the orientation sent to BoardSnap. **Side to move** is a separate, required choice.

The app stores game metadata locally. BoardSnap still receives only image, mode
and view, and returns only `piecePlacement`.

## Metadata and defaults

- **Side to move:** initially unset. Choose White or Black; image orientation does
  not supply this value.
- **Castling rights:** initially none. Select each standard-chess right only if
  that king and rook have never moved. Having the pieces on their original squares
  is necessary but does not prove that the right remains. An occupied path or a
  current check does not remove a right; these affect whether castling is legal
  on the current move.
- **En passant:** initially None. Available targets match the selected turn and
  board geometry. Set one only if the last move was the corresponding double pawn
  push. This is the intermediate square, not the pawn's destination. FEN preserves
  this target even when no neighboring pawn can capture, or the capture is pinned.
  Unknown history is not reconstructed. Changing pieces or turn can invalidate a
  selected target; it remains visible until corrected or cleared.
- **Counters:** default to halfmove clock 0 and fullmove number 1. Both are editable
  (0–9999 and 1–9999 respectively). The halfmove clock counts plies since the last
  pawn move or capture and affects draw rules; the fullmove number increments after
  Black's move. Defaults are assumptions for a new analysis, not recognized history.

For example, after explicitly confirming the turn and all four castling rights:

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

**Copy full FEN** exports all six fields only when validation passes. The separate
**Copy piece placement** action remains available for the reviewed first field,
including during corrections to an invalid position. **Open analysis board** uses
the same validation gate, takes a snapshot of all six FEN fields and opens a local
legal-move session. Returning from analysis preserves the reviewed board and its
metadata. See [analysis board](ANALYSIS_BOARD.md). The analysis board now includes [Stockfish evaluation](STOCKFISH.md).

## Validation

`ReviewedPosition` is independent of widgets and validates:

- 64 valid squares, exactly one king per color and nonadjacent kings.
- No pawns on rank 1 or 8, no more than eight pawns or sixteen pieces per side.
- Enough missing pawns for the minimum required promotions. Bishops of the same
  square color are counted separately.
- Selected castling rights have the matching king and rook on their original
  standard-chess squares. Chess960 and other variants are outside this editor.
- Integer counters within the supported ranges.
- The king of the side that just moved is not attacked. Check on the side to move,
  checkmate, stalemate and insufficient material are valid for analysis. Three or
  more simultaneous checking pieces are rejected.
- An en passant target has the correct rank/turn, is empty, has the opposing pawn
  behind it and an empty origin square, and uses halfmove clock 0. Reconstructing
  and playing the preceding double push must be legal, including king safety.

The `chess` package supplies attack detection and legal move generation on native
and web. The domain performs its own explicit validation before loading a position
into that engine. Validation checks static consistency for analysis; it does not
prove full reachability from the initial position or infer historical castling,
move numbers, repetition or prior captures.

Edits revalidate immediately and prevent full FEN export while invalid. Piece
corrections and failed/cancelled image requests retain metadata. A new accepted
image removes the previous review; a successful recognition starts fresh metadata
with the defaults above. Editing and full FEN copy are disabled during recognition.

## Verification

```bash
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://YOUR-SERVER
```

`reviewed_position_test.dart` covers valid and invalid positions, checks,
promotions, castling, en passant and exact FEN output. `position_review_flow_test.dart`
covers live piece corrections, metadata changes, clipboard content, retry/reset
behavior, busy controls and English/Spanish messages. Physical-device testing of
the complete camera/network flow remains necessary.

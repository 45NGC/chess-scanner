# Analysis board

Recognize an image, correct its pieces and complete the game metadata. When the
position passes validation, **Open analysis board** opens a snapshot of the full
reviewed FEN, including turn, castling rights, en passant target and counters.
The board always displays White at the bottom, as in position review.

## Moves and navigation

- Tap a piece of the side to move to show its legal destinations. Tap a marked
  square to move. Tap the selected piece again to deselect it, or another movable
  piece of the same side to select it. Illegal moves do not change the position.
- Standard castling moves the king and rook; select the king's destination (g1,
  c1, g8 or c8). Castling rights, blocked paths and attacked squares are respected.
- En passant captures remove the opposing pawn and expire when unused.
- Promotion asks for queen, rook, bishop or knight, for either color. Cancelling
  leaves the board and move line unchanged; there is no automatic queen choice.
- **Previous move** and **Next move** navigate the recorded line. They restore
  every FEN field, not just piece placement. Next is available only when there is
  a recorded move to replay; it does not calculate or invent a continuation.
- **Return to original position** restores the exact reviewed FEN while retaining
  the line for replay. **Go to the last move** returns to the end of that line.
- Tap a move in the list to display the position after that move. The selected
  chip identifies the current point; the last move is highlighted on the board.
- Playing a legal move after going back replaces all subsequent moves. The app
  maintains one line rather than a tree of variations. Invalid or cancelled moves
  never truncate the line.

Moves use standard SAN, with the original move number and the correct `...` prefix
when Black moves first. Piece letters in SAN remain English in both UI languages.
The screen shows the side to move, check, checkmate or stalemate, and the full FEN
of the currently displayed position. Mate and stalemate have no legal moves, but
history navigation remains available. Draw claims/repetition adjudication are not
a game-management flow here; positions with legal moves can still be explored.

Analysis uses local rules and sends no images, FENs or moves to BoardSnap. It
leaves the reviewed position unchanged. The back arrow returns to review with
all corrections and metadata intact. Closing the analysis screen discards its
session; reopening starts from the reviewed position. There is no persistent
analysis history or automatic opponent. Stockfish supplies bounded local evaluation,
best move and principal variation; see [Stockfish](STOCKFISH.md).

## Implementation

`features/analysis/domain/analysis_session.dart` owns a private `chess` rules
engine, the immutable original FEN, one immutable view of the move line and its
cursor. The session accepts only a `ReviewedPosition` that can build a validated
FEN. It applies moves from legal move generation, records SAN and move numbers,
and uses engine undo/replay to preserve castling, captured pieces, promotions,
en passant and counters. Invalid input cannot modify history or bypass legality.

`features/analysis/presentation/analysis_page.dart` owns selection, promotion and
navigation controls. `shared/presentation/chess_board.dart` renders the canonical
board for both review and analysis. Position review enables the route only when
valid and not busy. Stockfish adapters and lifecycle control are described in
[Stockfish](STOCKFISH.md). The BoardSnap HTTP contract is unchanged.

## Verification

```bash
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://YOUR-SERVER
```

`analysis_session_test.dart` checks exact FEN restoration, branching, illegal and
pinned moves, both castling sides, capture of a rook with castling rights, en passant
for both colors, all eight promotion choices, mate/stalemate and Black-first SAN.
`analysis_page_test.dart` checks the review route, isolation of reviewed metadata,
a phone-sized layout, legal destinations, navigation, promotion cancellation,
English/Spanish status and absence of extra recognition requests. Existing review
and scan tests cover the shared board rendering and disabled actions during upload.
Real-device camera/network and native-engine runtime checks remain separate work.

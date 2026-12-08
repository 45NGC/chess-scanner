# Stockfish integration

The analysis screen automatically evaluates the displayed position. Stockfish runs
locally: `multistockfish` 0.7.1 / light 0.2.1 on Android and iOS, and vendored
Stockfish.js 19.0.1 lite-single WASM in a dedicated web worker. Desktop native
platforms show an unavailable message while legal-move analysis still works.
The light engines trade some strength for a small bundled neural network. Native
and web results are not promised to be numerically identical.

Recognition still uploads an image to BoardSnap. Stockfish sends no FEN or moves
to that service or any remote engine. No server/API key is needed for evaluation.
The web engine files are served with the app, not downloaded from a CDN at runtime.

## Results

- Evaluation is always from White's point of view: positive favours White,
  negative favours Black. Centipawns are displayed as pawns (`+0.35`).
- `+M3` means White has mate in three; `-M2` means Black has mate in two. These
  scores are engine estimates at the displayed depth, not guarantees.
- Best move and principal variation use SAN. At most twelve plies are displayed.
  Every displayed variation move is checked for legality against the current
  position, including castling, en passant and underpromotion.
- Only the main variation and exact-score info lines are accepted; other MultiPV
  lines, score bounds and diagnostic strings do not replace the displayed score.
- Moving, undoing, redoing or choosing a history entry clears previous results and
  requests a new search. The root FEN plus the moves up to the current cursor are
  sent to Stockfish, preserving analysis-line history.
- A best move is a suggestion, not an automatic move. Mate and stalemate have no
  search or suggestion. The board remains usable on initialization/search errors;
  Retry analysis starts a fresh engine when necessary.

## Resources and lifecycle

Search defaults are fixed in `StockfishController`: one search thread, 16 MiB hash,
MultiPV 1, maximum depth 20 and `go movetime 2000`. Search stops at the first limit.
The hash limit is not a cap on total process memory: WASM, NNUE, native libraries,
Flutter and native I/O/helper threads also require resources.

Position changes are debounced for 150 ms. One search runs at a time. A new request
invalidates old output immediately and sends `stop`; its successor waits for the
previous `bestmove` acknowledgement, since UCI output has no request ID. Queued
intermediate positions are skipped. UI result publication is throttled to 100 ms.

Initialization/handshake has a 15-second deadline (the native package also has its
own startup timeout). Search completion has a five-second watchdog. A timeout,
broken stream or invalid best move closes the transport and offers retry. Errors
are shown before waiting for resource cleanup.

Leaving the analysis route cancels timers/listeners, stops search and closes the
native handle or terminates the worker, including when startup is incomplete.
Going inactive/hidden/paused also stops work and releases the engine; returning to
the foreground re-evaluates the latest position. Native close/reopen is serialized
so a new route waits for its predecessor's engine slot to be freed. An unresponsive
native engine is subject to the library's bounded quit behavior; pathological
native failures can require restarting the app.

## Build and distribution

```bash
flutter pub get
python3 tool/verify_stockfish_web.py
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://YOUR-SERVER
flutter build apk --debug --target-platform android-arm64
```

`web/stockfish/` contains the pinned JavaScript, WASM, GPL license and manifest with
SHA-256 hashes. They add about 1.9 MB before compression. They are required release
files and should be committed. To restore their exact pinned bytes, run
`python3 tool/verify_stockfish_web.py --download`. Python is only needed for this
optional verification/restoration tool, not for the Flutter app.

Serve the whole web build, including `stockfish/`, with `.wasm` MIME type
`application/wasm`. The worker respects the document base URL, including deployment
under a subdirectory. This single-thread engine does not require SharedArrayBuffer,
COOP or COEP headers. A browser with WebAssembly support and an allowed same-origin
worker is required; any restrictive CSP must allow that worker and WASM.

The native plugin includes its light NNUE; no model download is needed at runtime.
The current iOS target is 13.0, matching the package. iOS compilation and device
runtime checks require macOS/Xcode and were not performed on this Linux host.
See [third-party notices](../../THIRD_PARTY_NOTICES.md) for engine source/license.

## Verification

- `stockfish_test.dart`: score perspective, mate, legal PV, resource commands,
  stale-output rejection, serialization, rapid navigation, lifecycle, startup
  changes, timeout, disposal and retry.
- `stockfish_panel_test.dart`: translated display, board isolation, move updates,
  closing during search, backgrounding and usable board on errors.
- Existing analysis/recognition tests retain their coverage of legal moves and
  BoardSnap request behavior. Two live BoardSnap checks remain opt-in.

A real Chrome worker smoke check produced depth-20 evaluation and a legal best
move. A second check used the compiled Flutter app with a mocked BoardSnap response
and the real Stockfish worker: it displayed evaluation/best move/PV, started a new
search after e2-e4, sent stop and terminated the worker when returning to review,
with no browser page errors. The Android arm64 debug APK compiled. Full native Android/iOS runtime,
battery behavior and longer repeated-navigation sessions still need device tests.

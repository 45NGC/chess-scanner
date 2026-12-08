# Architecture

`lib/app/` owns bootstrap, theme, locale settings and English/Spanish localization.
`features/home/` opens the recognition flow.

```text
features/scan/
  data/scan_image_picker.dart      native camera/gallery, Android source recovery
  data/boardsnap_client.dart       multipart HTTP, deadlines, errors, validation
  domain/piece_placement.dart      canonical placement decoding/encoding
  domain/reviewed_position.dart    standard-chess draft, checks and six-field FEN
  presentation/scan_page.dart      picker, preview, mode/view controls, review
  presentation/position_review_form.dart  local metadata, FEN, analysis entry
features/analysis/
  domain/analysis_session.dart     legal moves and one navigable analysis line
  data/stockfish_*.dart           native/web/unsupported transports
  domain/engine_evaluation.dart    White scores and legal SAN variation
  domain/stockfish_controller.dart bounded searches, cancellation and ownership
  presentation/stockfish_panel.dart lifecycle, result display and retry
  presentation/analysis_page.dart  board, promotion, status and history controls
shared/presentation/chess_board.dart  canonical board rendering and highlights
```

Image selection uses image_picker/XFile bytes on Android, iOS and web. Android
lost picker data is recovered when opening the scan screen. The client uploads
only after the user presses Recognize, accepts a single request at a time, and
closes requests when leaving the screen. Language and HTTP code remain separate.

BoardSnap owns detection, perspective correction, segmentation, orientation and
classification. The app owns mode/view selection, user corrections and export.
No models, per-square confidence, local recognition or reference-piece labeling
are part of this integration. The review board uses canonical a8-to-h1 order.
Still-photo capture is implemented on Android/iOS. The local review form collects
FEN metadata and uses the domain validator before exporting. The `chess` package
supplies attack detection and legal moves on native and web; the domain adds
explicit material, castling and en passant checks. AnalysisSession receives an
immutable validated review and keeps its own rules engine, cursor and move line.
Undo/redo restores the full game state; a new continuation replaces future moves.
The analysis route performs no HTTP requests and never writes back into review.
Stockfish runs locally through a separate UCI transport: native light engine on
Android/iOS, single-thread WASM worker on web. A controller serializes searches,
normalizes scores to White, validates PV moves and closes the engine on exit or
backgrounding. No engine work runs in the UI isolate. Continuous live scanning
remains future work. Camera images default to photo
mode and are previewed before any explicit upload.

Run `flutter analyze` and `flutter test`. Tests cover multipart fields/bytes,
structured errors, malformed responses, timeout, square order, import, editing,
failed retries preserving corrections and picker cancellation. Native permissions,
real picker behavior and connectivity must also be checked on physical devices.

# Third-party engine notices

This application uses Stockfish and Stockfish.js under GPL-3.0. Copyright notices
in the vendored JavaScript and native dependencies are preserved.

- Native integration: `multistockfish` 0.7.1, light engine `multistockfish_light`
  0.2.1, source and license: https://github.com/lichess-org/dart-multistockfish .
  Exact Dart dependencies are pinned in `pubspec.lock`. The installed package
  includes the modified native engine sources and embedded light NNUE.
- Web integration: Stockfish.js npm 19.0.1, lite-single engine, source:
  https://github.com/nmrugg/stockfish.js/tree/v19.0.1 . Upstream Stockfish sources:
  https://github.com/official-stockfish/Stockfish . Stockfish.js copyright is held
  by Chess.com, LLC (2026), based on Stockfish by T. Romstad, M. Costalba,
  J. Kiiski, G. Linscott and other contributors. Light nets are credited to
  Chris Bao (sscg13) in the engine header.
- The complete GPL text for the web engine is included at
  [web/stockfish/Copying.txt](web/stockfish/Copying.txt). Versioned download URLs,
  sizes and SHA-256 checksums are recorded in
  [web/stockfish/manifest.json](web/stockfish/manifest.json). The files are
  unmodified distribution artifacts.

Source and build instructions accompany the upstream repositories above. Preserve
these notices and provide the corresponding sources and licenses when distributing
these engines. This notice does not change the application's existing license.

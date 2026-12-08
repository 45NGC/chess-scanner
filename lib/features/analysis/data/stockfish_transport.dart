export 'stockfish_unsupported.dart'
    if (dart.library.io) 'stockfish_native.dart'
    if (dart.library.js_interop) 'stockfish_web.dart';

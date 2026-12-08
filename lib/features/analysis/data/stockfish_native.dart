import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:multistockfish/multistockfish.dart';

import 'uci_transport.dart';

UciTransport createStockfishTransport() {
    if (defaultTargetPlatform != TargetPlatform.android && defaultTargetPlatform != TargetPlatform.iOS) {
        throw UnsupportedError('Native Stockfish is supported on Android and iOS.');
    }
    return NativeStockfishTransport();
}

class NativeStockfishTransport implements UciTransport {
    // A route may reopen before its predecessor has finished quitting.
    static Future<void> _released = Future.value();
    final _lines = StreamController<String>.broadcast();
    Stockfish? _engine;
    StreamSubscription<String>? _subscription;
    Future<void>? _starting;
    Future<void>? _closing;
    bool _closed = false;

    @override
    Stream<String> get lines => _lines.stream;

    @override
    Future<void> start() => _starting ??= _start();

    Future<void> _start() async {
        final previousRelease = _released;
        await previousRelease;
        if (_closed) return;
        final engine = await Stockfish.create(flavor: StockfishFlavor.light);
        _engine = engine;
        if (_closed) {
            await engine.dispose();
            return;
        }
        _subscription = engine.stdout.listen(_lines.add, onError: _lines.addError,
            onDone: () { if (!_closed) _lines.addError(StateError('Stockfish exited.')); });
    }

    @override
    void send(String command) {
        if (_closed || _engine == null) throw StateError('Stockfish is closed.');
        _engine!.stdin = command;
    }

    @override
    Future<void> close() {
        _closed = true;
        return _closing ??= (_released = _close());
    }

    Future<void> _close() async {
        try {
            await _starting;
        }
        catch (_) { /* A failed startup has already released its native slot. */ }
        try {
            if (_engine?.state.value == StockfishState.ready) _engine!.stdin = 'stop';
        }
        catch (_) { /* A failed stdin still needs its handle disposed. */ }
        try {
            await _engine?.dispose();
        }
        catch (_) { /* Never leave the next route waiting on a failed quit. */ }
        finally {
            await _subscription?.cancel();
            await _lines.close();
        }
    }
}

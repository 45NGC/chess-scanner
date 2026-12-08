import 'dart:async';

import 'package:chess_scanner/features/analysis/data/uci_transport.dart';

class FakeUciTransport implements UciTransport {
    final controller = StreamController<String>.broadcast(sync: true);
    final commands = <String>[];
    Completer<void>? startup;
    bool closed = false;
    bool autoStop = false;
    bool failStart = false;
    bool ignoreHandshake = false;

    @override
    Stream<String> get lines => controller.stream;
    @override
    Future<void> start() async {
        if (failStart) throw StateError('startup failed');
        await startup?.future;
    }
    void emit(String line) { if (!closed) controller.add(line); }
    @override
    void send(String command) {
        if (closed) throw StateError('already closed');
        commands.add(command);
        if (command == 'uci' && !ignoreHandshake) scheduleMicrotask(() => emit('uciok'));
        if (command == 'isready' && !ignoreHandshake) scheduleMicrotask(() => emit('readyok'));
        if (command == 'stop' && autoStop) scheduleMicrotask(() => emit('bestmove e2e4'));
    }
    @override
    Future<void> close() async {
        if (closed) return;
        closed = true;
        await controller.close();
    }
}

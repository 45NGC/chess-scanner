import 'dart:async';
import 'dart:js_interop';

import 'package:web/web.dart' as web;

import 'uci_transport.dart';

UciTransport createStockfishTransport() => WebStockfishTransport();

class WebStockfishTransport implements UciTransport {
    final _lines = StreamController<String>.broadcast();
    web.Worker? _worker;
    bool _closed = false;

    @override
    Stream<String> get lines => _lines.stream;

    @override
    Future<void> start() async {
        if (_closed) return;
        final uri = Uri.parse(web.document.baseURI).resolve('stockfish/stockfish-19-lite-single.js');
        final worker = web.Worker(uri.toString().toJS);
        _worker = worker;
        worker.onmessage = ((web.MessageEvent event) {
            if (_closed) return;
            final data = event.data.dartify();
            if (data is String) {
                for (final line in data.split('\n')) {
                    if (line.trim().isNotEmpty) _lines.add(line.trim());
                }
            }
        }).toJS;
        worker.onerror = ((web.Event event) {
            if (!_closed) _lines.addError(StateError('Could not load the Stockfish worker.'));
        }).toJS;
    }

    @override
    void send(String command) {
        if (_closed || _worker == null) throw StateError('Stockfish is closed.');
        _worker!.postMessage(command.toJS);
    }

    @override
    Future<void> close() async {
        if (_closed) return;
        _closed = true;
        _worker?.terminate();
        _worker = null;
        await _lines.close();
    }
}

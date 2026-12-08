import 'dart:async';

import 'package:flutter/foundation.dart';

import '../data/uci_transport.dart';
import 'engine_evaluation.dart';

enum StockfishPhase { idle, starting, searching, complete, paused, error, unsupported }

/// One bounded search at a time. UCI has no request IDs, so a stopped search
/// must deliver bestmove before another position can be sent to that engine.
class StockfishController extends ChangeNotifier {
    StockfishController({required this.createTransport,
        this.debounce = const Duration(milliseconds: 150),
        this.handshakeTimeout = const Duration(seconds: 15),
        this.searchTimeout = const Duration(seconds: 5)});

    final UciTransport Function() createTransport;
    final Duration debounce;
    final Duration handshakeTimeout;
    final Duration searchTimeout;
    static const hashMiB = 16;
    static const threads = 1;
    static const moveTimeMs = 2000;
    static const maxDepth = 20;

    StockfishPhase phase = StockfishPhase.idle;
    EngineEvaluation? evaluation;
    EnginePosition? position;
    UciTransport? _transport;
    StreamSubscription<String>? _subscription;
    Completer<String>? _reply;
    bool Function(String)? _matches;
    Future<void> _queue = Future.value();
    Future<void> _closed = Future.value();
    Timer? _debounce;
    Timer? _publish;
    EngineEvaluation? _pending;
    EngineEvaluation? _latest;
    EnginePosition? _active;
    Object? _fault;
    int _revision = 0;
    int _activeRevision = -1;
    bool _searching = false;
    bool _stopping = false;
    bool _ready = false;
    bool _paused = false;
    bool _disposed = false;

    Future<void> get closed => _closed;

    void analyze(EnginePosition next) {
        if (_disposed) return;
        position = next;
        final revision = ++_revision;
        _clearTimers();
        evaluation = null;
        _stopSearch();
        phase = _paused ? StockfishPhase.paused : next.hasLegalMoves ? StockfishPhase.starting : StockfishPhase.complete;
        notifyListeners();
        if (_paused || !next.hasLegalMoves) return;
        _debounce = Timer(debounce, () {
            _queue = _queue.then((_) => _run(next, revision));
        });
    }

    void retry() {
        final next = position;
        if (next != null) analyze(next);
    }

    void pause() {
        if (_disposed || _paused) return;
        _paused = true;
        _revision++;
        _clearTimers();
        _stopSearch();
        phase = StockfishPhase.paused;
        notifyListeners();
        _queue = _queue.then((_) => _closeTransport());
    }

    void resume() {
        if (_disposed || !_paused) return;
        _paused = false;
        retry();
    }

    bool _current(int revision) => !_disposed && !_paused && revision == _revision;

    Future<void> _run(EnginePosition next, int revision) async {
        if (!_current(revision)) return;
        try {
            if (_fault != null) await _closeTransport();
            if (!_ready) {
                if (_transport != null) await _closeTransport();
                if (!_current(revision)) return;
                _transport = createTransport();
                _subscription = _transport!.lines.listen(_onLine, onError: _onFault,
                    onDone: () { if (!_disposed) _onFault(StateError('Stockfish output closed.')); });
                await _transport!.start();
                if (!_current(revision)) return;
                await _exchange((line) => line == 'uciok', ['uci'], handshakeTimeout);
                if (!_current(revision)) return;
                await _exchange((line) => line == 'readyok', [
                    'setoption name Threads value $threads',
                    'setoption name Hash value $hashMiB',
                    'setoption name MultiPV value 1',
                    'ucinewgame', 'isready',
                ], handshakeTimeout);
                _ready = true;
            }
            if (!_current(revision)) return;
            _active = next;
            _activeRevision = revision;
            _latest = null;
            _searching = true;
            _stopping = false;
            phase = StockfishPhase.searching;
            notifyListeners();
            final bestLine = await _exchange((line) => line.startsWith('bestmove '),
                [next.command, 'go movetime $moveTimeMs depth $maxDepth'], searchTimeout);
            _searching = false;
            _stopping = false;
            if (!_current(revision)) return;
            _publish?.cancel();
            final best = bestLine.split(RegExp(r'\s+'))[1];
            evaluation = _latest?.withBestMove(best) ?? EngineEvaluation.fromBestMove(next, best);
            if (evaluation == null) throw StateError('Stockfish returned an illegal best move.');
            phase = StockfishPhase.complete;
            notifyListeners();
        }
        catch (error) {
            if (_current(revision)) {
                evaluation = null;
                phase = error is UnsupportedError ? StockfishPhase.unsupported : StockfishPhase.error;
                notifyListeners();
            }
            await _closeTransport();
        }
        finally {
            _active = null;
            _searching = false;
        }
    }

    Future<String> _exchange(bool Function(String) matches, List<String> commands, Duration timeout) async {
        final reply = Completer<String>();
        _reply = reply;
        _matches = matches;
        final response = reply.future.timeout(timeout);
        try {
            try {
                for (final command in commands) {
                    if (_disposed) throw StateError('Analysis closed.');
                    _transport!.send(command);
                }
            }
            catch (error) {
                if (!reply.isCompleted) reply.completeError(error);
            }
            return await response;
        }
        finally {
            if (identical(_reply, reply)) {
                _reply = null;
                _matches = null;
            }
        }
    }

    void _onLine(String raw) {
        final line = raw.trim();
        if (_disposed) return;
        if (_reply != null && !_reply!.isCompleted && (_matches?.call(line) ?? false)) {
            _reply!.complete(line);
        }
        final active = _active;
        if (active == null || !_searching || !_current(_activeRevision)) return;
        final update = EngineEvaluation.fromInfo(line, active);
        if (update == null || update.depth < (_latest?.depth ?? 0)) return;
        _latest = update;
        _pending = update;
        _publish ??= Timer(const Duration(milliseconds: 100), () {
            _publish = null;
            if (_current(_activeRevision) && _pending != null) {
                evaluation = _pending;
                notifyListeners();
            }
        });
    }

    void _onFault(Object error) {
        _fault = error;
        final reply = _reply;
        if (reply != null && !reply.isCompleted) reply.completeError(error);
    }

    void _stopSearch() {
        if (!_searching || _stopping || _transport == null) return;
        _stopping = true;
        try {
            _transport!.send('stop');
        }
        catch (error) {
            _onFault(error);
        }
    }

    void _clearTimers() {
        _debounce?.cancel();
        _publish?.cancel();
        _publish = null;
        _pending = null;
    }

    Future<void> _closeTransport() async {
        _ready = false;
        _searching = false;
        _stopping = false;
        _fault = null;
        final transport = _transport;
        _transport = null;
        final cancellation = _subscription?.cancel();
        _subscription = null;
        // Start releasing the engine immediately, before awaiting stream cleanup.
        final closing = transport?.close();
        try {
            await cancellation;
            await closing;
        }
        catch (_) { /* A failed engine must not break board navigation or exit. */ }
    }

    @override
    void dispose() {
        if (_disposed) return;
        _disposed = true;
        _revision++;
        _clearTimers();
        _stopSearch();
        final reply = _reply;
        if (reply != null && !reply.isCompleted) reply.completeError(StateError('Analysis closed.'));
        // Closing the transport also terminates startup and releases its worker
        // or native handle; no UI listener survives this call.
        _closed = _closeTransport();
        super.dispose();
    }
}

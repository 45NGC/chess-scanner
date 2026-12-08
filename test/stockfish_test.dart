import 'dart:async';

import 'package:chess_scanner/features/analysis/domain/analysis_session.dart';
import 'package:chess_scanner/features/analysis/domain/engine_evaluation.dart';
import 'package:chess_scanner/features/analysis/domain/stockfish_controller.dart';
import 'package:flutter_test/flutter_test.dart';

import 'analysis_session_test.dart' show positionFromFen, initialFen;
import 'support/fake_uci_transport.dart';

EnginePosition position([String fen = initialFen]) => EnginePosition.fromSession(AnalysisSession(positionFromFen(fen)));
Future<void> settle() => Future<void>.delayed(const Duration(milliseconds: 12));
StockfishController engine(FakeUciTransport transport) => StockfishController(
    createTransport: () => transport, debounce: Duration.zero,
    handshakeTimeout: const Duration(milliseconds: 100), searchTimeout: const Duration(milliseconds: 200));

void main() {
    test('centipawns and mate use White perspective, and PV is converted to legal numbered SAN', () {
        final white = EngineEvaluation.fromInfo('info depth 12 score cp 35 pv e2e4 e7e5 g1f3', position())!;
        expect(white.score, '+0.35');
        expect(white.bestMove, 'e4');
        expect(white.variation, '1. e4 e5 2. Nf3');
        final blackPosition = position('4k3/8/8/8/8/8/8/4K3 b - - 0 42');
        final black = EngineEvaluation.fromInfo('info depth 9 score cp 72 pv e8d8', blackPosition)!;
        expect(black.score, '-0.72');
        expect(black.variation, '42... Kd8');
        expect(EngineEvaluation.fromInfo('info depth 9 score mate -3 pv e8d8', blackPosition)!.score, '+M3');
        expect(EngineEvaluation.fromInfo('info depth 9 score mate 2 pv e8d8', blackPosition)!.score, '-M2');
    });

    test('invalid, secondary, bound-only or illegal PV output cannot become a suggestion', () {
        for (final line in ['', 'info string score cp 0 depth 2 pv e2e4',
            'info depth 2 multipv 2 score cp 9 pv e2e4',
            'info depth 2 score cp 9 lowerbound pv e2e4', 'info depth 2 score cp 9 upperbound pv e2e4',
            'info depth x score cp 9 pv e2e4', 'info depth 2 score cp x pv e2e4',
            'info depth 2 score cp 9 pv e2e5', 'bestmove e2e4']) {
            expect(EngineEvaluation.fromInfo(line, position()), isNull, reason: line);
        }
        final truncated = EngineEvaluation.fromInfo('info depth 2 score cp 0 pv e2e4 e7e9', position())!;
        expect(truncated.san, ['e4']);
        expect(truncated.withBestMove('d2d4')!.san, ['d4']);
    });

    test('PV legality includes castling, en passant and promotion', () {
        final fixtures = {
            '4k3/8/8/8/8/8/8/4K2R w K - 0 1': ['e1g1', 'O-O'],
            '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2': ['e5d6', 'exd6'],
            '4k3/P7/8/8/8/8/8/4K3 w - - 0 1': ['a7a8n', 'a8=N'],
        };
        for (final entry in fixtures.entries) {
            final update = EngineEvaluation.fromInfo('info depth 3 score cp 0 pv ${entry.value[0]}', position(entry.key));
            expect(update!.bestMove, entry.value[1]);
        }
    });

    test('search is initialized with fixed limits and retains root plus played moves', () async {
        final transport = FakeUciTransport();
        final controller = engine(transport);
        final session = AnalysisSession(positionFromFen(initialFen));
        session.play(const AnalysisMove('e2', 'e4'));
        controller.analyze(EnginePosition.fromSession(session));
        await settle();
        expect(transport.commands, containsAllInOrder(['uci', 'setoption name Threads value 1',
            'setoption name Hash value 16', 'setoption name MultiPV value 1', 'isready',
            'position fen $initialFen moves e2e4', 'go movetime 2000 depth 20']));
        transport.emit('info depth 8 score cp 14 pv e7e5');
        transport.emit('bestmove e7e5 ponder g1f3');
        await settle();
        expect(controller.phase, StockfishPhase.complete);
        expect(controller.evaluation!.score, '-0.14');
        expect(controller.evaluation!.bestMove, 'e5');
        controller.dispose();
        await controller.closed;
        expect(transport.closed, isTrue);
    });

    test('stopped output is discarded and bestmove acknowledgement precedes the next search', () async {
        final transport = FakeUciTransport();
        final controller = engine(transport);
        controller.analyze(position());
        await settle();
        transport.emit('info depth 4 score cp 20 pv e2e4');
        final session = AnalysisSession(positionFromFen(initialFen))..play(const AnalysisMove('e2', 'e4'));
        controller.analyze(EnginePosition.fromSession(session));
        await settle();
        expect(transport.commands.where((c) => c.startsWith('go ')).length, 1);
        expect(transport.commands.last, 'stop');
        expect(controller.evaluation, isNull);
        transport.emit('info depth 15 score cp 900 pv d2d4');
        transport.emit('bestmove d2d4');
        await settle();
        expect(transport.commands.where((c) => c.startsWith('go ')).length, 2);
        expect(controller.evaluation, isNull);
        transport.emit('info depth 6 score cp -23 pv e7e5');
        transport.emit('bestmove e7e5');
        await settle();
        expect(controller.evaluation!.position.fen, session.fen);
        expect(controller.evaluation!.score, '+0.23');
        controller.dispose();
        await controller.closed;
    });

    test('rapid navigation skips intermediate queued searches', () async {
        final transport = FakeUciTransport();
        final controller = engine(transport);
        controller.analyze(position());
        await settle();
        final session = AnalysisSession(positionFromFen(initialFen))..play(const AnalysisMove('e2', 'e4'));
        controller.analyze(EnginePosition.fromSession(session));
        await settle();
        session.play(const AnalysisMove('e7', 'e5'));
        controller.analyze(EnginePosition.fromSession(session));
        await settle();
        transport.emit('bestmove e2e4');
        await settle();
        expect(transport.commands.where((c) => c.startsWith('position ')).last,
            'position fen $initialFen moves e2e4 e7e5');
        expect(transport.commands.where((c) => c.startsWith('go ')).length, 2);
        controller.dispose();
        await controller.closed;
    });

    test('background pause stops search and releases transport; resume starts a fresh engine', () async {
        final transports = <FakeUciTransport>[];
        final controller = StockfishController(createTransport: () {
            final transport = FakeUciTransport()..autoStop = true;
            transports.add(transport);
            return transport;
        }, debounce: Duration.zero);
        controller.analyze(position());
        await settle();
        controller.pause();
        await settle();
        expect(transports.single.commands.last, 'stop');
        expect(transports.single.closed, isTrue);
        expect(controller.phase, StockfishPhase.paused);
        controller.resume();
        await settle();
        expect(transports.length, 2);
        expect(controller.phase, StockfishPhase.searching);
        controller.dispose();
        await controller.closed;
        expect(transports.last.closed, isTrue);
    });

    test('startup, handshake and search failures release resources and permit retry', () async {
        final transports = <FakeUciTransport>[];
        final controller = StockfishController(createTransport: () {
            final transport = FakeUciTransport()..ignoreHandshake = transports.isEmpty;
            transports.add(transport);
            return transport;
        }, debounce: Duration.zero, handshakeTimeout: const Duration(milliseconds: 20),
            searchTimeout: const Duration(milliseconds: 20));
        controller.analyze(position());
        await Future<void>.delayed(const Duration(milliseconds: 40));
        expect(controller.phase, StockfishPhase.error);
        expect(transports.first.closed, isTrue);
        controller.retry();
        await Future<void>.delayed(const Duration(milliseconds: 40));
        expect(transports.length, 2);
        expect(controller.phase, StockfishPhase.error);
        expect(transports.last.closed, isTrue);
        controller.dispose();
        await controller.closed;
    });

    test('a failed native startup can retry with a fresh transport', () async {
        final first = FakeUciTransport()..failStart = true;
        final second = FakeUciTransport();
        var starts = 0;
        final controller = StockfishController(createTransport: () => starts++ == 0 ? first : second,
            debounce: Duration.zero);
        controller.analyze(position());
        await settle();
        expect(controller.phase, StockfishPhase.error);
        expect(first.closed, isTrue);
        controller.retry();
        await settle();
        expect(second.commands.last, 'go movetime 2000 depth 20');
        second.emit('bestmove e2e4');
        await settle();
        expect(controller.phase, StockfishPhase.complete);
        controller.dispose();
        await controller.closed;
    });

    test('dispose during startup prevents commands and late UI updates', () async {
        final gate = Completer<void>();
        final transport = FakeUciTransport()..startup = gate;
        final controller = engine(transport);
        var notifications = 0;
        controller.addListener(() => notifications++);
        controller.analyze(position());
        await settle();
        controller.dispose();
        gate.complete();
        await settle();
        await controller.closed;
        expect(transport.closed, isTrue);
        expect(transport.commands, isEmpty);
        expect(notifications, 1);
    });

    test('position change during startup closes abandoned engine before restarting', () async {
        final gate = Completer<void>();
        final first = FakeUciTransport()..startup = gate;
        final second = FakeUciTransport();
        var starts = 0;
        final controller = StockfishController(createTransport: () => starts++ == 0 ? first : second,
            debounce: Duration.zero);
        controller.analyze(position());
        await settle();
        final session = AnalysisSession(positionFromFen(initialFen))..play(const AnalysisMove('e2', 'e4'));
        controller.analyze(EnginePosition.fromSession(session));
        await settle();
        gate.complete();
        await settle();
        expect(first.closed, isTrue);
        expect(first.commands, isEmpty);
        expect(second.commands.last, 'go movetime 2000 depth 20');
        controller.dispose();
        await controller.closed;
    });

    test('mate and stalemate do not start an engine, and illegal bestmove is an error', () async {
        final transport = FakeUciTransport();
        final controller = engine(transport);
        controller.analyze(position('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'));
        await settle();
        expect(transport.commands, isEmpty);
        expect(controller.phase, StockfishPhase.complete);
        controller.analyze(position());
        await settle();
        transport.emit('bestmove e2e5');
        await settle();
        expect(controller.phase, StockfishPhase.error);
        expect(controller.evaluation, isNull);
        expect(transport.closed, isTrue);
        controller.dispose();
        await controller.closed;
    });
}

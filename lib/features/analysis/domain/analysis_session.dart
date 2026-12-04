import 'package:chess/chess.dart' as chess;

import '../../scan/domain/piece_placement.dart';
import '../../scan/domain/reviewed_position.dart';

enum AnalysisStatus { playing, check, checkmate, stalemate }

/// Coordinates and promotion are immutable; the rules engine stays private.
class AnalysisMove {
    const AnalysisMove(this.from, this.to, {this.promotion});
    final String from;
    final String to;
    final String? promotion;
}

class AnalysisPly {
    const AnalysisPly({required this.move, required this.san, required this.number, required this.side});
    final AnalysisMove move;
    final String san;
    final int number;
    final SideToMove side;

    String get label => '$number${side == SideToMove.white ? '.' : '...'} $san';
}

/// One analysis line rooted in a validated, immutable reviewed position.
/// Navigation retains the future line. Only a legal new move replaces it.
class AnalysisSession {
    factory AnalysisSession(ReviewedPosition position) => AnalysisSession._(position.buildFen());

    AnalysisSession._(this.initialFen)
        : _game = chess.Chess.fromFEN(initialFen, check_validity: false);

    final String initialFen;
    final chess.Chess _game;
    final _line = <AnalysisPly>[];
    int _cursor = 0;

    String get fen => _game.fen;
    List<String> get squares => List.unmodifiable(decodePiecePlacement(fen.split(' ').first));
    SideToMove get turn => _game.turn == chess.Color.WHITE ? SideToMove.white : SideToMove.black;
    int get cursor => _cursor;
    List<AnalysisPly> get line => List.unmodifiable(_line);
    bool get canGoBack => _cursor > 0;
    bool get canGoForward => _cursor < _line.length;
    AnalysisMove? get lastMove => _cursor == 0 ? null : _line[_cursor - 1].move;

    AnalysisStatus get status {
        final hasMoves = _game.generate_moves().isNotEmpty;
        if (!hasMoves) return _game.in_check ? AnalysisStatus.checkmate : AnalysisStatus.stalemate;
        return _game.in_check ? AnalysisStatus.check : AnalysisStatus.playing;
    }

    List<AnalysisMove> legalMovesFrom(String square) {
        if (!RegExp(r'^[a-h][1-8]$').hasMatch(square)) return const [];
        return List.unmodifiable(_game.generate_moves({'square': square}).map((move) =>
            AnalysisMove(move.fromAlgebraic, move.toAlgebraic, promotion: move.promotion?.name)));
    }

    bool play(AnalysisMove move) {
        final legal = legalMovesFrom(move.from).any((candidate) =>
            candidate.to == move.to && candidate.promotion == move.promotion);
        if (!legal) return false;
        final engineMove = _game.generate_moves({'square': move.from}).firstWhere((candidate) =>
            candidate.toAlgebraic == move.to && candidate.promotion?.name == move.promotion);
        final entry = AnalysisPly(
            move: move,
            san: _game.move_to_san(engineMove),
            number: _game.move_number,
            side: turn,
        );
        // engineMove comes exclusively from legal move generation above.
        _game.make_move(engineMove);
        _line.removeRange(_cursor, _line.length);
        _line.add(entry);
        _cursor++;
        return true;
    }

    bool back() {
        if (!canGoBack) return false;
        _game.undo_move();
        _cursor--;
        return true;
    }

    bool forward() {
        if (!canGoForward) return false;
        final move = _line[_cursor].move;
        final success = _game.move({
            'from': move.from, 'to': move.to,
            if (move.promotion != null) 'promotion': move.promotion,
        });
        if (!success) throw StateError('The saved analysis line is inconsistent.');
        _cursor++;
        return true;
    }

    bool goTo(int ply) {
        if (ply < 0 || ply > _line.length) return false;
        while (_cursor > ply) {
            back();
        }
        while (_cursor < ply) {
            forward();
        }
        return true;
    }

    void returnToOriginal() => goTo(0);
    void goToEnd() => goTo(_line.length);
}

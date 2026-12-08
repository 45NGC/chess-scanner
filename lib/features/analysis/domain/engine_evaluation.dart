import 'package:chess/chess.dart' as chess;

import 'analysis_session.dart';

class EnginePosition {
    EnginePosition.fromSession(AnalysisSession session)
        : hasLegalMoves = session.status != AnalysisStatus.checkmate && session.status != AnalysisStatus.stalemate,
          fen = session.fen,
          initialFen = session.initialFen,
          moves = List.unmodifiable(session.line.take(session.cursor)
              .map((ply) => '${ply.move.from}${ply.move.to}${ply.move.promotion ?? ''}'));
    final bool hasLegalMoves;
    final String fen;
    final String initialFen;
    final List<String> moves;
    bool get whiteToMove => fen.split(' ')[1] == 'w';
    String get command => 'position fen $initialFen${moves.isEmpty ? '' : ' moves ${moves.join(' ')}'}';
}

/// Scores always use White's point of view. PV moves are checked against the
/// displayed position before they can become a suggestion in the UI.
class EngineEvaluation {
    EngineEvaluation({required this.position, required this.depth, this.centipawns,
        this.mateDistance, this.whiteMating, required List<String> uci,
        required List<String> san, required this.variation})
        : uci = List.unmodifiable(uci), san = List.unmodifiable(san);
    final EnginePosition position;
    final int depth;
    final int? centipawns;
    final int? mateDistance;
    final bool? whiteMating;
    final List<String> uci;
    final List<String> san;
    final String variation;
    String? get bestMove => san.isEmpty ? null : san.first;
    String get score {
        if (mateDistance != null) return '${whiteMating! ? '+' : '-'}M$mateDistance';
        final cp = centipawns;
        if (cp == null) return '—';
        return '${cp > 0 ? '+' : ''}${(cp / 100).toStringAsFixed(2)}';
    }

    static EngineEvaluation? fromInfo(String line, EnginePosition position) {
        final tokens = line.trim().split(RegExp(r'\s+'));
        if (tokens.first != 'info' || tokens.contains('string') ||
            tokens.contains('lowerbound') || tokens.contains('upperbound')) {
            return null;
        }
        final multi = tokens.indexOf('multipv');
        if (multi >= 0 && (multi + 1 >= tokens.length || tokens[multi + 1] != '1')) return null;
        final score = tokens.indexOf('score');
        final pv = tokens.indexOf('pv');
        final depth = tokens.indexOf('depth');
        if (score < 0 || score + 2 >= tokens.length || pv < 0 || depth < 0 || depth + 1 >= tokens.length) return null;
        final value = int.tryParse(tokens[score + 2]);
        final searchedDepth = int.tryParse(tokens[depth + 1]);
        if (value == null || searchedDepth == null || searchedDepth < 0 ||
            !['cp', 'mate'].contains(tokens[score + 1])) {
            return null;
        }
        final mate = tokens[score + 1] == 'mate';
        return _build(position, searchedDepth, mate ? null : value * (position.whiteToMove ? 1 : -1),
            mate ? value.abs() : null,
            mate ? (value > 0 ? position.whiteToMove : !position.whiteToMove) : null,
            tokens.skip(pv + 1).take(12).toList());
    }

    static EngineEvaluation? fromBestMove(EnginePosition position, String best) =>
        _build(position, 0, null, null, null, [best]);

    EngineEvaluation? withBestMove(String best) => _build(position, depth, centipawns,
        mateDistance, whiteMating, uci.isNotEmpty && uci.first == best ? uci : [best]);

    static EngineEvaluation? _build(EnginePosition position, int depth, int? cp,
        int? mate, bool? whiteMating, List<String> moves) {
        final game = chess.Chess.fromFEN(position.fen, check_validity: false);
        final uci = <String>[];
        final san = <String>[];
        final labelled = <String>[];
        for (final move in moves) {
            if (!RegExp(r'^[a-h][1-8][a-h][1-8][qrbn]?$').hasMatch(move)) break;
            final candidates = game.generate_moves({'square': move.substring(0, 2)})
                .where((candidate) => candidate.toAlgebraic == move.substring(2, 4) &&
                    candidate.promotion?.name == (move.length == 5 ? move[4] : null));
            if (candidates.isEmpty) break;
            final legal = candidates.first;
            final notation = game.move_to_san(legal);
            labelled.add('${game.turn == chess.Color.WHITE ? '${game.move_number}. ' : san.isEmpty ? '${game.move_number}... ' : ''}$notation');
            uci.add(move);
            san.add(notation);
            game.make_move(legal);
        }
        if (san.isEmpty) return null;
        return EngineEvaluation(position: position, depth: depth, centipawns: cp,
            mateDistance: mate, whiteMating: whiteMating, uci: uci, san: san, variation: labelled.join(' '));
    }
}

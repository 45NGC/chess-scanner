import 'package:chess/chess.dart' as chess;

import 'piece_placement.dart';

enum SideToMove { white, black }

enum CastlingRight {
    whiteKingSide('K', 'e1', 'h1', 'K', 'R'),
    whiteQueenSide('Q', 'e1', 'a1', 'K', 'R'),
    blackKingSide('k', 'e8', 'h8', 'k', 'r'),
    blackQueenSide('q', 'e8', 'a8', 'k', 'r');

    const CastlingRight(this.fen, this.kingSquare, this.rookSquare, this.king, this.rook);
    final String fen;
    final String kingSquare;
    final String rookSquare;
    final String king;
    final String rook;
}

enum PositionProblem {
    placement,
    turn,
    kings,
    adjacentKings,
    pawnRanks,
    material,
    castling,
    enPassant,
    counters,
    oppositeCheck,
    impossibleCheck,
}

/// A local standard-chess draft. BoardSnap provides only [squares].
/// Invalid drafts remain editable; only validated drafts can export a full FEN.
class ReviewedPosition {
    ReviewedPosition({
        required List<String> squares,
        this.turn,
        Set<CastlingRight> castlingRights = const {},
        this.enPassant,
        this.halfmoveClock = 0,
        this.fullmoveNumber = 1,
    }) : squares = List.unmodifiable(squares),
         castlingRights = Set.unmodifiable(castlingRights);

    final List<String> squares;
    final SideToMove? turn;
    final Set<CastlingRight> castlingRights;
    final String? enPassant;
    final int? halfmoveClock;
    final int? fullmoveNumber;

    static int _index(String square) =>
        (8 - int.parse(square[1])) * 8 + square.codeUnitAt(0) - 97;

    static String _name(int index) =>
        '${String.fromCharCode(97 + index % 8)}${8 - index ~/ 8}';

    String _piece(String square) => squares[_index(square)];

    /// Plausible FEN targets of the preceding double pawn push. A neighboring
    /// capturing pawn is not required by FEN, even if en passant is pinned.
    List<String> get enPassantTargets {
        if (turn == null || squares.length != 64) return const [];
        final row = turn == SideToMove.white ? 2 : 5;
        final direction = turn == SideToMove.white ? 8 : -8;
        final pawn = turn == SideToMove.white ? 'p' : 'P';
        return [
            for (var file = 0; file < 8; file++)
                if (squares[row * 8 + file].isEmpty &&
                    squares[row * 8 + file + direction] == pawn &&
                    squares[row * 8 + file - direction].isEmpty)
                    _name(row * 8 + file),
        ];
    }

    String _fen(List<String> board, SideToMove side, {String? ep, int? halfmoves}) {
        final rights = CastlingRight.values.where(castlingRights.contains)
            .map((right) => right.fen).join();
        return '${encodePiecePlacement(board)} ${side == SideToMove.white ? 'w' : 'b'} '
            '${rights.isEmpty ? '-' : rights} ${ep ?? '-'} '
            '${halfmoves ?? halfmoveClock} $fullmoveNumber';
    }

    List<PositionProblem> validate() {
        try {
            encodePiecePlacement(squares);
        }
        on FormatException {
            return const [PositionProblem.placement];
        }
        final problems = <PositionProblem>[];
        if (turn == null) problems.add(PositionProblem.turn);
        final whiteKing = squares.indexOf('K');
        final blackKing = squares.indexOf('k');
        if (squares.where((p) => p == 'K').length != 1 ||
            squares.where((p) => p == 'k').length != 1) {
            problems.add(PositionProblem.kings);
        }
        else if ((whiteKing ~/ 8 - blackKing ~/ 8).abs() <= 1 &&
            (whiteKing % 8 - blackKing % 8).abs() <= 1) {
            problems.add(PositionProblem.adjacentKings);
        }
        if ([...squares.take(8), ...squares.skip(56)]
            .any((p) => p == 'P' || p == 'p')) {
            problems.add(PositionProblem.pawnRanks);
        }
        if (!_hasPossibleMaterial(true) || !_hasPossibleMaterial(false)) {
            problems.add(PositionProblem.material);
        }
        if (castlingRights.any((right) =>
            _piece(right.kingSquare) != right.king || _piece(right.rookSquare) != right.rook)) {
            problems.add(PositionProblem.castling);
        }
        if (halfmoveClock == null || halfmoveClock! < 0 || halfmoveClock! > 9999 ||
            fullmoveNumber == null || fullmoveNumber! < 1 || fullmoveNumber! > 9999) {
            problems.add(PositionProblem.counters);
        }
        if (enPassant != null &&
            (!enPassantTargets.contains(enPassant) || halfmoveClock != 0)) {
            problems.add(PositionProblem.enPassant);
        }
        if (problems.isNotEmpty) return problems;

        // The package's FEN parser is intentionally bypassed only after our
        // structural checks. Its attack/move engine works on native and web.
        final game = chess.Chess.fromFEN(
            _fen(squares, turn!, ep: enPassant), check_validity: false,
        );
        final side = turn == SideToMove.white ? chess.Color.WHITE : chess.Color.BLACK;
        final previousSide = chess.Chess.swap_color(side);
        if (game.king_attacked(previousSide)) {
            problems.add(PositionProblem.oppositeCheck);
        }
        // A single preceding move cannot give check with three different pieces.
        final attackers = game.copy()..turn = previousSide;
        if (attackers.generate_moves({'legal': false})
            .where((move) => move.to == game.kings[side])
            .map((move) => move.from).toSet().length > 2) {
            problems.add(PositionProblem.impossibleCheck);
        }
        if (enPassant != null && !_hasLegalPrecedingPawnPush(side)) {
            problems.add(PositionProblem.enPassant);
        }
        return problems;
    }

    bool _hasPossibleMaterial(bool white) {
        final pieces = squares.where((p) => p.isNotEmpty && (p == p.toUpperCase()) == white);
        int count(String piece) => pieces.where((p) => p.toUpperCase() == piece).length;
        final pawns = count('P');
        if (pawns > 8 || pieces.length > 16) return false;
        int extra(int count, int original) => count > original ? count - original : 0;
        var promotions = extra(count('Q'), 1) + extra(count('R'), 2) + extra(count('N'), 2);
        for (final parity in [0, 1]) {
            var bishops = 0;
            for (var i = 0; i < 64; i++) {
                if (squares[i] == (white ? 'B' : 'b') && (i ~/ 8 + i % 8) % 2 == parity) {
                    bishops++;
                }
            }
            promotions += extra(bishops, 1);
        }
        return promotions <= 8 - pawns;
    }

    bool _hasLegalPrecedingPawnPush(chess.Color currentSide) {
        final target = _index(enPassant!);
        final direction = turn == SideToMove.white ? 8 : -8;
        final destination = target + direction;
        final origin = target - direction;
        final previousBoard = List<String>.of(squares);
        previousBoard[origin] = previousBoard[destination];
        previousBoard[destination] = '';
        final previousTurn = turn == SideToMove.white ? SideToMove.black : SideToMove.white;
        final previous = chess.Chess.fromFEN(
            _fen(previousBoard, previousTurn, halfmoves: 0), check_validity: false,
        );
        // Before the push the other king must not already have been in check.
        if (previous.king_attacked(currentSide)) return false;
        return previous.move({'from': _name(origin), 'to': _name(destination)});
    }

    /// No metadata is inferred from board orientation or piece placement.
    /// Checkmate and stalemate are valid positions for review and analysis.
    String buildFen() {
        final problems = validate();
        if (problems.isNotEmpty) throw StateError('Invalid reviewed position: $problems');
        return _fen(squares, turn!, ep: enPassant);
    }
}

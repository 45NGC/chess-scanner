import 'package:chess/chess.dart' as chess;
import 'package:chess_scanner/features/scan/domain/piece_placement.dart';
import 'package:chess_scanner/features/scan/domain/reviewed_position.dart';
import 'package:flutter_test/flutter_test.dart';

const initial = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR';
const kings = '4k3/8/8/8/8/8/8/4K3';

ReviewedPosition draft(String placement, {
    SideToMove? turn = SideToMove.white,
    Set<CastlingRight> rights = const {},
    String? ep,
    int? halfmove = 0,
    int? fullmove = 1,
}) => ReviewedPosition(
    squares: decodePiecePlacement(placement), turn: turn, castlingRights: rights,
    enPassant: ep, halfmoveClock: halfmove, fullmoveNumber: fullmove,
);

void main() {
    test('initial position exports exactly six fields in standard castling order', () {
        final position = draft(initial, rights: CastlingRight.values.reversed.toSet());
        expect(position.validate(), isEmpty);
        expect(position.buildFen(), '$initial w KQkq - 0 1');
        final game = chess.Chess.fromFEN(position.buildFen());
        expect(game.fen, position.buildFen());
        expect(game.generate_moves().length, 20);
    });

    test('turn is required and never inferred from placement', () {
        final position = draft(initial, turn: null);
        expect(position.validate(), contains(PositionProblem.turn));
        expect(position.buildFen, throwsStateError);
        expect(draft(kings, turn: SideToMove.black, halfmove: 37, fullmove: 42)
            .buildFen(), '$kings b - - 37 42');
    });

    test('draft snapshots caller-owned pieces and rights', () {
        final squares = decodePiecePlacement(initial);
        final rights = {CastlingRight.whiteKingSide};
        final position = ReviewedPosition(squares: squares, turn: SideToMove.white, castlingRights: rights);
        squares[0] = '';
        rights.clear();
        expect(position.buildFen(), '$initial w K - 0 1');
    });

    test('malformed square arrays cannot export a FEN', () {
        for (final squares in [<String>[], List.filled(64, 'x'), List.filled(63, '')]) {
            final position = ReviewedPosition(squares: squares, turn: SideToMove.white);
            expect(position.validate(), [PositionProblem.placement]);
            expect(position.buildFen, throwsStateError);
        }
    });

    for (final placement in ['8/8/8/8/8/8/8/8', '4k3/8/8/8/8/8/8/8', '4k3/8/8/8/8/8/4K3/4K3']) {
        test('rejects missing or duplicate kings: $placement', () {
            expect(draft(placement).validate(), contains(PositionProblem.kings));
        });
    }

    test('rejects adjacent kings but not opposite board edges', () {
        expect(draft('8/8/8/8/8/8/3k4/4K3').validate(), contains(PositionProblem.adjacentKings));
        expect(draft('8/8/8/8/8/k7/7K/8').validate(), isEmpty);
    });

    test('pawns of either color cannot remain on promotion ranks', () {
        for (final p in ['P3k3/8/8/8/8/8/8/4K3', '4k3/8/8/8/8/8/8/p3K3']) {
            expect(draft(p).validate(), contains(PositionProblem.pawnRanks));
        }
    });

    test('rejects excess pawns, total material and impossible promotions', () {
        for (final p in [
            '4k3/8/8/8/8/P7/PPPPPPPP/4K3',
            '4k3/8/8/8/NNNNNNNN/NNNNNNNN/8/4K3',
            '4k3/8/8/8/8/8/PPPPPPPP/QQ2K3',
            'qq2k3/pppppppp/8/8/8/8/8/4K3',
            '4k3/8/8/8/8/8/PPPPPPPP/B1B1K3',
        ]) {
            expect(draft(p).validate(), contains(PositionProblem.material), reason: p);
        }
        expect(draft('4k3/8/8/8/8/8/1PPPPPPP/QQ2K3').validate(), isEmpty);
    });

    test('the moving king may be checked, but the king that just moved may not', () {
        const p = 'k3r3/8/8/8/8/8/8/4K3';
        expect(draft(p).validate(), isEmpty);
        expect(draft(p, turn: SideToMove.black).validate(), contains(PositionProblem.oppositeCheck));
        expect(draft('4k3/8/8/8/8/8/4R3/4K3').validate(), contains(PositionProblem.oppositeCheck));
    });

    test('double check is allowed; triple check is rejected', () {
        expect(draft('k3r3/8/8/8/1b6/8/8/4K3').validate(), isEmpty);
        expect(draft('k3r3/8/8/8/1b6/8/2n5/4K3').validate(), contains(PositionProblem.impossibleCheck));
    });

    test('checkmate and stalemate remain valid analyzable positions', () {
        for (final p in ['7k/6Q1/6K1/8/8/8/8/8', '7k/5Q2/6K1/8/8/8/8/8']) {
            final position = draft(p, turn: SideToMove.black);
            expect(position.validate(), isEmpty);
            expect(chess.Chess.fromFEN(position.buildFen()).generate_moves(), isEmpty);
        }
    });

    test('castling rights require original pieces, not clear or unattacked paths', () {
        expect(draft(initial, rights: CastlingRight.values.toSet()).validate(), isEmpty);
        expect(draft('k3r3/8/8/8/8/8/8/4K2R', rights: {CastlingRight.whiteKingSide}).validate(), isEmpty);
        for (final right in CastlingRight.values) {
            final board = decodePiecePlacement(initial);
            final rookIndex = (8 - int.parse(right.rookSquare[1])) * 8 + right.rookSquare.codeUnitAt(0) - 97;
            board[rookIndex] = '';
            expect(ReviewedPosition(squares: board, turn: SideToMove.white, castlingRights: {right})
                .validate(), contains(PositionProblem.castling));
        }
        expect(draft('4k3/8/8/8/8/8/8/3K3R', rights: {CastlingRight.whiteKingSide})
            .validate(), contains(PositionProblem.castling));
    });

    test('en passant preserves the FEN target even with no capturing pawn', () {
        final white = draft('4k3/8/8/3p4/8/8/8/4K3', ep: 'd6', fullmove: 2);
        expect(white.validate(), isEmpty);
        expect(white.buildFen(), '4k3/8/8/3p4/8/8/8/4K3 w - d6 0 2');
        final black = draft('4k3/8/8/8/4P3/8/8/4K3', turn: SideToMove.black, ep: 'e3');
        expect(black.validate(), isEmpty);
        expect(black.buildFen(), '4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1');
    });

    test('pinned en passant capture does not invalidate the FEN target', () {
        expect(draft('k7/8/8/4KPpr/8/8/8/8', ep: 'g6').validate(), isEmpty);
    });

    test('en passant must have correct turn, target, pawn, origin and zero clock', () {
        for (final position in [
            draft(kings, ep: 'e6'),
            draft('4k3/8/8/3p4/8/8/8/4K3', ep: 'd3'),
            draft('4k3/8/8/3p4/8/8/8/4K3', ep: 'd6', turn: SideToMove.black),
            draft('4k3/8/3N4/3p4/8/8/8/4K3', ep: 'd6'),
            draft('4k3/3n4/8/3p4/8/8/8/4K3', ep: 'd6'),
            draft('4k3/8/8/3P4/8/8/8/4K3', ep: 'd6'),
            draft('4k3/8/8/3p4/8/8/8/4K3', ep: 'd6', halfmove: 1),
            draft(kings, ep: 'z9'),
        ]) {
            expect(position.validate(), contains(PositionProblem.enPassant));
            expect(position.buildFen, throwsStateError);
        }
    });

    test('en passant checks that the preceding push was legal, allowing discovered check', () {
        expect(draft('k7/8/8/5p2/4K2r/8/8/8', ep: 'f6').validate(), contains(PositionProblem.enPassant));
        expect(draft('k4b2/8/8/4p3/1K6/8/8/8', ep: 'e6').validate(), isEmpty);
    });

    test('invalid and missing counters block export', () {
        for (final clock in [null, -1, 10000]) {
            expect(draft(kings, halfmove: clock).validate(), contains(PositionProblem.counters));
        }
        for (final move in [null, 0, -1, 10000]) {
            expect(draft(kings, fullmove: move).validate(), contains(PositionProblem.counters));
        }
    });
}

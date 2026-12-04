import 'package:chess_scanner/features/analysis/domain/analysis_session.dart';
import 'package:chess_scanner/features/scan/domain/piece_placement.dart';
import 'package:chess_scanner/features/scan/domain/reviewed_position.dart';
import 'package:flutter_test/flutter_test.dart';

const initialFen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

ReviewedPosition positionFromFen(String fen) {
    final fields = fen.split(' ');
    return ReviewedPosition(
        squares: decodePiecePlacement(fields[0]),
        turn: fields[1] == 'w' ? SideToMove.white : SideToMove.black,
        castlingRights: CastlingRight.values.where((right) => fields[2].contains(right.fen)).toSet(),
        enPassant: fields[3] == '-' ? null : fields[3],
        halfmoveClock: int.parse(fields[4]), fullmoveNumber: int.parse(fields[5]),
    );
}

AnalysisSession session([String fen = initialFen]) => AnalysisSession(positionFromFen(fen));

void main() {
    test('analysis starts with all six reviewed FEN fields and rejects invalid drafts', () {
        final game = session();
        expect(game.fen, initialFen);
        expect(game.initialFen, initialFen);
        expect(game.line, isEmpty);
        expect(game.cursor, 0);
        expect(game.back(), isFalse);
        expect(game.forward(), isFalse);
        expect(() => AnalysisSession(ReviewedPosition(squares: List.filled(64, ''))), throwsStateError);
    });

    test('legal moves preserve complete FEN across undo, redo and original navigation', () {
        final game = session();
        final states = [initialFen];
        for (final move in [const AnalysisMove('e2', 'e4'), const AnalysisMove('e7', 'e5'), const AnalysisMove('g1', 'f3')]) {
            expect(game.play(move), isTrue);
            states.add(game.fen);
        }
        expect(states[1], 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1');
        expect(states[2], 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2');
        expect(states[3], 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2');
        expect(game.line.map((ply) => ply.label), ['1. e4', '1... e5', '2. Nf3']);
        for (var i = 2; i >= 0; i--) {
            expect(game.back(), isTrue);
            expect(game.fen, states[i]);
        }
        for (var i = 1; i < states.length; i++) {
            expect(game.forward(), isTrue);
            expect(game.fen, states[i]);
        }
        game.returnToOriginal();
        expect(game.fen, initialFen);
        expect(game.line.length, 3);
        expect(game.canGoForward, isTrue);
        game.goToEnd();
        expect(game.fen, states.last);
        expect(game.goTo(-1), isFalse);
        expect(game.goTo(4), isFalse);
        expect(game.fen, states.last);
    });

    test('illegal moves and wrong-side selection leave state and future intact', () {
        final game = session();
        expect(game.legalMovesFrom('e2').map((move) => move.to), unorderedEquals(['e3', 'e4']));
        expect(game.legalMovesFrom('e7'), isEmpty);
        expect(game.legalMovesFrom('z9'), isEmpty);
        game.play(const AnalysisMove('e2', 'e4'));
        game.back();
        for (final move in [
            const AnalysisMove('e2', 'e5'), const AnalysisMove('e7', 'e5'),
            const AnalysisMove('e2', 'e4', promotion: 'q'), const AnalysisMove('z9', 'a1'),
        ]) {
            expect(game.play(move), isFalse);
            expect(game.fen, initialFen);
            expect(game.line.length, 1);
            expect(game.cursor, 0);
        }
        expect(() => game.squares[0] = '', throwsUnsupportedError);
        expect(() => game.line.clear(), throwsUnsupportedError);
    });

    test('a new legal continuation replaces only the future line', () {
        final game = session();
        game.play(const AnalysisMove('e2', 'e4'));
        final first = game.fen;
        game.play(const AnalysisMove('e7', 'e5'));
        game.play(const AnalysisMove('g1', 'f3'));
        game.goTo(1);
        expect(game.play(const AnalysisMove('c7', 'c5')), isTrue);
        expect(game.line.map((ply) => ply.san), ['e4', 'c5']);
        expect(game.canGoForward, isFalse);
        game.back();
        expect(game.fen, first);
        game.forward();
        expect(game.lastMove!.from, 'c7');
    });

    test('pinned pieces cannot expose their king and kings cannot move into check', () {
        final pinned = session('k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1');
        expect(pinned.play(const AnalysisMove('e2', 'f2')), isFalse);
        expect(pinned.play(const AnalysisMove('e2', 'e3')), isTrue);
        final king = session('k4r2/8/8/8/8/8/8/4K3 w - - 0 1');
        expect(king.play(const AnalysisMove('e1', 'f1')), isFalse);
    });

    test('castling moves both pieces and navigation restores rights and counters', () {
        const root = 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 11 23';
        final game = session(root);
        expect(game.play(const AnalysisMove('e1', 'g1')), isTrue);
        final whiteCastled = game.fen;
        expect(whiteCastled, 'r3k2r/8/8/8/8/8/8/R4RK1 b kq - 12 23');
        expect(game.play(const AnalysisMove('e8', 'c8')), isTrue);
        expect(game.fen, '2kr3r/8/8/8/8/8/8/R4RK1 w - - 13 24');
        expect(game.line.map((ply) => ply.san), ['O-O', 'O-O-O']);
        game.back();
        expect(game.fen, whiteCastled);
        game.returnToOriginal();
        expect(game.fen, root);
        game.goToEnd();
        expect(game.fen, '2kr3r/8/8/8/8/8/8/R4RK1 w - - 13 24');
    });

    test('castling is unavailable without rights, through check or with occupied paths', () {
        expect(session('r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1')
            .play(const AnalysisMove('e1', 'g1')), isFalse);
        expect(session('k4r2/8/8/8/8/8/8/4K2R w K - 0 1')
            .play(const AnalysisMove('e1', 'g1')), isFalse);
        expect(session().play(const AnalysisMove('e1', 'g1')), isFalse);
    });

    test('capturing an original rook removes its right and undo restores it', () {
        final game = session('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 6 19');
        expect(game.play(const AnalysisMove('a1', 'a8')), isTrue);
        expect(game.fen.split(' ')[2], 'Kk');
        expect(game.fen.split(' ')[4], '0');
        game.back();
        expect(game.fen, game.initialFen);
    });

    for (final white in [true, false]) {
        test('${white ? 'white' : 'black'} en passant captures and restores the pawn and target', () {
            final game = session(white
                ? '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2'
                : '4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 2');
            final move = white ? const AnalysisMove('e5', 'd6') : const AnalysisMove('d4', 'e3');
            expect(game.play(move), isTrue);
            expect(game.fen, white ? '4k3/8/3P4/8/8/8/8/4K3 b - - 0 2'
                : '4k3/8/8/8/8/4p3/8/4K3 w - - 0 3');
            final captured = game.fen;
            game.back();
            expect(game.fen, game.initialFen);
            game.forward();
            expect(game.fen, captured);
        });
    }

    test('pinned en passant is rejected and an unused target expires', () {
        final pinned = session('k7/8/8/4KPpr/8/8/8/8 w - g6 0 2');
        expect(pinned.play(const AnalysisMove('f5', 'g6')), isFalse);
        final game = session('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2');
        expect(game.play(const AnalysisMove('e1', 'f1')), isTrue);
        expect(game.fen.split(' ')[3], '-');
        game.back();
        expect(game.fen.split(' ')[3], 'd6');
    });

    for (final white in [true, false]) {
        for (final promotion in ['q', 'r', 'b', 'n']) {
            test('${white ? 'white' : 'black'} promotion to $promotion is explicit and reversible', () {
                final game = session(white ? '4k3/P7/8/8/8/8/8/4K3 w - - 0 18'
                    : '4k3/8/8/8/8/8/p7/4K3 b - - 0 18');
                final from = white ? 'a7' : 'a2';
                final to = white ? 'a8' : 'a1';
                expect(game.legalMovesFrom(from).map((move) => move.promotion), unorderedEquals(['q', 'r', 'b', 'n']));
                expect(game.play(AnalysisMove(from, to)), isFalse);
                expect(game.play(AnalysisMove(from, to, promotion: 'k')), isFalse);
                expect(game.play(AnalysisMove(from, to, promotion: promotion)), isTrue);
                expect(game.squares[white ? 0 : 56], white ? promotion.toUpperCase() : promotion);
                final promoted = game.fen;
                game.back();
                expect(game.fen, game.initialFen);
                game.forward();
                expect(game.fen, promoted);
            });
        }
    }

    test('Black-start analysis uses the reviewed fullmove number in notation', () {
        final game = session('4k3/8/8/8/8/8/8/4K3 b - - 14 42');
        expect(game.play(const AnalysisMove('e8', 'd8')), isTrue);
        expect(game.line.single.label, '42... Kd8');
        expect(game.fen, '3k4/8/8/8/8/8/8/4K3 w - - 15 43');
    });

    test('check, mate and stalemate have no illegal follow-up moves; history can leave mate', () {
        expect(session('k3r3/8/8/8/8/8/8/4K3 w - - 0 1').status, AnalysisStatus.check);
        final game = session('7k/8/5KQ1/8/8/8/8/8 w - - 0 1');
        expect(game.play(const AnalysisMove('g6', 'g7')), isTrue);
        expect(game.status, AnalysisStatus.checkmate);
        expect(game.line.last.san, 'Qg7#');
        expect(game.legalMovesFrom('h8'), isEmpty);
        expect(game.play(const AnalysisMove('h8', 'h7')), isFalse);
        game.back();
        expect(game.status, AnalysisStatus.playing);
        game.forward();
        expect(game.status, AnalysisStatus.checkmate);
        final stalemate = session('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
        expect(stalemate.status, AnalysisStatus.stalemate);
        expect(stalemate.legalMovesFrom('h8'), isEmpty);
    });
}

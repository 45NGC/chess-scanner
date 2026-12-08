import 'package:flutter/material.dart';

import '../../../app/l10n/app_localizations.dart';
import '../../../shared/presentation/chess_board.dart';
import '../../scan/domain/reviewed_position.dart';
import '../domain/analysis_session.dart';
import '../domain/engine_evaluation.dart';
import '../data/uci_transport.dart';
import 'stockfish_panel.dart';

class AnalysisPage extends StatefulWidget {
    const AnalysisPage({super.key, required this.position, this.engineFactory});
    final ReviewedPosition position;
    final UciTransport Function()? engineFactory;

    @override
    State<AnalysisPage> createState() => _AnalysisPageState();
}

class _AnalysisPageState extends State<AnalysisPage> {
    late final AnalysisSession _session;
    int? _selected;
    bool _choosingPromotion = false;

    @override
    void initState() {
        super.initState();
        _session = AnalysisSession(widget.position);
    }

    void _navigate(VoidCallback action) {
        if (_choosingPromotion) return;
        setState(() {
            action();
            _selected = null;
        }
        );
    }

    Future<void> _tapSquare(int index) async {
        if (_choosingPromotion) return;
        final target = ChessBoard.squareName(index);
        final moves = _selected == null ? <AnalysisMove>[]
            : _session.legalMovesFrom(ChessBoard.squareName(_selected!))
                .where((move) => move.to == target).toList();
        if (moves.isEmpty) {
            setState(() {
                _selected = index == _selected || _session.legalMovesFrom(target).isEmpty
                    ? null : index;
            }
            );
            return;
        }
        var move = moves.first;
        if (move.promotion != null) {
            final l = AppLocalizations.of(context)!;
            final white = _session.turn == SideToMove.white;
            final names = {'q': l.analysisQueen, 'r': l.analysisRook,
                'b': l.analysisBishop, 'n': l.analysisKnight};
            setState(() => _choosingPromotion = true);
            final promotion = await showDialog<String>(
                context: context,
                builder: (context) => SimpleDialog(
                    title: Text(l.analysisPromotion),
                    children: [
                        for (final choice in moves)
                            SimpleDialogOption(
                                key: ValueKey('promote-${choice.promotion}'),
                                onPressed: () => Navigator.pop(context, choice.promotion),
                                child: Text('${pieceGlyphs[white ? choice.promotion!.toUpperCase() : choice.promotion]} ${names[choice.promotion]}',
                                    style: const TextStyle(fontSize: 24)),
                            ),
                        SimpleDialogOption(
                            onPressed: () => Navigator.pop(context),
                            child: Text(l.analysisCancel),
                        ),
                    ],
                ),
            );
            if (!mounted) return;
            setState(() => _choosingPromotion = false);
            if (promotion == null) return;
            move = moves.firstWhere((candidate) => candidate.promotion == promotion);
        }
        setState(() {
            _session.play(move);
            _selected = null;
        }
        );
    }

    @override
    Widget build(BuildContext context) {
        final l = AppLocalizations.of(context)!;
        final side = _session.turn == SideToMove.white ? l.analysisWhiteToMove : l.analysisBlackToMove;
        final status = switch (_session.status) {
            AnalysisStatus.playing => side,
            AnalysisStatus.check => '$side · ${l.analysisCheck}',
            AnalysisStatus.checkmate => l.analysisCheckmate,
            AnalysisStatus.stalemate => l.analysisStalemate,
        };
        final destinations = _selected == null ? <int>{}
            : _session.legalMovesFrom(ChessBoard.squareName(_selected!))
                .map((move) => ChessBoard.squareIndex(move.to)).toSet();
        final last = _session.lastMove;
        final line = _session.line;
        return Scaffold(
            appBar: AppBar(title: Text(l.analysisTitle)),
            body: SingleChildScrollView(
                padding: const EdgeInsets.all(24),
                child: Center(
                    child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 600),
                        child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                                Text(l.analysisHelp),
                                const SizedBox(height: 12),
                                Semantics(liveRegion: true,
                                    child: Text(status, key: const Key('analysis-status'),
                                        style: Theme.of(context).textTheme.titleMedium)),
                                StockfishPanel(position: EnginePosition.fromSession(_session),
                                    createTransport: widget.engineFactory),
                                ChessBoard(
                                    squares: _session.squares,
                                    emptyLabel: l.scanEmpty,
                                    squareKeyPrefix: 'analysis-square',
                                    selected: _selected,
                                    destinations: destinations,
                                    lastMove: last == null ? {} : {
                                        ChessBoard.squareIndex(last.from), ChessBoard.squareIndex(last.to),
                                    },
                                    onSquareTap: _choosingPromotion ? null : _tapSquare,
                                ),
                                const SizedBox(height: 12),
                                Wrap(
                                    alignment: WrapAlignment.center,
                                    spacing: 8,
                                    children: [
                                        IconButton(
                                            key: const Key('analysis-original'),
                                            tooltip: l.analysisOriginal,
                                            icon: const Icon(Icons.first_page),
                                            onPressed: !_session.canGoBack || _choosingPromotion
                                                ? null : () => _navigate(_session.returnToOriginal),
                                        ),
                                        IconButton(
                                            key: const Key('analysis-back'),
                                            tooltip: l.analysisBack,
                                            icon: const Icon(Icons.chevron_left),
                                            onPressed: !_session.canGoBack || _choosingPromotion
                                                ? null : () => _navigate(() => _session.back()),
                                        ),
                                        IconButton(
                                            key: const Key('analysis-forward'),
                                            tooltip: l.analysisForward,
                                            icon: const Icon(Icons.chevron_right),
                                            onPressed: !_session.canGoForward || _choosingPromotion
                                                ? null : () => _navigate(() => _session.forward()),
                                        ),
                                        IconButton(
                                            key: const Key('analysis-end'),
                                            tooltip: l.analysisEnd,
                                            icon: const Icon(Icons.last_page),
                                            onPressed: !_session.canGoForward || _choosingPromotion
                                                ? null : () => _navigate(_session.goToEnd),
                                        ),
                                    ],
                                ),
                                Text(l.analysisHistory, style: Theme.of(context).textTheme.titleMedium),
                                const SizedBox(height: 8),
                                if (line.isEmpty) Text(l.analysisNoMoves),
                                Wrap(
                                    spacing: 8,
                                    runSpacing: 8,
                                    children: [
                                        for (var i = 0; i < line.length; i++)
                                            ChoiceChip(
                                                key: ValueKey('analysis-ply-${i + 1}'),
                                                label: Text(line[i].label),
                                                selected: _session.cursor == i + 1,
                                                onSelected: _choosingPromotion ? null
                                                    : (_) => _navigate(() => _session.goTo(i + 1)),
                                            ),
                                    ],
                                ),
                                const SizedBox(height: 8),
                                Text(l.analysisBranchHelp),
                                const SizedBox(height: 16),
                                SelectableText(_session.fen, key: const Key('analysis-fen')),
                            ],
                        ),
                    ),
                ),
            ),
        );
    }
}

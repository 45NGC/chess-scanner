import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../app/l10n/app_localizations.dart';
import '../domain/reviewed_position.dart';
import '../../analysis/presentation/analysis_page.dart';

/// Metadata stays local. A fresh recognition replaces this form via its key;
/// piece corrections and failed recognition requests retain the user's choices.
class PositionReviewForm extends StatefulWidget {
    const PositionReviewForm({super.key, required this.squares, this.busy = false});
    final List<String> squares;
    final bool busy;

    @override
    State<PositionReviewForm> createState() => _PositionReviewFormState();
}

class _PositionReviewFormState extends State<PositionReviewForm> {
    SideToMove? _turn;
    final _castling = <CastlingRight>{};
    String? _enPassant;
    final _halfmove = TextEditingController(text: '0');
    final _fullmove = TextEditingController(text: '1');

    @override
    void dispose() {
        _halfmove.dispose();
        _fullmove.dispose();
        super.dispose();
    }

    String _problem(AppLocalizations l, PositionProblem problem) => switch (problem) {
        PositionProblem.placement => l.positionPlacementError,
        PositionProblem.turn => l.positionTurnError,
        PositionProblem.kings => l.positionKingsError,
        PositionProblem.adjacentKings => l.positionAdjacentKingsError,
        PositionProblem.pawnRanks => l.positionPawnRanksError,
        PositionProblem.material => l.positionMaterialError,
        PositionProblem.castling => l.positionCastlingError,
        PositionProblem.enPassant => l.positionEnPassantError,
        PositionProblem.counters => l.positionCountersError,
        PositionProblem.oppositeCheck => l.positionOppositeCheckError,
        PositionProblem.impossibleCheck => l.positionImpossibleCheckError,
    };

    @override
    Widget build(BuildContext context) {
        final l = AppLocalizations.of(context)!;
        final position = ReviewedPosition(
            squares: widget.squares,
            turn: _turn,
            castlingRights: _castling,
            enPassant: _enPassant,
            halfmoveClock: int.tryParse(_halfmove.text),
            fullmoveNumber: int.tryParse(_fullmove.text),
        );
        final problems = position.validate();
        final fen = problems.isEmpty ? position.buildFen() : null;
        final targets = position.enPassantTargets.toSet();
        // Keep a stale choice visible after edits so the user can correct it.
        if (_enPassant != null) targets.add(_enPassant!);
        final orderedTargets = targets.toList()..sort();
        final castlingLabels = {
            CastlingRight.whiteKingSide: l.positionWhiteKingSide,
            CastlingRight.whiteQueenSide: l.positionWhiteQueenSide,
            CastlingRight.blackKingSide: l.positionBlackKingSide,
            CastlingRight.blackQueenSide: l.positionBlackQueenSide,
        };
        return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
                const SizedBox(height: 16),
                Text(l.positionDetails, style: Theme.of(context).textTheme.titleLarge),
                const SizedBox(height: 8),
                Text(l.positionMetadataHelp),
                const SizedBox(height: 16),
                DropdownButtonFormField<SideToMove>(
                    key: const Key('position-turn'),
                    initialValue: _turn,
                    decoration: InputDecoration(labelText: l.positionTurn),
                    hint: Text(l.positionChooseTurn),
                    items: [
                        DropdownMenuItem(value: SideToMove.white, child: Text(l.positionWhite)),
                        DropdownMenuItem(value: SideToMove.black, child: Text(l.positionBlack)),
                    ],
                    onChanged: widget.busy ? null : (value) => setState(() => _turn = value),
                ),
                const SizedBox(height: 16),
                Text(l.positionCastling, style: Theme.of(context).textTheme.titleMedium),
                Text(l.positionCastlingHelp),
                for (final right in CastlingRight.values)
                    CheckboxListTile(
                        key: ValueKey('castling-${right.fen}'),
                        contentPadding: EdgeInsets.zero,
                        title: Text(castlingLabels[right]!),
                        value: _castling.contains(right),
                        controlAffinity: ListTileControlAffinity.leading,
                        onChanged: widget.busy ? null : (enabled) => setState(() {
                            if (enabled == true) {
                                _castling.add(right);
                            }
                            else {
                                _castling.remove(right);
                            }
                        }
                        ),
                    ),
                const SizedBox(height: 16),
                DropdownButtonFormField<String>(
                    key: ValueKey('en-passant-${_enPassant ?? '-'}'),
                    initialValue: _enPassant ?? '-',
                    decoration: InputDecoration(labelText: l.positionEnPassant),
                    items: [
                        DropdownMenuItem(value: '-', child: Text(l.positionNone)),
                        for (final target in orderedTargets)
                            DropdownMenuItem(value: target, child: Text(target)),
                    ],
                    onChanged: widget.busy || _turn == null || targets.isEmpty
                        ? null : (value) => setState(() => _enPassant = value == '-' ? null : value),
                ),
                const SizedBox(height: 8),
                Text(l.positionEnPassantHelp),
                const SizedBox(height: 16),
                TextFormField(
                    key: const Key('position-halfmove'),
                    controller: _halfmove,
                    enabled: !widget.busy,
                    keyboardType: TextInputType.number,
                    inputFormatters: [FilteringTextInputFormatter.digitsOnly, LengthLimitingTextInputFormatter(4)],
                    decoration: InputDecoration(labelText: l.positionHalfmove),
                    onChanged: (_) => setState(() {}),
                ),
                const SizedBox(height: 16),
                TextFormField(
                    key: const Key('position-fullmove'),
                    controller: _fullmove,
                    enabled: !widget.busy,
                    keyboardType: TextInputType.number,
                    inputFormatters: [FilteringTextInputFormatter.digitsOnly, LengthLimitingTextInputFormatter(4)],
                    decoration: InputDecoration(labelText: l.positionFullmove),
                    onChanged: (_) => setState(() {}),
                ),
                const SizedBox(height: 8),
                Text(l.positionCountersHelp),
                const SizedBox(height: 16),
                if (problems.isNotEmpty)
                    Semantics(
                        liveRegion: true,
                        child: Text(
                            problems.map((p) => _problem(l, p)).join('\n'),
                            key: const Key('position-errors'),
                            style: TextStyle(color: Theme.of(context).colorScheme.error),
                        ),
                    )
                else ...[
                    Text(l.positionValid, key: const Key('position-valid')),
                    const SizedBox(height: 8),
                    SelectableText(fen!, key: const Key('full-fen')),
                ],
                const SizedBox(height: 8),
                FilledButton.icon(
                    key: const Key('open-analysis'),
                    onPressed: widget.busy || fen == null ? null : () {
                        Navigator.of(context).push(MaterialPageRoute<void>(
                            builder: (_) => AnalysisPage(position: position),
                        ));
                    },
                    icon: const Icon(Icons.analytics_outlined),
                    label: Text(l.analysisOpen),
                ),
                const SizedBox(height: 8),
                FilledButton.icon(
                    key: const Key('copy-fen'),
                    onPressed: widget.busy || fen == null ? null : () async {
                        await Clipboard.setData(ClipboardData(text: fen));
                        if (context.mounted) {
                            ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(l.positionCopied)));
                        }
                    },
                    icon: const Icon(Icons.copy),
                    label: Text(l.positionCopyFen),
                ),
            ],
        );
    }
}

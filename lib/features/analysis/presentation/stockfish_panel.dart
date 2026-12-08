import 'package:flutter/material.dart';

import '../../../app/l10n/app_localizations.dart';
import '../data/stockfish_transport.dart';
import '../data/uci_transport.dart';
import '../domain/engine_evaluation.dart';
import '../domain/stockfish_controller.dart';

class StockfishPanel extends StatefulWidget {
    const StockfishPanel({super.key, required this.position, this.createTransport});
    final EnginePosition position;
    final UciTransport Function()? createTransport;

    @override
    State<StockfishPanel> createState() => _StockfishPanelState();
}

class _StockfishPanelState extends State<StockfishPanel> {
    late final StockfishController _controller;
    late final AppLifecycleListener _lifecycle;

    @override
    void initState() {
        super.initState();
        _controller = StockfishController(createTransport: widget.createTransport ?? createStockfishTransport);
        _controller.addListener(_changed);
        _lifecycle = AppLifecycleListener(onInactive: _controller.pause,
            onHide: _controller.pause, onPause: _controller.pause, onResume: _controller.resume);
        _controller.analyze(widget.position);
    }

    void _changed() {
        if (mounted) setState(() {});
    }

    @override
    void didUpdateWidget(StockfishPanel oldWidget) {
        super.didUpdateWidget(oldWidget);
        if (oldWidget.position.command != widget.position.command || oldWidget.position.fen != widget.position.fen) {
            _controller.analyze(widget.position);
        }
    }

    @override
    void dispose() {
        _lifecycle.dispose();
        _controller.removeListener(_changed);
        _controller.dispose();
        super.dispose();
    }

    @override
    Widget build(BuildContext context) {
        final l = AppLocalizations.of(context)!;
        final value = _controller.evaluation;
        final phase = _controller.phase;
        final status = switch (phase) {
            StockfishPhase.idle || StockfishPhase.starting => l.engineStarting,
            StockfishPhase.searching => l.engineSearching,
            StockfishPhase.complete => value == null ? l.engineNoMoves : l.engineComplete,
            StockfishPhase.paused => l.enginePaused,
            StockfishPhase.error => l.engineError,
            StockfishPhase.unsupported => l.engineUnsupported,
        };
        return Card(
            margin: const EdgeInsets.symmetric(vertical: 12),
            child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                        Text('Stockfish', style: Theme.of(context).textTheme.titleMedium),
                        Text(status, key: const Key('engine-status')),
                        const SizedBox(height: 8),
                        Text('${l.engineEvaluation}: ${value?.score ?? '—'}', key: const Key('engine-score')),
                        Text('${l.engineBestMove}: ${value?.bestMove ?? '—'}', key: const Key('engine-best-move')),
                        SelectableText('${l.engineVariation}: ${value?.variation ?? '—'}', key: const Key('engine-variation')),
                        if (value != null && value.depth > 0) Text('${l.engineDepth}: ${value.depth}'),
                        const SizedBox(height: 8),
                        Text(l.engineResources, style: Theme.of(context).textTheme.bodySmall),
                        if (phase == StockfishPhase.error)
                            TextButton(onPressed: _controller.retry, child: Text(l.engineRetry)),
                    ],
                ),
            ),
        );
    }
}

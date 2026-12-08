import 'package:chess_scanner/app/l10n/app_localizations.dart';
import 'package:chess_scanner/features/analysis/presentation/analysis_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'analysis_session_test.dart' show positionFromFen, initialFen;
import 'analysis_page_test.dart' show square;
import 'position_review_flow_test.dart' show tapVisible;
import 'support/fake_uci_transport.dart';

Future<void> openEngine(WidgetTester tester, FakeUciTransport transport, {Locale locale = const Locale('en')}) async {
    await tester.pumpWidget(MaterialApp(
        locale: locale, localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: AnalysisPage(position: positionFromFen(initialFen), engineFactory: () => transport),
    ));
    await tester.pump(const Duration(milliseconds: 200));
    await tester.pumpAndSettle();
}

void main() {
    testWidgets('engine output shows evaluation, best move and PV without changing the board', (tester) async {
        final transport = FakeUciTransport();
        await openEngine(tester, transport);
        transport.emit('info depth 12 score cp 35 pv e2e4 e7e5 g1f3');
        transport.emit('bestmove e2e4 ponder e7e5');
        await tester.pumpAndSettle();
        expect(find.text('Evaluation: +0.35'), findsOneWidget);
        expect(find.text('Best move: e4'), findsOneWidget);
        expect(find.text('Principal variation: 1. e4 e5 2. Nf3'), findsOneWidget);
        expect(find.text('Depth: 12'), findsOneWidget);
        expect(tester.widget<SelectableText>(find.byKey(const Key('analysis-fen'))).data, initialFen);
        expect(find.text('No moves yet.'), findsOneWidget);
        await tester.pumpWidget(const SizedBox());
        await tester.pumpAndSettle();
        expect(transport.closed, isTrue);
    });

    testWidgets('moving pieces clears the old score and refreshes the new position', (tester) async {
        final transport = FakeUciTransport();
        await openEngine(tester, transport);
        transport.emit('info depth 12 score cp 35 pv e2e4');
        transport.emit('bestmove e2e4');
        await tester.pumpAndSettle();
        await tapVisible(tester, square('e2'));
        await tapVisible(tester, square('e4'));
        expect(find.text('Evaluation: +0.35'), findsNothing);
        await tester.pump(const Duration(milliseconds: 200));
        await tester.pumpAndSettle();
        expect(transport.commands, contains('position fen $initialFen moves e2e4'));
        transport.emit('info depth 10 score cp 21 pv e7e5 g1f3');
        transport.emit('bestmove e7e5');
        await tester.pumpAndSettle();
        expect(find.text('Evaluation: -0.21'), findsOneWidget);
        expect(find.text('Best move: e5'), findsOneWidget);
        await tester.pumpWidget(const SizedBox());
        await tester.pumpAndSettle();
    });

    testWidgets('leaving during a search stops and closes the engine', (tester) async {
        final transport = FakeUciTransport();
        await openEngine(tester, transport);
        expect(transport.commands.last, 'go movetime 2000 depth 20');
        await tester.pumpWidget(const SizedBox());
        await tester.pumpAndSettle();
        expect(transport.commands.last, 'stop');
        expect(transport.closed, isTrue);
        expect(tester.takeException(), isNull);
    });

    testWidgets('background lifecycle pauses and closes the engine; failures remain localized', (tester) async {
        final transport = FakeUciTransport()..autoStop = true;
        await openEngine(tester, transport, locale: const Locale('es'));
        tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
        await tester.pumpAndSettle();
        expect(find.text('Análisis pausado en segundo plano.'), findsOneWidget);
        expect(transport.commands.last, 'stop');
        expect(transport.closed, isTrue);
        await tester.pumpWidget(const SizedBox());
        tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
        await tester.pumpAndSettle();
    });

    testWidgets('startup failure offers retry without disabling legal moves', (tester) async {
        final transport = FakeUciTransport()..failStart = true;
        await openEngine(tester, transport, locale: const Locale('es'));
        await tester.pump(const Duration(milliseconds: 200));
        await tester.pumpAndSettle();
        expect(find.text('Reintentar análisis'), findsOneWidget, reason: '${tester.widget<Text>(find.byKey(const Key('engine-status'))).data}, closed=${transport.closed}, commands=${transport.commands}');
        expect(transport.closed, isTrue);
        await tapVisible(tester, square('e2'));
        await tapVisible(tester, square('e4'));
        await tester.pump(const Duration(milliseconds: 200));
        await tester.pumpAndSettle();
        expect(find.text('Mueven negras'), findsOneWidget);
        await tester.pumpWidget(const SizedBox());
        await tester.pumpAndSettle();
    });
}

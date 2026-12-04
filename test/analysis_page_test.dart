import 'package:chess_scanner/app/l10n/app_localizations.dart';
import 'package:chess_scanner/features/analysis/presentation/analysis_page.dart';
import 'package:chess_scanner/shared/presentation/chess_board.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

import 'analysis_session_test.dart' show initialFen, positionFromFen;
import 'position_review_flow_test.dart' show openRecognized, tapVisible, select, placement;

Finder square(String name) => find.byKey(ValueKey('analysis-square-${ChessBoard.squareIndex(name)}'));
String fen(WidgetTester tester) => tester.widget<SelectableText>(find.byKey(const Key('analysis-fen'))).data!;

Future<void> openAnalysis(WidgetTester tester, {String initial = initialFen, Locale locale = const Locale('en')}) async {
    await tester.pumpWidget(MaterialApp(
        locale: locale,
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: AnalysisPage(position: positionFromFen(initial)),
    ));
    await tester.pumpAndSettle();
}

Future<void> play(WidgetTester tester, String from, String to) async {
    await tapVisible(tester, square(from));
    await tapVisible(tester, square(to));
}

void main() {
    testWidgets('review opens the exact validated position and returns without changing it', (tester) async {
        var requests = 0;
        await openRecognized(tester, response: (_) async {
            requests++;
            return http.Response('{"piecePlacement":"$placement"}', 200);
        });
        expect(tester.widget<FilledButton>(find.byKey(const Key('open-analysis'))).onPressed, isNull);
        await select(tester, find.byKey(const Key('position-turn')), 'Black');
        await tester.ensureVisible(find.byKey(const Key('position-fullmove')));
        await tester.enterText(find.byKey(const Key('position-fullmove')), '42');
        await tapVisible(tester, find.byKey(const ValueKey('castling-k')));
        await tapVisible(tester, find.byKey(const Key('open-analysis')));
        expect(find.byType(AnalysisPage), findsOneWidget);
        expect(fen(tester), '$placement b k - 0 42');
        await play(tester, 'e8', 'g8');
        expect(find.text('42... O-O'), findsOneWidget);
        await tester.pageBack();
        await tester.pumpAndSettle();
        expect(find.byType(AnalysisPage), findsNothing);
        expect(tester.widget<SelectableText>(find.byKey(const Key('full-fen'))).data, '$placement b k - 0 42');
        await tapVisible(tester, find.byKey(const Key('open-analysis')));
        expect(fen(tester), '$placement b k - 0 42');
        expect(find.text('No moves yet.'), findsOneWidget);
        expect(requests, 1);
    });

    testWidgets('legal destinations, invalid moves and both turns work on a phone-sized board', (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        await openAnalysis(tester);
        expect(find.byWidgetPredicate((widget) => widget is InkWell &&
            widget.key is ValueKey<String> && (widget.key as ValueKey<String>).value.startsWith('analysis-square-')),
            findsNWidgets(64));
        expect(fen(tester), initialFen);
        for (final name in ['analysis-original', 'analysis-back', 'analysis-forward', 'analysis-end']) {
            expect(tester.widget<IconButton>(find.byKey(Key(name))).onPressed, isNull);
        }
        await tapVisible(tester, square('e7'));
        expect(find.byKey(const ValueKey('legal-destination-20')), findsNothing);
        await tapVisible(tester, square('e2'));
        expect(find.byKey(const ValueKey('legal-destination-36')), findsOneWidget);
        expect(find.byKey(const ValueKey('legal-destination-44')), findsOneWidget);
        await tapVisible(tester, square('e5'));
        expect(fen(tester), initialFen);
        await play(tester, 'e2', 'e4');
        expect(find.text('Black to move'), findsOneWidget);
        expect(find.text('1. e4'), findsOneWidget);
        expect(fen(tester), 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1');
        await play(tester, 'e7', 'e5');
        expect(find.text('White to move'), findsOneWidget);
        expect(find.text('1... e5'), findsOneWidget);
        expect(tester.takeException(), isNull);
    });

    testWidgets('history navigation, original position, move chips and replacement continuation', (tester) async {
        await openAnalysis(tester);
        await play(tester, 'e2', 'e4');
        final afterWhite = fen(tester);
        await play(tester, 'e7', 'e5');
        final afterBlack = fen(tester);
        await tapVisible(tester, find.byKey(const Key('analysis-back')));
        expect(fen(tester), afterWhite);
        await tapVisible(tester, find.byKey(const Key('analysis-forward')));
        expect(fen(tester), afterBlack);
        await tapVisible(tester, find.byKey(const Key('analysis-original')));
        expect(fen(tester), initialFen);
        expect(find.text('1... e5'), findsOneWidget);
        await tapVisible(tester, find.byKey(const Key('analysis-end')));
        expect(fen(tester), afterBlack);
        await tapVisible(tester, find.byKey(const ValueKey('analysis-ply-1')));
        expect(fen(tester), afterWhite);
        await play(tester, 'c7', 'c5');
        expect(find.text('1... e5'), findsNothing);
        expect(find.text('1... c5'), findsOneWidget);
        expect(tester.widget<IconButton>(find.byKey(const Key('analysis-forward'))).onPressed, isNull);
    });

    testWidgets('promotion can be cancelled and all four pieces are offered', (tester) async {
        const initial = '4k3/P7/8/8/8/8/8/4K3 w - - 0 18';
        await openAnalysis(tester, initial: initial);
        await play(tester, 'a7', 'a8');
        expect(find.text('Choose a promotion piece'), findsOneWidget);
        for (final promotion in ['q', 'r', 'b', 'n']) {
            expect(find.byKey(ValueKey('promote-$promotion')), findsOneWidget);
        }
        await tester.tap(find.text('Cancel'));
        await tester.pumpAndSettle();
        expect(fen(tester), initial);
        expect(find.text('No moves yet.'), findsOneWidget);
        await tapVisible(tester, square('a8'));
        await tester.tap(find.byKey(const ValueKey('promote-n')));
        await tester.pumpAndSettle();
        expect(fen(tester), 'N3k3/8/8/8/8/8/8/4K3 b - - 0 18');
        expect(find.text('18. a8=N'), findsOneWidget);
        await tapVisible(tester, find.byKey(const Key('analysis-back')));
        expect(fen(tester), initial);
        await tapVisible(tester, find.byKey(const Key('analysis-forward')));
        expect(fen(tester), 'N3k3/8/8/8/8/8/8/4K3 b - - 0 18');
    });

    testWidgets('mate, stalemate and checked side are shown with localized controls', (tester) async {
        await openAnalysis(tester, initial: '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1', locale: const Locale('es'));
        expect(find.text('Análisis de la posición'), findsOneWidget);
        expect(find.text('Jaque mate'), findsOneWidget);
        expect(find.byTooltip('Volver a la posición original'), findsOneWidget);
        await play(tester, 'h8', 'h7');
        expect(fen(tester), '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1');
        // A new key ensures a separate analysis session for the next fixture.
        await tester.pumpWidget(const SizedBox());
        await openAnalysis(tester, initial: '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
        expect(find.text('Stalemate'), findsOneWidget);
        await tester.pumpWidget(const SizedBox());
        await openAnalysis(tester, initial: 'k3r3/8/8/8/8/8/8/4K3 w - - 0 1');
        expect(find.text('White to move · Check'), findsOneWidget);
    });
}

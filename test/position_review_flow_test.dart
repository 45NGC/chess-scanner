import 'dart:async';
import 'dart:convert';

import 'package:chess_scanner/app/l10n/app_localizations.dart';
import 'package:chess_scanner/features/scan/data/boardsnap_client.dart';
import 'package:chess_scanner/features/scan/data/scan_image_picker.dart';
import 'package:chess_scanner/features/scan/domain/reviewed_position.dart';
import 'package:chess_scanner/features/scan/presentation/position_review_form.dart';
import 'package:chess_scanner/features/scan/presentation/scan_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image_picker/image_picker.dart';

const placement = 'r3k2r/pppp1ppp/8/4p3/8/8/PPPPPPPP/R3K2R';

class ReviewPicker extends ScanImagePicker {
    @override
    bool get supportsCamera => true;
    @override
    Future<RecoveredScanImage?> recover() async => null;
    @override
    Future<XFile?> pick(ImageSource source) async => XFile.fromData(base64Decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=',
    ));
}

Future<void> tapVisible(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await tester.tap(finder);
    await tester.pumpAndSettle();
}

Future<void> select(WidgetTester tester, Finder dropdown, String label) async {
    await tapVisible(tester, dropdown);
    await tester.tap(find.text(label).last);
    await tester.pumpAndSettle();
}

Future<void> openRecognized(WidgetTester tester, {
    Locale locale = const Locale('en'),
    Future<http.Response> Function(http.Request)? response,
}) async {
    await tester.pumpWidget(MaterialApp(
        locale: locale,
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: ScanPage(
            initialSource: ImageSource.camera,
            imagePicker: ReviewPicker(),
            client: BoardSnapClient(
                baseUrl: 'https://example.test',
                clientFactory: () => MockClient(response ?? (_) async =>
                    http.Response('{"piecePlacement":"$placement"}', 200)),
            ),
        ),
    ));
    await tester.pumpAndSettle();
    await tapVisible(tester, find.text(locale.languageCode == 'es' ? 'Reconocer' : 'Recognize'));
}

String fen(WidgetTester tester) => tester.widget<SelectableText>(find.byKey(const Key('full-fen'))).data!;

void main() {
    testWidgets('review requires turn, exports exact full FEN and copies it', (tester) async {
        final clipboard = <String>[];
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
            if (call.method == 'Clipboard.setData') clipboard.add((call.arguments as Map)['text'] as String);
            return null;
        });
        addTearDown(() => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(SystemChannels.platform, null));
        await openRecognized(tester);
        expect(find.text(placement), findsOneWidget);
        expect(find.text('Select whose turn it is.'), findsOneWidget);
        expect(find.byKey(const Key('full-fen')), findsNothing);
        expect(tester.widget<FilledButton>(find.byKey(const Key('copy-fen'))).onPressed, isNull);
        expect(tester.widget<FilledButton>(find.byKey(const Key('open-analysis'))).onPressed, isNull);
        await select(tester, find.byKey(const Key('position-turn')), 'White');
        for (final right in CastlingRight.values) {
            await tapVisible(tester, find.byKey(ValueKey('castling-${right.fen}')));
        }
        await tester.ensureVisible(find.byKey(const Key('position-halfmove')));
        await tester.enterText(find.byKey(const Key('position-halfmove')), '7');
        await tester.enterText(find.byKey(const Key('position-fullmove')), '42');
        await tester.pumpAndSettle();
        expect(fen(tester), '$placement w KQkq - 7 42');
        await tapVisible(tester, find.byKey(const Key('copy-fen')));
        expect(clipboard, ['$placement w KQkq - 7 42']);
        expect(find.text('Full FEN copied'), findsOneWidget);
    });

    testWidgets('en passant and counters are checked live and can be corrected', (tester) async {
        await openRecognized(tester);
        await select(tester, find.byKey(const Key('position-turn')), 'White');
        await select(tester, find.byType(DropdownButtonFormField<String>), 'e6');
        expect(fen(tester), '$placement w - e6 0 1');
        await tester.ensureVisible(find.byKey(const Key('position-halfmove')));
        await tester.enterText(find.byKey(const Key('position-halfmove')), '1');
        await tester.pumpAndSettle();
        expect(find.textContaining('must match a legal preceding double pawn push'), findsOneWidget);
        expect(find.byKey(const Key('full-fen')), findsNothing);
        expect(tester.widget<FilledButton>(find.byKey(const Key('copy-fen'))).onPressed, isNull);
        expect(tester.widget<FilledButton>(find.byKey(const Key('open-analysis'))).onPressed, isNull);
        await tester.enterText(find.byKey(const Key('position-halfmove')), '0');
        await tester.enterText(find.byKey(const Key('position-fullmove')), '0');
        await tester.pumpAndSettle();
        expect(find.textContaining('Enter a halfmove clock'), findsOneWidget);
        await tester.enterText(find.byKey(const Key('position-fullmove')), '2');
        await tester.pumpAndSettle();
        expect(fen(tester), '$placement w - e6 0 2');
        // Changing turn retains the chosen target visibly, but invalidates it.
        await select(tester, find.byKey(const Key('position-turn')), 'Black');
        expect(find.byKey(const Key('full-fen')), findsNothing);
        await select(tester, find.byType(DropdownButtonFormField<String>), 'None');
        expect(fen(tester), '$placement b - - 0 2');
    });

    testWidgets('piece edits revalidate selected rights and retain metadata', (tester) async {
        await openRecognized(tester);
        await select(tester, find.byKey(const Key('position-turn')), 'Black');
        await tapVisible(tester, find.byKey(const ValueKey('castling-K')));
        await tapVisible(tester, find.byKey(const ValueKey('square-63')));
        await tester.tap(find.widgetWithText(OutlinedButton, 'Empty'));
        await tester.pumpAndSettle();
        expect(find.textContaining('selected castling right requires'), findsOneWidget);
        expect(find.byKey(const Key('full-fen')), findsNothing);
        await tapVisible(tester, find.byKey(const ValueKey('square-63')));
        await tester.tap(find.widgetWithText(OutlinedButton, '♖ R'));
        await tester.pumpAndSettle();
        expect(fen(tester), '$placement b K - 0 1');
        await tapVisible(tester, find.byKey(const ValueKey('square-60')));
        await tester.tap(find.widgetWithText(OutlinedButton, 'Empty'));
        await tester.pumpAndSettle();
        expect(find.textContaining('There must be exactly one king of each color.'), findsOneWidget);
        expect(tester.widget<FilledButton>(find.byKey(const Key('copy-fen'))).onPressed, isNull);
        expect(tester.widget<FilledButton>(find.byKey(const Key('open-analysis'))).onPressed, isNull);
    });

    testWidgets('failed retry retains metadata; successful retry and new image reset it', (tester) async {
        var calls = 0;
        await openRecognized(tester, response: (_) async {
            calls++;
            return calls == 2
                ? http.Response('{"error":{"code":"BOARD_NOT_FOUND","message":"test"}}', 422)
                : http.Response('{"piecePlacement":"$placement"}', 200);
        });
        await select(tester, find.byKey(const Key('position-turn')), 'Black');
        await tapVisible(tester, find.byKey(const ValueKey('castling-k')));
        await tester.ensureVisible(find.byKey(const Key('position-fullmove')));
        await tester.enterText(find.byKey(const Key('position-fullmove')), '17');
        await tester.pumpAndSettle();
        final reviewed = fen(tester);
        await tapVisible(tester, find.text('Recognize'));
        expect(find.byKey(const Key('scan-error')), findsOneWidget);
        expect(fen(tester), reviewed);
        await tapVisible(tester, find.text('Recognize'));
        expect(find.text('Select whose turn it is.'), findsOneWidget);
        expect(tester.widget<TextFormField>(find.byKey(const Key('position-fullmove'))).controller!.text, '1');
        expect(tester.widget<CheckboxListTile>(find.byKey(const ValueKey('castling-k'))).value, isFalse);
        await select(tester, find.byKey(const Key('position-turn')), 'White');
        await tapVisible(tester, find.text('Choose image'));
        expect(find.byType(PositionReviewForm), findsNothing);
        expect(calls, 3);
    });

    testWidgets('review controls and FEN export disable during a new request', (tester) async {
        var calls = 0;
        final response = Completer<http.Response>();
        await openRecognized(tester, response: (_) async {
            calls++;
            if (calls == 1) return http.Response('{"piecePlacement":"$placement"}', 200);
            return response.future;
        });
        await select(tester, find.byKey(const Key('position-turn')), 'White');
        await tester.ensureVisible(find.text('Recognize'));
        await tester.tap(find.text('Recognize'));
        await tester.pump();
        expect(tester.widget<DropdownButtonFormField<SideToMove>>(find.byKey(const Key('position-turn'))).onChanged, isNull);
        expect(tester.widget<CheckboxListTile>(find.byKey(const ValueKey('castling-K'))).onChanged, isNull);
        expect(tester.widget<TextFormField>(find.byKey(const Key('position-halfmove'))).enabled, isFalse);
        expect(tester.widget<FilledButton>(find.byKey(const Key('copy-fen'))).onPressed, isNull);
        expect(tester.widget<FilledButton>(find.byKey(const Key('open-analysis'))).onPressed, isNull);
        response.complete(http.Response('{"piecePlacement":"$placement"}', 200));
        await tester.pumpAndSettle();
    });

    testWidgets('Spanish review and validation messages are localized', (tester) async {
        await openRecognized(tester, locale: const Locale('es'));
        expect(find.text('Datos de la posición'), findsOneWidget);
        expect(find.text('Indica quién mueve.'), findsOneWidget);
        await select(tester, find.byKey(const Key('position-turn')), 'Negras');
        expect(find.text('La posición supera las comprobaciones para analizar.'), findsOneWidget);
        expect(find.text('Copiar FEN completo'), findsOneWidget);
        expect(fen(tester), '$placement b - - 0 1');
    });
}

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/main.dart' as app;

void main() {
  testWidgets('provides MaterialLocalizations for the German locale', (
    tester,
  ) async {
    late MaterialLocalizations materialLocalizations;

    await tester.pumpWidget(
      MaterialApp(
        locale: const Locale('de'),
        localizationsDelegates: app.Nursery.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: Builder(
          builder: (context) {
            materialLocalizations = MaterialLocalizations.of(context);
            return const Scaffold(body: TextField());
          },
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(materialLocalizations.cancelButtonLabel, 'Abbrechen');
    expect(tester.takeException(), isNull);
  });
}

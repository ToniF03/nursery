import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/screens/messaging/messaging_sidebar.dart';

void main() {
  testWidgets('shows the status indicator on the avatar', (tester) async {
    await tester.pumpWidget(
      MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: Builder(
          builder: (context) => Scaffold(
            body: Column(
              children: [
                chatTile(
                  context,
                  'Ava Bennett',
                  () {},
                  isOnline: true,
                  avatarColor: Colors.teal,
                  accentColor: Colors.teal,
                ),
                chatTile(
                  context,
                  'Noah Brooks',
                  () {},
                  avatarColor: Colors.blue,
                  accentColor: Colors.blue,
                ),
              ],
            ),
          ),
        ),
      ),
    );

    expect(
      find.byKey(const ValueKey('chat-status-Ava Bennett')),
      findsOneWidget,
    );
    expect(
      find.byKey(const ValueKey('chat-status-Noah Brooks')),
      findsOneWidget,
    );
  });
}

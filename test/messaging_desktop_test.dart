import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/screens/messaging/messaging_content.dart';
import 'package:nursery/screens/messaging/messaging_desktop.dart';
import 'package:nursery/screens/messaging/messaging_sidebar.dart';

void main() {
  testWidgets('shows the content beside the sidebar in desktop mode', (
    tester,
  ) async {
    setIsDesktop(false);
    addTearDown(() => setIsDesktop(false));

    await tester.pumpWidget(
      const MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: Scaffold(body: MessagingDesktop()),
      ),
    );

    expect(find.byType(MessagingSidebar), findsOneWidget);
    expect(find.byType(MessagingContent), findsNothing);

    setIsDesktop(true);
    await tester.pump();

    expect(find.byType(MessagingSidebar), findsOneWidget);
    expect(find.byType(MessagingContent), findsOneWidget);
  });
}

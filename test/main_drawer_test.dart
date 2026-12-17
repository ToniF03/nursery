import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/widgets/main/main_drawer.dart';
import 'package:nursery/widgets/pill.dart';

void main() {
  testWidgets('navigates to dashboard and hides pills when collapsed', (
    tester,
  ) async {
    var selectedIndex = -1;
    var messagingTapped = false;
    var dashboardTapped = false;

    await tester.pumpWidget(
      MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: Scaffold(
          body: MainDrawer(
            onSelectedMobileIndex: (index) => selectedIndex = index,
            onDashboardTap: () => dashboardTapped = true,
            onMessagingTap: () => messagingTapped = true,
          ),
        ),
      ),
    );

    expect(find.byType(Pill), findsNWidgets(2));
    expect(find.text('0'), findsOneWidget);
    expect(find.text('32'), findsOneWidget);

    await tester.tap(find.text('Dashboard'));
    expect(selectedIndex, 0);
    expect(dashboardTapped, isTrue);

    await tester.tap(find.text('Messaging'));
    expect(selectedIndex, 3);
    expect(messagingTapped, isTrue);

    await tester.tap(find.byIcon(Icons.chevron_left));
    await tester.pumpAndSettle();

    expect(find.byType(Pill), findsNothing);
  });
}

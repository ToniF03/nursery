import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/widgets/dashboard/dashboard_timeline.dart';

void main() {
  testWidgets('scrolls horizontally on narrow screens without overflowing', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(240, 800);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    await tester.pumpWidget(
      const MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: Scaffold(body: DashboardTimeline()),
      ),
    );
    await tester.pump();

    final horizontalScrollable = tester
        .stateList<ScrollableState>(find.byType(Scrollable))
        .firstWhere(
          (state) => state.position.axisDirection == AxisDirection.right,
        );

    expect(horizontalScrollable.position.maxScrollExtent, greaterThan(0));
    expect(tester.takeException(), isNull);
  });
}

import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/widgets/dashboard/dashboard_active_staff_section.dart';
import 'package:nursery/widgets/dashboard/dashboard_info_bar.dart';
import 'package:nursery/widgets/dashboard/dashboard_priority_patients_table.dart';
import 'package:nursery/widgets/dashboard/dashboard_quick_actions.dart';
import 'package:nursery/widgets/dashboard/dashboard_shift_handover.dart';
import 'package:nursery/widgets/dashboard/dashboard_timeline.dart';
import 'package:nursery/widgets/dashboard/dashboard_top_bar.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class Dashboard extends StatefulWidget {
  const Dashboard({super.key});

  @override
  State<Dashboard> createState() => _DashboardState();
}

class _DashboardState extends State<Dashboard> {
  // Controllers and timers owned by this screen.
  final supabase = Supabase.instance.client;

  @override
  Widget build(BuildContext context) {
    // Outer layout keeps the dashboard scrollable on short or narrow screens.
    return Padding(
      padding: EdgeInsets.fromLTRB(
        isSmall ? 12 : 24,
        isSmall ? 16 : 12,
        isSmall ? 12 : 24,
        isSmall ? 8 : 10,
      ),
      child: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            SizedBox(height: layoutPadding),

            // Search and account actions.
            const DashboardTopBar(),

            // Info bar with greeting and clock.
            const DashboardInfoBar(),

            // Timeline of upcoming events.
            const DashboardTimeline(),

            const DashboardActiveStaffSection(),

            // Quick action buttons for common tasks.
            const DashboardQuickActions(),

            // Shift handover notes.
            const DashboardShiftHandover(),

            // Table of priority patients.
            const DashboardPriorityPatientsTable(),
          ],
        ),
      ),
    );
  }
}

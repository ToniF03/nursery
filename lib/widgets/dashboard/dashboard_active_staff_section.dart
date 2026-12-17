import 'package:material_ui/material_ui.dart';
import 'package:nursery/data/demo_data_generator.dart';
import 'package:nursery/widgets/horizontal_fade_scroll_viewer.dart';
import 'package:nursery/widgets/not_implemented_dialog.dart';
import 'package:nursery/widgets/staff_card.dart';

class DashboardActiveStaffSection extends StatelessWidget {
  const DashboardActiveStaffSection({super.key});

  @override
  Widget build(BuildContext context) {
    return HorizontalFadeScrollViewer(
      children: [
        for (final employee in DemoDataGenerator.instance.employees())
          StaffCard(
            employee: employee,
            onTap: () {
              showDialog(
                builder: (context) => const NotImplementedDialog(),
                context: context,
              );
            },
          ),
      ],
    );
  }
}

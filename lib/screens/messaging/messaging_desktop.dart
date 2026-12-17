import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/screens/messaging/messaging_content.dart';
import 'package:nursery/screens/messaging/messaging_sidebar.dart';

class MessagingDesktop extends StatelessWidget {
  const MessagingDesktop({super.key});

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<bool>(
      valueListenable: isDesktopNotifier,
      builder: (context, isDesktop, child) {
        if (isDesktop) {
          return const Row(
            children: [
              Expanded(flex: 2, child: MessagingSidebar()),
              Expanded(flex: 5, child: MessagingContent()),
            ],
          );
        }

        return const MessagingSidebar();
      },
    );
  }
}

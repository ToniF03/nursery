import 'package:material_ui/material_ui.dart';
import 'package:nursery/screens/messaging/messaging_content_body.dart';

class MessagingContent extends StatelessWidget {
  const MessagingContent({super.key});

  @override
  Widget build(BuildContext context) {
    return const Column(
      children: [
        Row(children: [
          Text('Messaging content header'),
        ],),
        Expanded(
          flex: 5,
          child: MessagingContentBody(),
        ),
      ],
    );
  }
}

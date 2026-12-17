class DemoChat {
  DemoChat({
    required this.id,
    required this.title,
    required List<String> participants,
    required List<DemoChatMessage> messages,
  }) : participants = List.unmodifiable(participants),
       messages = List.unmodifiable(messages) {
    if (this.messages.isEmpty) {
      throw ArgumentError.value(messages, 'messages', 'Must not be empty.');
    }
  }

  final String id;
  final String title;
  final List<String> participants;
  final List<DemoChatMessage> messages;

  DemoChatMessage get latestMessage => messages.last;
}

class DemoChatMessage {
  const DemoChatMessage({
    required this.sender,
    required this.text,
    required this.sentAt,
    this.isFromCurrentUser = false,
  });

  final String sender;
  final String text;
  final DateTime sentAt;
  final bool isFromCurrentUser;
}

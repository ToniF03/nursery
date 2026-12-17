import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/data/demo_data_generator.dart';

void main() {
  test('caches complete, chronological conversations in English', () {
    final generator = DemoDataGenerator.instance;
    final chats = generator.chats();

    expect(chats, same(generator.chats()));
    expect(chats.length, greaterThanOrEqualTo(20));
    expect(chats.map((chat) => chat.id).toSet(), hasLength(chats.length));
    expect(chats.map((chat) => chat.title).toSet(), hasLength(chats.length));

    for (final chat in chats) {
      expect(chat.title, isNotEmpty);
      expect(chat.participants, isNotEmpty);
      expect(chat.messages.length, greaterThanOrEqualTo(5));
      expect(
        chat.messages.every(
          (message) =>
              message.text.trim().isNotEmpty &&
              chat.participants.contains(message.sender),
        ),
        isTrue,
      );

      for (var index = 1; index < chat.messages.length; index++) {
        expect(
          chat.messages[index].sentAt.isAfter(chat.messages[index - 1].sentAt),
          isTrue,
        );
      }
    }

    expect(() => chats.clear(), throwsUnsupportedError);
    expect(() => chats.first.messages.clear(), throwsUnsupportedError);
  });
}

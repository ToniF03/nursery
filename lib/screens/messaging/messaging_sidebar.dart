import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/widgets/pill.dart';
import 'package:nursery/widgets/vertical_fade_scroll_viewer.dart';

class MessagingSidebar extends StatelessWidget {
  const MessagingSidebar({super.key});

  static const avatarColors = [
    Color(0xFF4A9B9B),
    Color(0xFF9B4A4A),
    Color(0xFF4A4A9B),
    Color(0xFF9B9B4A),
    Color(0xFF9B4A9B),
  ];

  @override
  Widget build(BuildContext context) {
    const numberTeamChannels = 2;
    const numberDirectMessages = 20;

    return Column(
      children: [
        Padding(
          padding: EdgeInsets.fromLTRB(
            layoutPadding,
            isSmall ? 16 : 12,
            layoutPadding,
            isSmall ? 8 : 10,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                AppLocalizations.of(context)!.messages,
                textAlign: TextAlign.left,
                style: TextStyle(fontSize: isSmall ? 16 : 18),
              ),

              SizedBox(height: layoutPadding),

              TextField(
                //controller: _searchController,
                enabled: true,
                style: const TextStyle(color: Colors.black),
                cursorColor: Colors.indigo,
                textAlignVertical: TextAlignVertical.center,
                decoration: InputDecoration(
                  isDense: true,
                  contentPadding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 10,
                  ),
                  filled: true,
                  fillColor: const Color(0xFFF1F1F1),
                  hintText: AppLocalizations.of(context)!.searchChats,
                  focusedBorder: OutlineInputBorder(
                    borderSide: const BorderSide(color: Colors.transparent),
                    borderRadius: BorderRadius.circular(25.7),
                  ),
                  enabledBorder: OutlineInputBorder(
                    borderSide: const BorderSide(color: Colors.transparent),
                    borderRadius: BorderRadius.circular(25.7),
                  ),
                ),
              ),
            ],
          ),
        ),

        Expanded(
          child: VerticalFadeScrollViewer(
            padding: EdgeInsets.fromLTRB(
              layoutPadding,
              layoutPadding,
              layoutPadding,
              isSmall ? 8 : 10,
            ),
            children: [
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    AppLocalizations.of(context)!.teamChannels,
                    textAlign: TextAlign.left,
                    style: TextStyle(fontSize: isSmall ? 16 : 18),
                  ),

                  SizedBox(height: layoutPadding),

                  for (var i = 0; i < numberTeamChannels; i++) ...[
                    chatTile(
                      context,
                      'Team ${i + 1}',
                      accentColor: Theme.of(context).colorScheme.primary,
                      avatarColor: avatarColors[i % avatarColors.length],
                      () {
                        // Handle chat selection
                      },
                      isOnline: i.isEven,
                      showOnlineStatus: false,
                      unreadCount: i % 6 == 0 ? i % 4 : 0,
                    ),
                  ],

                  Text(
                    AppLocalizations.of(context)!.directMessages,
                    textAlign: TextAlign.left,
                    style: TextStyle(fontSize: isSmall ? 16 : 18),
                  ),

                  SizedBox(height: layoutPadding),

                  for (var i = 0; i < numberDirectMessages; i++) ...[
                    chatTile(
                      context,
                      'Chat ${i + 1}',
                      accentColor: Theme.of(context).colorScheme.primary,
                      avatarColor:
                          avatarColors[(i + numberTeamChannels) %
                              avatarColors.length],
                      () {
                        // Handle chat selection
                      },
                      isOnline: i.isEven,
                      unreadCount: (i + 1) % 3 == 0 ? i % 4 : 0,
                    ),
                  ],
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }
}

Widget chatTile(
  BuildContext context,
  String chatName,
  VoidCallback onTap, {
  Image? avatar,
  bool isOnline = false,
  bool showOnlineStatus = true,
  bool isSelected = false,
  int unreadCount = 0,
  required Color avatarColor,
  required Color accentColor,
}) {
  final isUnread = unreadCount > 0;
  final splittedName = chatName.split(' ');
  final initials = splittedName.length >= 2
      ? '${splittedName[0][0]}${splittedName[1][0]}'
      : chatName.substring(0, 2);

  return ListTile(
    leading: Stack(
      clipBehavior: Clip.none,
      children: [
        SizedBox(
          width: 40,
          height: 40,
          child: avatar == null
              ? CircleAvatar(
                  backgroundColor: avatarColor.withAlpha(50),
                  child: Text(initials, style: TextStyle(color: avatarColor)),
                )
              : ClipOval(child: SizedBox.expand(child: avatar)),
        ),
        if (showOnlineStatus)
          Positioned(
            right: -1,
            bottom: -1,
            child: Semantics(
              label: isOnline
                  ? 'Online status indicator'
                  : 'Offline status indicator',
              child: Container(
                key: ValueKey('chat-status-$chatName'),
                width: 12,
                height: 12,
                decoration: BoxDecoration(
                  color: isOnline ? Colors.green : Colors.grey,
                  shape: BoxShape.circle,
                  border: Border.all(color: Colors.white, width: 2),
                ),
              ),
            ),
          ),
      ],
    ),
    title: Text(chatName),
    subtitle: isOnline
        ? Text(AppLocalizations.of(context)!.online)
        : Text(AppLocalizations.of(context)!.offline),
    trailing: isUnread ? Pill(text: '$unreadCount', color: accentColor) : null,
    selected: isSelected,
    onTap: onTap,
  );
}

import 'package:nursery/models/demo_chat.dart';

class DemoChatGenerator {
  DemoChatGenerator._();

  static final DemoChatGenerator instance = DemoChatGenerator._();

  late final List<DemoChat> chats = List.unmodifiable(_generateChats());

  List<DemoChat> _generateChats() {
    final now = DateTime.now();

    return List.unmodifiable([
      for (final script in _chatScripts)
        DemoChat(
          id: script.id,
          title: script.title,
          participants: script.participants,
          messages: [
            for (var index = 0; index < script.messages.length; index++)
              _message(
                now,
                minutesAgo:
                    script.latestMessageMinutesAgo +
                    (script.messages.length - index - 1) * 5,
                script: script.messages[index],
              ),
          ],
        ),
    ]);
  }

  DemoChatMessage _message(
    DateTime now, {
    required int minutesAgo,
    required _ChatMessageScript script,
  }) {
    return DemoChatMessage(
      sender: script.sender,
      text: script.text,
      sentAt: now.subtract(Duration(minutes: minutesAgo)),
      isFromCurrentUser: script.isFromCurrentUser,
    );
  }
}

const _chatScripts = <_ChatScript>[
  _ChatScript(
    id: 'evening-handover',
    title: 'Evening shift handover',
    latestMessageMinutesAgo: 4,
    participants: ['You', 'Ava Bennett', 'Noah Brooks'],
    messages: [
      _ChatMessageScript(
        'Ava Bennett',
        "I completed the 6:00 p.m. observations for Room 214. The results are within the patient's documented care plan.",
      ),
      _ChatMessageScript(
        'You',
        'Thanks, Ava. Did you update the observation chart and include the result in handover?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Ava Bennett',
        'Yes. Both are updated. The patient is comfortable, and the next check is scheduled for 7:00 p.m.',
      ),
      _ChatMessageScript(
        'Noah Brooks',
        'I will take the 7:00 p.m. check and report any change to the nurse in charge.',
      ),
      _ChatMessageScript(
        'You',
        'That works. Please follow the existing escalation guidance if anything changes.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Noah Brooks',
        'Understood. I have added the check to my handover notes.',
      ),
    ],
  ),
  _ChatScript(
    id: 'room-108-discharge',
    title: 'Room 108 discharge planning',
    latestMessageMinutesAgo: 24,
    participants: ['You', 'Priya Shah', 'James Carter'],
    messages: [
      _ChatMessageScript(
        'Priya Shah',
        'The discharge checklist for Room 108 is complete. We are still waiting for transport confirmation.',
      ),
      _ChatMessageScript(
        'You',
        'Has the family been given the expected pickup window?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'James Carter',
        'I spoke with them. They can arrive between 2:30 and 3:00 p.m.',
      ),
      _ChatMessageScript(
        'Priya Shah',
        'Thanks, James. I have requested transport for 2:45 p.m. and will confirm once it is booked.',
      ),
      _ChatMessageScript(
        'You',
        'Please update the bedside team when the transport booking is confirmed.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Priya Shah',
        'Transport is confirmed for 2:45 p.m. The bedside team has been updated.',
      ),
    ],
  ),
  _ChatScript(
    id: 'early-shift-coverage',
    title: 'Early shift coverage',
    latestMessageMinutesAgo: 44,
    participants: ['You', 'Maya Patel', 'Jordan Lee', 'Casey Nguyen'],
    messages: [
      _ChatMessageScript(
        'Maya Patel',
        'The early-shift assignments are posted. Casey is finishing the handover for Room 116 and will join us at 7:15 a.m.',
      ),
      _ChatMessageScript(
        'You',
        'Who can cover the ward desk until Casey is available?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Jordan Lee',
        'I can stay at the desk until 7:15 a.m.',
      ),
      _ChatMessageScript(
        'Maya Patel',
        'That works. I have updated the assignment board to show Jordan covering the desk.',
      ),
      _ChatMessageScript(
        'Casey Nguyen',
        'My handover is complete. I am on my way to the team area.',
      ),
      _ChatMessageScript(
        'You',
        'Great. Jordan can return to the scheduled assignment now.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Jordan Lee',
        'Confirmed. I have handed the desk over to Casey.',
      ),
    ],
  ),
  _ChatScript(
    id: 'equipment-follow-up',
    title: 'Equipment follow-up',
    latestMessageMinutesAgo: 64,
    participants: ['You', 'Emily Ross', 'Robin Taylor'],
    messages: [
      _ChatMessageScript(
        'Emily Ross',
        'The portable monitor from Room 302 is charging at the central station.',
      ),
      _ChatMessageScript(
        'You',
        'Thanks. Has the second monitor been checked for the afternoon round?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Robin Taylor',
        'Yes. The second monitor passed its routine check and is ready at the equipment bay.',
      ),
      _ChatMessageScript(
        'Emily Ross',
        'I will collect it before the afternoon round.',
      ),
      _ChatMessageScript(
        'You',
        'Please record the equipment handover on the ward checklist.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Robin Taylor',
        'Done. The checklist now records the handover and the monitor that is charging.',
      ),
    ],
  ),
  _ChatScript(
    id: 'room-116-morning-handover',
    title: 'Room 116 morning handover',
    latestMessageMinutesAgo: 84,
    participants: ['You', 'Olivia Martin', 'Casey Nguyen'],
    messages: [
      _ChatMessageScript(
        'Olivia Martin',
        'The 6:30 a.m. round for Room 116 is complete, and the observation chart is up to date.',
      ),
      _ChatMessageScript(
        'You',
        'Thank you. Is the mobility plan noted for the first transfer?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Casey Nguyen',
        'Yes. I checked the current care plan and added the reminder to the handover.',
      ),
      _ChatMessageScript(
        'You',
        'Great. Please make sure the incoming team reviews it before assisting.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Olivia Martin',
        'The incoming nurse has received the handover and confirmed the plan.',
      ),
    ],
  ),
  _ChatScript(
    id: 'room-221-transport',
    title: 'Room 221 transport',
    latestMessageMinutesAgo: 104,
    participants: ['You', 'Priya Shah', 'Daniel Kim'],
    messages: [
      _ChatMessageScript(
        'Daniel Kim',
        'The transport request for Room 221 is in. The pickup window is still pending.',
      ),
      _ChatMessageScript(
        'You',
        'Has the transport desk given an estimated response time?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Priya Shah',
        'They expect to confirm the vehicle within the next fifteen minutes.',
      ),
      _ChatMessageScript(
        'Daniel Kim',
        'I will keep the discharge checklist open until the time is confirmed.',
      ),
      _ChatMessageScript(
        'Priya Shah',
        'The vehicle is confirmed for 3:10 p.m. I have added the time to the checklist.',
      ),
    ],
  ),
  _ChatScript(
    id: 'weekend-rota',
    title: 'Weekend rota check',
    latestMessageMinutesAgo: 124,
    participants: ['You', 'Maya Patel', 'Alex Morgan'],
    messages: [
      _ChatMessageScript(
        'Maya Patel',
        'I have drafted the weekend rota and marked the two open shifts.',
      ),
      _ChatMessageScript(
        'You',
        'Thanks. Has the Sunday morning coverage been confirmed?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Alex Morgan',
        'I can cover Sunday morning. I have checked that the shift does not overlap with my Saturday hours.',
      ),
      _ChatMessageScript(
        'Maya Patel',
        'That fills the Sunday opening. I will update the rota and share the new version.',
      ),
      _ChatMessageScript(
        'You',
        'Please send the updated rota to the team once it is published.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'west-wing-break-cover',
    title: 'West wing break coverage',
    latestMessageMinutesAgo: 144,
    participants: ['You', 'Sam Wilson', 'Leila Hassan'],
    messages: [
      _ChatMessageScript(
        'Sam Wilson',
        'The west wing break schedule is ready. Leila is due for a break at 1:00 p.m.',
      ),
      _ChatMessageScript(
        'You',
        'Who is covering the desk while Leila is away?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript('Sam Wilson', 'I can cover from 1:00 to 1:30 p.m.'),
      _ChatMessageScript(
        'Leila Hassan',
        'Thanks. I will hand over the desk notes before I leave.',
      ),
      _ChatMessageScript(
        'You',
        'The coverage is noted on the schedule. Thank you both.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'activity-room-booking',
    title: 'Activity room booking',
    latestMessageMinutesAgo: 164,
    participants: ['You', 'Grace Turner', 'Oliver Reed'],
    messages: [
      _ChatMessageScript(
        'Grace Turner',
        'The activity room is booked for the music group at 10:30 a.m.',
      ),
      _ChatMessageScript(
        'You',
        'Is the room available for setup at 10:00?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Oliver Reed',
        'Yes. The previous session ends at 9:45, so the room will be clear by 10:00.',
      ),
      _ChatMessageScript(
        'Grace Turner',
        'I will set out the chairs and the song sheets before the group arrives.',
      ),
      _ChatMessageScript(
        'You',
        'The booking board is updated. Please leave the room ready for the next group.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'room-204-family-update',
    title: 'Room 204 family update',
    latestMessageMinutesAgo: 184,
    participants: ['You', 'Ava Bennett', 'Morgan Ellis'],
    messages: [
      _ChatMessageScript(
        'Morgan Ellis',
        'The family of the patient in Room 204 asked when they could receive a routine update.',
      ),
      _ChatMessageScript(
        'You',
        'Please check with the bedside nurse and agree on a suitable time to call.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Ava Bennett',
        'I have checked with the bedside nurse. A call after the afternoon round works.',
      ),
      _ChatMessageScript(
        'Morgan Ellis',
        'I will call after the round and document that the update was completed.',
      ),
      _ChatMessageScript(
        'Ava Bennett',
        'The call is complete, and the follow-up note has been added to the record.',
      ),
    ],
  ),
  _ChatScript(
    id: 'room-119-interpreter',
    title: 'Room 119 interpreter booking',
    latestMessageMinutesAgo: 204,
    participants: ['You', 'Nadia Ali', 'James Carter'],
    messages: [
      _ChatMessageScript(
        'Nadia Ali',
        'An interpreter has been requested for the care-plan discussion in Room 119.',
      ),
      _ChatMessageScript(
        'You',
        'Has the language service confirmed a time?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript('James Carter', 'They can join by video at 2:00 p.m.'),
      _ChatMessageScript(
        'Nadia Ali',
        'I have added the appointment to the ward calendar and told the bedside team.',
      ),
      _ChatMessageScript(
        'You',
        'Thanks. Please check the connection a few minutes before the discussion.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'room-132-meal-preferences',
    title: 'Room 132 meal preferences',
    latestMessageMinutesAgo: 224,
    participants: ['You', 'Elena Garcia', 'Riley Chen'],
    messages: [
      _ChatMessageScript(
        'Elena Garcia',
        'The meal preference form for Room 132 has been reviewed with the patient.',
      ),
      _ChatMessageScript(
        'You',
        'Did the catering team receive the updated choices before the lunch order?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Riley Chen',
        'Yes. I sent the confirmed choices to catering before the order deadline.',
      ),
      _ChatMessageScript(
        'Elena Garcia',
        'I have added the same preferences to the bedside notes.',
      ),
      _ChatMessageScript(
        'You',
        'Great. We can check that the correct meal arrives at lunchtime.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'wheelchair-service',
    title: 'Wheelchair service request',
    latestMessageMinutesAgo: 244,
    participants: ['You', 'Robin Taylor', 'Emily Ross'],
    messages: [
      _ChatMessageScript(
        'Emily Ross',
        'The wheelchair from the east corridor needs a brake check before it is used again.',
      ),
      _ChatMessageScript(
        'You',
        'Has it been labelled and moved out of the equipment bay?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Robin Taylor',
        'Yes. It is labelled for inspection, and a checked replacement is available.',
      ),
      _ChatMessageScript(
        'Emily Ross',
        'I have moved the replacement to the east corridor.',
      ),
      _ChatMessageScript(
        'Robin Taylor',
        'The service request is logged. I will update the equipment board after the inspection.',
      ),
    ],
  ),
  _ChatScript(
    id: 'treatment-room-supplies',
    title: 'Treatment room supplies',
    latestMessageMinutesAgo: 264,
    participants: ['You', 'Jordan Lee', 'Priya Shah'],
    messages: [
      _ChatMessageScript(
        'Jordan Lee',
        'The treatment room is running low on disposable gloves and dressing packs.',
      ),
      _ChatMessageScript(
        'You',
        'Can you check the stock cupboard before we place a new order?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Priya Shah',
        'I checked the cupboard. There are two unopened boxes of gloves and one dressing pack left.',
      ),
      _ChatMessageScript(
        'Jordan Lee',
        'I have added both items to the restock list.',
      ),
      _ChatMessageScript(
        'You',
        'Thanks. Please let the shift lead know when the supplies arrive.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'room-210-report-follow-up',
    title: 'Room 210 report follow-up',
    latestMessageMinutesAgo: 284,
    participants: ['You', 'Dr. Morgan', 'Ava Bennett'],
    messages: [
      _ChatMessageScript(
        'Ava Bennett',
        'The requested report for Room 210 has arrived in the record.',
      ),
      _ChatMessageScript(
        'You',
        'Has the responsible clinician been notified that it is available?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Dr. Morgan',
        'I have been notified and will review it during the next scheduled round.',
      ),
      _ChatMessageScript(
        'Ava Bennett',
        'I have noted the review plan in the handover so the team knows it is pending.',
      ),
      _ChatMessageScript(
        'You',
        'Thank you. Please wait for the clinician review before updating the plan.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'room-305-transfer',
    title: 'Room 305 transfer',
    latestMessageMinutesAgo: 304,
    participants: ['You', 'Laura Evans', 'Ben Turner'],
    messages: [
      _ChatMessageScript(
        'Laura Evans',
        'Room 305 is scheduled to move to the east wing after the room is cleaned.',
      ),
      _ChatMessageScript(
        'You',
        'Has the receiving team been told the expected transfer time?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Ben Turner',
        'Yes. They are expecting the transfer at 11:30 a.m.',
      ),
      _ChatMessageScript(
        'Laura Evans',
        'The room is ready, and the receiving team has confirmed.',
      ),
      _ChatMessageScript(
        'You',
        'Please update the transfer board and hand over the belongings checklist.',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Ben Turner',
        'Both are updated. The transfer is complete.',
      ),
    ],
  ),
  _ChatScript(
    id: 'room-208-quiet-hours',
    title: 'Room 208 quiet hours',
    latestMessageMinutesAgo: 324,
    participants: ['You', 'Leila Hassan', 'Sam Wilson'],
    messages: [
      _ChatMessageScript(
        'Leila Hassan',
        'The patient in Room 208 asked whether the hallway could be kept quieter during the afternoon rest period.',
      ),
      _ChatMessageScript(
        'You',
        'Can we add a reminder to the handover and reduce avoidable noise nearby?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Sam Wilson',
        'I have added the reminder and moved the supply trolley away from that doorway.',
      ),
      _ChatMessageScript(
        'Leila Hassan',
        'The rest period is now noted on the room board.',
      ),
      _ChatMessageScript(
        'You',
        'Thanks. Please keep the usual checks in place while respecting the request.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'morning-team-meeting',
    title: 'Morning team meeting',
    latestMessageMinutesAgo: 344,
    participants: ['You', 'Maya Patel', 'Riley Chen'],
    messages: [
      _ChatMessageScript(
        'Maya Patel',
        'I have shared the notes from this morning meeting with the team.',
      ),
      _ChatMessageScript(
        'You',
        'Are the room assignments and follow-up tasks included?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Riley Chen',
        'Yes. The notes list each assignment, the person responsible, and the planned check-in time.',
      ),
      _ChatMessageScript(
        'Maya Patel',
        'I have also added the date for our next team review.',
      ),
      _ChatMessageScript(
        'You',
        'Everything looks clear. Please keep the shared copy updated if tasks change.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'room-127-visitor-arrival',
    title: 'Room 127 visitor arrival',
    latestMessageMinutesAgo: 364,
    participants: ['You', 'Morgan Ellis', 'Olivia Martin'],
    messages: [
      _ChatMessageScript(
        'Morgan Ellis',
        'Reception called to say the visitor for Room 127 is expected at 4:00 p.m.',
      ),
      _ChatMessageScript(
        'You',
        'Has the bedside team been given the arrival window?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Olivia Martin',
        'Yes. I passed the information to the team and checked that the visit is on the schedule.',
      ),
      _ChatMessageScript(
        'Morgan Ellis',
        'I will let reception know who to contact when the visitor arrives.',
      ),
      _ChatMessageScript(
        'You',
        'Thanks. Please update the schedule if the arrival time changes.',
        isFromCurrentUser: true,
      ),
    ],
  ),
  _ChatScript(
    id: 'room-312-therapy-schedule',
    title: 'Room 312 therapy schedule',
    latestMessageMinutesAgo: 384,
    participants: ['You', 'Daniel Kim', 'Grace Turner'],
    messages: [
      _ChatMessageScript(
        'Daniel Kim',
        'The therapy team has offered a 10:45 a.m. session for Room 312.',
      ),
      _ChatMessageScript(
        'You',
        'Does that time fit around the existing schedule?',
        isFromCurrentUser: true,
      ),
      _ChatMessageScript(
        'Grace Turner',
        'Yes. The room is free then, and I have confirmed the time with the therapy team.',
      ),
      _ChatMessageScript(
        'Daniel Kim',
        'I have added the appointment to the daily schedule.',
      ),
      _ChatMessageScript(
        'You',
        'Please remind the team before the session and record any schedule changes.',
        isFromCurrentUser: true,
      ),
    ],
  ),
];

class _ChatScript {
  const _ChatScript({
    required this.id,
    required this.title,
    required this.latestMessageMinutesAgo,
    required this.participants,
    required this.messages,
  });

  final String id;
  final String title;
  final int latestMessageMinutesAgo;
  final List<String> participants;
  final List<_ChatMessageScript> messages;
}

class _ChatMessageScript {
  const _ChatMessageScript(
    this.sender,
    this.text, {
    this.isFromCurrentUser = false,
  });

  final String sender;
  final String text;
  final bool isFromCurrentUser;
}

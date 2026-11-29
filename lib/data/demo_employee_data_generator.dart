import 'dart:math';

import 'package:nursery/models/demo_employee.dart';

class DemoEmployeeDataGenerator {
  DemoEmployeeDataGenerator({int? seed}) : _random = Random(seed);

  final Random _random;

  static const _names = [
    ('Aisha', 'Rahman'),
    ('Amelia', 'Brooks'),
    ('Carlos', 'Rivera'),
    ('Daniel', 'Kim'),
    ('Elena', 'Petrova'),
    ('Emily', 'Foster'),
    ('Grace', 'Mensah'),
    ('Hannah', 'Schmidt'),
    ('Isaac', 'Okafor'),
    ('Jack', 'Mitchell'),
    ('Leila', 'Hassan'),
    ('Liam', 'Bennett'),
    ('Maria', 'Santos'),
    ('Noah', 'Clarke'),
    ('Olivia', 'Turner'),
    ('Sofia', 'Marin'),
  ];

  static const _roles = [
    'Registered Nurse',
    'Nursing Assistant',
    'Ward Manager',
    'Care Coordinator',
    'Physiotherapist',
    'Physician',
    'Pharmacist',
    'Healthcare Assistant',
  ];

  static const _companies = [
    'Northgate Hospital',
    'Riverside Care Centre',
    'Oakwood Medical Centre',
    'Greenfield Nursing Home',
    'Westbrook Health Services',
  ];

  List<DemoEmployee> generateEmployees(int count) {
    if (count < 0) {
      throw ArgumentError.value(
        count,
        'count',
        'Must be greater than or equal to zero.',
      );
    }

    final today = DateTime.now();
    return List<DemoEmployee>.generate(count, (_) {
      final name = _names[_random.nextInt(_names.length)];
      return DemoEmployee(
        firstName: name.$1,
        lastName: name.$2,
        role: _roles[_random.nextInt(_roles.length)],
        company: _companies[_random.nextInt(_companies.length)],
        birthday: _generateBirthday(today),
      );
    }, growable: false);
  }

  DateTime _generateBirthday(DateTime today) {
    final age = 22 + _random.nextInt(44);
    final month = 1 + _random.nextInt(12);
    final day = 1 + _random.nextInt(28);
    final birthdayHasPassed =
        month < today.month || (month == today.month && day <= today.day);
    final year = today.year - age - (birthdayHasPassed ? 0 : 1);

    return DateTime(year, month, day);
  }
}

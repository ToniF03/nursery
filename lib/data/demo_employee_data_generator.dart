import 'dart:math';

import 'package:nursery/models/demo_employee.dart';

class DemoEmployeeDataGenerator {
  DemoEmployeeDataGenerator({int? seed, this.includeAvatars = false})
    : _random = Random(seed);

  final Random _random;
  final bool includeAvatars;

  static const femaleFirstNames = [
    'Aisha',
    'Amelia',
    'Elena',
    'Emily',
    'Grace',
    'Hannah',
    'Leila',
    'Maria',
    'Olivia',
    'Sofia',
    'Abigail',
    'Alice',
    'Anna',
    'Ava',
    'Chloe',
    'Clara',
    'Ella',
    'Eva',
    'Isabella',
    'Julia',
    'Layla',
    'Lily',
    'Maya',
    'Mia',
    'Nora',
    'Zoe',
    'Sarah',
    'Emma',
    'Charlotte',
    'Sophia',
    'Amara',
    'Fatima',
    'Naomi',
    'Priya',
    'Anika',
    'Nadia',
    'Lucia',
    'Valentina',
    'Camila',
    'Mila',
    'Freya',
    'Isla',
    'Ruby',
    'Violet',
    'Talia',
    'Yasmin',
    'Zara',
    'Imani',
    'Keira',
    'Lila',
  ];

  static const maleFirstNames = [
    'Carlos',
    'Daniel',
    'Isaac',
    'Jack',
    'Liam',
    'Noah',
    'Adam',
    'Alexander',
    'Benjamin',
    'Caleb',
    'David',
    'Ethan',
    'Felix',
    'Gabriel',
    'Henry',
    'James',
    'Lucas',
    'Mason',
    'Oliver',
    'Samuel',
    'Thomas',
    'William',
    'Aaron',
    'Adrian',
    'Andrew',
    'Anthony',
    'Arthur',
    'Brandon',
    'Christopher',
    'Dylan',
    'Elijah',
    'Eric',
    'George',
    'Hugo',
    'Julian',
    'Leo',
    'Mateo',
    'Nathan',
    'Owen',
    'Peter',
    'Rafael',
    'Sebastian',
    'Theo',
    'Victor',
    'Xavier',
    'Yusuf',
    'Arjun',
    'Diego',
    'Finn',
    'Marcus',
  ];

  static const lastNames = [
    'Rahman',
    'Brooks',
    'Rivera',
    'Kim',
    'Petrova',
    'Foster',
    'Mensah',
    'Schmidt',
    'Okafor',
    'Mitchell',
    'Hassan',
    'Bennett',
    'Santos',
    'Clarke',
    'Turner',
    'Marin',
    'Garcia',
    'Johnson',
    'Williams',
    'Brown',
    'Jones',
    'Miller',
    'Davis',
    'Wilson',
    'Anderson',
    'Thomas',
    'Taylor',
    'Moore',
    'Martin',
    'Lee',
    'White',
    'Harris',
    'Lewis',
    'Walker',
    'Young',
    'Hall',
    'Allen',
    'Wright',
    'Scott',
    'Green',
    'Adams',
    'Baker',
    'Nelson',
    'Carter',
    'Roberts',
    'Evans',
    'Perez',
    'Morgan',
    'Cooper',
    'Ward',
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

    return List<DemoEmployee>.generate(count, (index) {
      final isFemale = _random.nextBool();
      final firstNames = isFemale ? femaleFirstNames : maleFirstNames;
      final firstNameIndex = _random.nextInt(firstNames.length);
      final firstName = firstNames[firstNameIndex];
      final lastNameIndex = _random.nextInt(lastNames.length);
      final lastName = lastNames[lastNameIndex];
      final avatarNumber = firstNameIndex + lastNameIndex;

      return DemoEmployee(
        firstName: firstName,
        lastName: lastName,
        role: _roles[_random.nextInt(_roles.length)],
        company: _companies[_random.nextInt(_companies.length)],
        birthday: _generateBirthday(today),
        avatarUrl: includeAvatars
            ? _generateAvatarUrl(isFemale, avatarNumber)
            : null,
      );
    }, growable: false);
  }

  String _generateAvatarUrl(bool isFemale, int number) =>
      'https://randomuser.me/api/portraits/'
      '${isFemale ? 'women' : 'men'}/$number.jpg';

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

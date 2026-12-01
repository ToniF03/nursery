import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/data/demo_employee_data_generator.dart';

void main() {
  test('randomly generates first names from both gender groups', () {
    final firstNames = DemoEmployeeDataGenerator(
      seed: 42,
    ).generateEmployees(100).map((employee) => employee.firstName);

    expect(DemoEmployeeDataGenerator.femaleFirstNames, hasLength(50));
    expect(DemoEmployeeDataGenerator.maleFirstNames, hasLength(50));
    expect(DemoEmployeeDataGenerator.lastNames, hasLength(50));
    expect(DemoEmployeeDataGenerator.femaleFirstNames.toSet(), hasLength(50));
    expect(DemoEmployeeDataGenerator.maleFirstNames.toSet(), hasLength(50));
    expect(DemoEmployeeDataGenerator.lastNames.toSet(), hasLength(50));
    expect(
      firstNames.every(
        (name) =>
            DemoEmployeeDataGenerator.femaleFirstNames.contains(name) ||
            DemoEmployeeDataGenerator.maleFirstNames.contains(name),
      ),
      isTrue,
    );
    expect(
      firstNames.any(DemoEmployeeDataGenerator.maleFirstNames.contains),
      isTrue,
    );
    expect(
      firstNames.any(DemoEmployeeDataGenerator.femaleFirstNames.contains),
      isTrue,
    );
  });

  test('generates the requested number of complete employee profiles', () {
    final employees = DemoEmployeeDataGenerator(
      seed: 42,
    ).generateEmployees(100);
    final today = DateTime.now();

    expect(employees, hasLength(100));
    expect(
      employees.map((employee) => employee.role).toSet().length,
      greaterThan(1),
    );
    expect(
      employees.map((employee) => employee.company).toSet().length,
      greaterThan(1),
    );

    for (final employee in employees) {
      expect(employee.firstName, isNotEmpty);
      expect(employee.lastName, isNotEmpty);
      expect(employee.fullName, '${employee.firstName} ${employee.lastName}');
      expect(employee.role, isNotEmpty);
      expect(employee.company, isNotEmpty);
      expect(employee.birthday.isBefore(today), isTrue);
      expect(today.year - employee.birthday.year, inInclusiveRange(22, 66));
    }
  });

  test('seed produces repeatable employee profiles', () {
    final first = DemoEmployeeDataGenerator(seed: 123).generateEmployees(20);
    final second = DemoEmployeeDataGenerator(seed: 123).generateEmployees(20);

    expect(
      first.map(
        (employee) =>
            '${employee.firstName}|${employee.lastName}|${employee.role}|'
            '${employee.company}|${employee.birthday}',
      ),
      second.map(
        (employee) =>
            '${employee.firstName}|${employee.lastName}|${employee.role}|'
            '${employee.company}|${employee.birthday}',
      ),
    );
  });

  test('uses the sum of name indices as the gender-matched photo ID', () {
    final employees = DemoEmployeeDataGenerator(
      seed: 42,
      includeAvatars: true,
    ).generateEmployees(5);

    for (final employee in employees) {
      final uri = Uri.parse(employee.avatarUrl!);
      final isFemale = DemoEmployeeDataGenerator.femaleFirstNames.contains(
        employee.firstName,
      );
      final firstNameIndex =
          (isFemale
                  ? DemoEmployeeDataGenerator.femaleFirstNames
                  : DemoEmployeeDataGenerator.maleFirstNames)
              .indexOf(employee.firstName);
      final lastNameIndex = DemoEmployeeDataGenerator.lastNames.indexOf(
        employee.lastName,
      );
      final expectedNumber = firstNameIndex + lastNameIndex;
      final actualNumber = int.parse(uri.pathSegments.last.split('.').first);

      expect(uri.host, 'randomuser.me');
      expect(
        uri.path,
        '/api/portraits/${isFemale ? 'women' : 'men'}/$expectedNumber.jpg',
      );
      expect(actualNumber, expectedNumber);
      expect(actualNumber, inInclusiveRange(0, 99));
    }
  });

  test('does not generate avatar URLs unless requested', () {
    final employees = DemoEmployeeDataGenerator(seed: 42).generateEmployees(5);

    expect(employees.every((employee) => employee.avatarUrl == null), isTrue);
  });

  test('rejects a negative employee count', () {
    expect(
      () => DemoEmployeeDataGenerator().generateEmployees(-1),
      throwsArgumentError,
    );
  });
}

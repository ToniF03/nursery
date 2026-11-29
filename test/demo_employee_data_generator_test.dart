import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/data/demo_employee_data_generator.dart';

void main() {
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

  test('rejects a negative employee count', () {
    expect(
      () => DemoEmployeeDataGenerator().generateEmployees(-1),
      throwsArgumentError,
    );
  });
}

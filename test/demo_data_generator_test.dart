import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/data/demo_data_generator.dart';

void main() {
  test('reuses generated demo data for each requested count', () {
    final generator = DemoDataGenerator.instance;

    expect(
      generator.employees(count: 17),
      same(generator.employees(count: 17)),
    );
    expect(
      generator.priorityPatients(count: 18),
      same(generator.priorityPatients(count: 18)),
    );
    expect(
      generator.handoverNotes(count: 19),
      same(generator.handoverNotes(count: 19)),
    );
  });

  test('returns immutable cached collections', () {
    final generator = DemoDataGenerator.instance;

    expect(
      () => generator.employees(count: 23).clear(),
      throwsUnsupportedError,
    );
    expect(
      () => generator.priorityPatients(count: 24).clear(),
      throwsUnsupportedError,
    );
    expect(
      () => generator.handoverNotes(count: 25).clear(),
      throwsUnsupportedError,
    );
  });
}

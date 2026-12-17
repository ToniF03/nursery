import 'package:nursery/data/demo_chat_generator.dart';
import 'package:nursery/data/demo_employee_data_generator.dart';
import 'package:nursery/data/demo_patient_data_generator.dart';
import 'package:nursery/models/demo_chat.dart';
import 'package:nursery/models/demo_employee.dart';
import 'package:nursery/models/priority_patient_row.dart';
import 'package:nursery/models/shift_handover_note.dart';

class DemoDataGenerator {
  DemoDataGenerator._();

  static final DemoDataGenerator instance = DemoDataGenerator._();

  final DemoEmployeeDataGenerator _employeeGenerator =
      DemoEmployeeDataGenerator(includeAvatars: true);
  final DemoPatientDataGenerator _patientGenerator = DemoPatientDataGenerator();
  final DemoChatGenerator _chatGenerator = DemoChatGenerator.instance;
  final Map<int, List<DemoEmployee>> _employeesByCount = {};
  final Map<int, List<PriorityPatientRow>> _patientsByCount = {};
  final Map<int, List<ShiftHandoverNote>> _handoverNotesByCount = {};

  List<DemoEmployee> employees({int count = 4}) {
    return _employeesByCount.putIfAbsent(
      count,
      () => List.unmodifiable(_employeeGenerator.generateEmployees(count)),
    );
  }

  List<PriorityPatientRow> priorityPatients({int count = 32}) {
    return _patientsByCount.putIfAbsent(
      count,
      () =>
          List.unmodifiable(_patientGenerator.generatePriorityPatients(count)),
    );
  }

  List<ShiftHandoverNote> handoverNotes({int count = 12}) {
    return _handoverNotesByCount.putIfAbsent(
      count,
      () => List.unmodifiable(
        _patientGenerator.generateShiftHandoverNotes(count),
      ),
    );
  }

  List<DemoChat> chats() => _chatGenerator.chats;
}

// ignore: unused_import
import 'package:intl/intl.dart' as intl;
import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for English (`en`).
class AppLocalizationsEn extends AppLocalizations {
  AppLocalizationsEn([String locale = 'en']) : super(locale);

  @override
  String get email => 'E-Mail';

  @override
  String get password => 'Password';

  @override
  String get login => 'Login';

  @override
  String get register => 'Register';

  @override
  String get fillBothFields => 'Please fill in both fields.';

  @override
  String get notImplementedYet => 'Not implemented yet.';

  @override
  String get notImplementedYetDescription => 'This feature is currently in development and will be soon implemented.';

  @override
  String get staffRatio => 'Staff Ratio';

  @override
  String get currentTime => 'Current Time';

  @override
  String goodMorning(String name) {
    return 'Good Morning, $name';
  }

  @override
  String goodAfternoon(String name) {
    return 'Good Afternoon, $name';
  }

  @override
  String goodEvening(String name) {
    return 'Good Evening, $name';
  }

  @override
  String get searchHeadline => 'Search for patients, schedules, or messages';

  @override
  String get searchChats => 'Search chats...';

  @override
  String roomWithNumber(String roomNumber) {
    return 'Room $roomNumber';
  }

  @override
  String get high => 'High';

  @override
  String get middle => 'Middle';

  @override
  String get low => 'Low';

  @override
  String get urgentAlerts => 'Urgent Alerts';

  @override
  String get shiftPlan => 'Shift Plan';

  @override
  String get notifications => 'Notifications';

  @override
  String get helpCenter => 'Help Center';

  @override
  String get settings => 'Settings';

  @override
  String get logout => 'Logout';

  @override
  String get authException => 'Authentication Exception';

  @override
  String get joinAsOrganization => 'Request Access as an Organization';

  @override
  String get loginInstead => 'Login instead';

  @override
  String get name => 'Name';

  @override
  String get quickActions => 'Quick Actions';

  @override
  String get logMeds => 'Log Meds';

  @override
  String get recordVitals => 'Record Vitals';

  @override
  String get patientTransfer => 'Patient Transfer';

  @override
  String get reportIncident => 'Report Incident';

  @override
  String get contactPhysician => 'Contact Physician';

  @override
  String get customize => 'Customize';

  @override
  String get codeBlue => 'Code Blue';

  @override
  String get codeBlueDescription => 'A Code Blue has been triggered. Please respond immediately.';

  @override
  String get dashboard => 'Dashboard';

  @override
  String get patient => 'Patient';

  @override
  String get patients => 'Patients';

  @override
  String get schedule => 'Schedule';

  @override
  String get messaging => 'Messaging';

  @override
  String get messages => 'Messages';

  @override
  String get collapse => 'Collapse';

  @override
  String get expand => 'Expand';

  @override
  String get priorityPatients => 'Priority Patients';

  @override
  String get room => 'Room';

  @override
  String get status => 'Status';

  @override
  String get spo2 => 'SpO2';

  @override
  String get pulse => 'Pulse';

  @override
  String get temperature => 'Temperature';

  @override
  String get temp => 'Temp';

  @override
  String get lastSync => 'Last Sync';

  @override
  String get viewAll => 'View All';

  @override
  String get noNewNotifications => 'No new notifications';

  @override
  String get critical => 'Critical';

  @override
  String get warning => 'Warning';

  @override
  String get stable => 'Stable';

  @override
  String get unknown => 'Unknown';

  @override
  String get hospitalized => 'Hospitalized';

  @override
  String get save => 'Save';

  @override
  String get cancel => 'Cancel';

  @override
  String get addANewNote => 'Add a new note...';

  @override
  String get shiftHandover => 'Shift Handover';

  @override
  String get early => 'Early';

  @override
  String get earlyShift => 'Early Shift';

  @override
  String get late => 'Late';

  @override
  String get lateShift => 'Late Shift';

  @override
  String get night => 'Night';

  @override
  String get nightShift => 'Night Shift';

  @override
  String get notes => 'Notes';

  @override
  String get today => 'Today';

  @override
  String get yesterday => 'Yesterday';

  @override
  String get tomorrow => 'Tomorrow';

  @override
  String get scanDocument => 'Scan Document';

  @override
  String get cameraUnsupported => 'Camera access is not available on this platform.';

  @override
  String get cameraUnavailable => 'No camera was found on this device.';

  @override
  String get cameraAccessDenied => 'Camera access was denied. Allow access in your device settings.';

  @override
  String get cameraStartFailed => 'The camera could not be started.';

  @override
  String get cameraCaptureFailed => 'The photo could not be captured.';

  @override
  String get takePhoto => 'Take photo';

  @override
  String get turnFlashOn => 'Use flash when taking photo';

  @override
  String get turnTorchOn => 'Turn continuous light on';

  @override
  String get turnFlashOff => 'Turn flash off';

  @override
  String get flashUnavailable => 'The camera flash is not available on this device.';

  @override
  String get torchUnavailable => 'Continuous light is not available on this device.';

  @override
  String get retakePhoto => 'Retake';

  @override
  String get usePhoto => 'Use photo';

  @override
  String get retry => 'Try again';

  @override
  String get flipPhoto => 'Flip photo';

  @override
  String get rotatePhotoClockwise => 'Rotate photo clockwise';

  @override
  String get rotatePhotoCounterClockwise => 'Rotate photo counter-clockwise';

  @override
  String get round => 'Round';

  @override
  String get medPass => 'Med Pass';

  @override
  String get now => 'Now';

  @override
  String get team => 'Team';

  @override
  String get onCallDuty => 'On Call Duty';

  @override
  String get online => 'Online';

  @override
  String get offline => 'Offline';

  @override
  String get showPassword => 'Show Password';

  @override
  String get hidePassword => 'Hide Password';

  @override
  String get teamChannels => 'Team Channels';

  @override
  String get directMessages => 'Direct Messages';
}

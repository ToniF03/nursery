import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/database_service.dart';

Future<void> logoutAndNavigate(BuildContext context) {
  return DatabaseService.instance.logoutAndNavigate(context);
}

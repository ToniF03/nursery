import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/database_service.dart';
import 'package:nursery/core/globals.dart';
import 'package:nursery/screens/dashboard.dart';
import 'package:nursery/screens/login/login_screen.dart';

// Routes between the dashboard and login screen based on the auth session.
class AuthGate extends StatefulWidget {
  const AuthGate({super.key, required this.onAuthStateChanged});

  final ValueChanged<bool> onAuthStateChanged;

  @override
  State<AuthGate> createState() => _AuthGateState();
}

class _AuthGateState extends State<AuthGate> {
  StreamSubscription<AuthenticatedUser?>? _authSubscription;
  String? _profileUserId;
  int _profileRequest = 0;
  bool _hasSyncedProfile = false;

  @override
  void initState() {
    super.initState();

    final database = DatabaseService.instance;
    _authSubscription = database.authUserChanges.listen(_syncProfile);
    _syncProfile(database.currentUser);

    // Report the initial session after the first frame, when the parent is ready.
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      widget.onAuthStateChanged(database.hasCurrentSession);
    });
  }

  void _syncProfile(AuthenticatedUser? user) {
    final userId = user?.id;
    if (_hasSyncedProfile && _profileUserId == userId) return;

    _hasSyncedProfile = true;
    _profileUserId = userId;
    final request = ++_profileRequest;
    final displayName = user?.displayName ?? '';
    final metadataFirstName = displayName.isEmpty
        ? ''
        : displayName.split(RegExp(r'\s+')).first;

    Globals()
      ..currentUser = null
      ..userName = metadataFirstName.isEmpty ? null : metadataFirstName
      ..fullName = displayName.isEmpty ? null : displayName;
    if (mounted) setState(() {});

    if (userId != null && displayName.isEmpty) {
      _loadUserName(userId, request, displayName);
    }
  }

  Future<void> _loadUserName(
    String userId,
    int request,
    String metadataName,
  ) async {
    try {
      final database = DatabaseService.instance;
      final userData = await database.getUserProfile(userId);

      if (!mounted ||
          request != _profileRequest ||
          database.currentUser?.id != userId) {
        return;
      }

      final firstName = userData?['first_name'] as String? ?? '';
      final lastName = userData?['last_name'] as String? ?? '';
      final profileFirstName = firstName.trim();
      final profileFullName = '$firstName $lastName'.trim();
      Globals()
        ..currentUser = userData
        ..userName = profileFirstName.isEmpty
            ? (metadataName.isEmpty
                  ? null
                  : metadataName.split(RegExp(r'\s+')).first)
            : profileFirstName
        ..fullName = profileFullName.isEmpty
            ? (metadataName.isEmpty ? null : metadataName)
            : profileFullName;

      setState(() {});
    } catch (e) {
      debugPrint('Get Table Exception: $e');
    }
  }

  @override
  void dispose() {
    _profileRequest++;
    _authSubscription?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final database = DatabaseService.instance;

    return StreamBuilder<AuthenticatedUser?>(
      stream: database.authUserChanges,
      builder: (context, snapshot) {
        final user = snapshot.connectionState == ConnectionState.waiting
            ? database.currentUser
            : snapshot.data;

        if (user != null) {
          return const Dashboard();
        }

        return LoginScreen(
          onLoginSuccess: () => widget.onAuthStateChanged(true),
        );
      },
    );
  }
}

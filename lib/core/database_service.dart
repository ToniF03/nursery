import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/globals.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class DatabaseService {
  DatabaseService._();

  static final DatabaseService instance = DatabaseService._();

  static const _supabaseUrl = 'https://djdwliacvcxwvulgnkxl.supabase.co';
  static const _supabasePublishableKey =
      'sb_publishable_r7gSbJX0_fkmdadEa7bcWw_i71Yu11i';

  SupabaseClient get _client => Supabase.instance.client;

  late final Stream<AuthenticatedUser?> authUserChanges = _client
      .auth
      .onAuthStateChange
      .map((authState) => _toAuthenticatedUser(authState.session?.user));

  late final Stream<bool> authSessionChanges = authUserChanges.map(
    (user) => user != null,
  );

  Future<void> initialize() {
    return Supabase.initialize(
      url: _supabaseUrl,
      publishableKey: _supabasePublishableKey,
    );
  }

  bool get hasCurrentSession => _client.auth.currentSession != null;

  AuthenticatedUser? get currentUser =>
      _toAuthenticatedUser(_client.auth.currentUser);

  Future<void> signInWithPassword({
    required String email,
    required String password,
  }) async {
    try {
      await _client.auth.signInWithPassword(email: email, password: password);
    } on AuthException catch (error) {
      throw DatabaseAuthException(error.message);
    }
  }

  Future<void> registerUser({
    required String email,
    required String password,
    required String name,
    required String organization,
  }) async {
    final AuthResponse response;
    try {
      response = await _client.auth.signUp(
        email: email,
        password: password,
        data: {'displayName': name},
      );
    } on AuthException catch (error) {
      throw DatabaseAuthException(error.message);
    }

    final userId = response.user?.id;
    if (userId == null) {
      throw StateError('Registration did not return a user ID.');
    }

    await _client.from('userData').insert({
      'id': userId,
      'company': organization,
    });
  }

  Future<Map<String, dynamic>?> getUserProfile(String userId) {
    return _client
        .from('userData')
        .select('first_name, last_name')
        .eq('id', userId)
        .maybeSingle();
  }

  Future<void> signOut() async {
    try {
      await _client.auth.signOut();
    } on AuthException catch (error) {
      throw DatabaseAuthException(error.message);
    }
  }

  Future<void> logoutAndNavigate(BuildContext context) async {
    try {
      await signOut();

      Globals().currentUser = null;
      Globals().userName = null;
      Globals().fullName = null;

      if (!context.mounted) return;

      Navigator.of(context).popUntil((route) => route.isFirst);
    } on DatabaseAuthException catch (error) {
      debugPrint('Logout Exception: ${error.message}');
    }
  }

  AuthenticatedUser? _toAuthenticatedUser(User? user) {
    if (user == null) return null;

    final displayNameValue =
        user.userMetadata?['displayName'] ?? user.userMetadata?['display_name'];
    final displayName = displayNameValue is String
        ? displayNameValue.trim()
        : '';

    return AuthenticatedUser(
      id: user.id,
      displayName: displayName.isEmpty ? null : displayName,
    );
  }
}

class AuthenticatedUser {
  const AuthenticatedUser({required this.id, this.displayName});

  final String id;
  final String? displayName;
}

class DatabaseAuthException implements Exception {
  const DatabaseAuthException(this.message);

  final String message;

  @override
  String toString() => message;
}

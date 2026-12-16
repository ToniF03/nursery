import 'dart:ui';

import 'package:flutter_svg/svg.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/database_service.dart';
import 'package:nursery/l10n/app_localizations.dart';

class RegisterPage extends StatefulWidget {
  const RegisterPage({super.key, required this.onLoginSuccess});

  final VoidCallback onLoginSuccess;

  @override
  State<RegisterPage> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<RegisterPage> {
  // Controllers collect organization, profile, and credential details.
  final TextEditingController _usernameController = TextEditingController();
  final TextEditingController _passwordController = TextEditingController();
  final TextEditingController _nameController = TextEditingController();
  final TextEditingController _organizationNameController =
      TextEditingController();

  bool _obscureText = true;

  void _showErrorSnackBar(String message) {
    ScaffoldMessenger.of(
      context,
    ).showSnackBar(SnackBar(content: Text(message)));
  }

  Future<void> signUpWithEmail(
    String email,
    String password,
    String organization,
    String name,
  ) async {
    try {
      await DatabaseService.instance.registerUser(
        email: email,
        password: password,
        name: name,
        organization: organization,
      );

      widget.onLoginSuccess();
      // IT DOES NOT REDIRECT CURRENTLY!
    } on DatabaseAuthException catch (error) {
      debugPrint('Auth-Exception: ${error.message}');
      _showErrorSnackBar(error.message);
    } catch (e) {
      debugPrint('Unexpected Error: $e');
      _showErrorSnackBar(e.toString());
    }
  }

  @override
  void dispose() {
    _usernameController.dispose();
    _passwordController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final textBoxWidth = clampDouble(
      MediaQuery.sizeOf(context).width * 0.8,
      0,
      400,
    );

    return Scaffold(
      body: SingleChildScrollView(
        child: Center(
          child: Column(
            children: [
              SvgPicture.asset(
                'assets/images/logo_with_subtitle_transparent.svg',
                width: 384,
                height: 384,
              ),
              SizedBox(
                width: textBoxWidth,
                child: TextField(
                  controller: _organizationNameController,
                  decoration: const InputDecoration(
                    labelText: "Organization",
                    border: OutlineInputBorder(),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              SizedBox(
                width: textBoxWidth,
                child: TextField(
                  controller: _nameController,
                  decoration: InputDecoration(
                    labelText: AppLocalizations.of(context)!.name,
                    border: const OutlineInputBorder(),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              SizedBox(
                width: textBoxWidth,
                child: TextField(
                  controller: _usernameController,
                  decoration: InputDecoration(
                    labelText: AppLocalizations.of(context)!.email,
                    border: const OutlineInputBorder(),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              SizedBox(
                width: textBoxWidth,
                child: TextField(
                  controller: _passwordController,
                  decoration: InputDecoration(
                    labelText: AppLocalizations.of(context)!.password,
                    border: const OutlineInputBorder(),
                    suffixIcon: IconButton(
                      icon: Icon(
                        _obscureText ? Icons.visibility_off : Icons.visibility,
                      ),
                      onPressed: () {
                        setState(() {
                          _obscureText = !_obscureText;
                        });
                      },
                      tooltip: _obscureText
                          ? AppLocalizations.of(context)!.showPassword
                          : AppLocalizations.of(context)!.hidePassword,
                    ),
                  ),
                  obscureText: _obscureText,
                ),
              ),
              const SizedBox(height: 20),
              SizedBox(
                width: textBoxWidth,
                child: Column(
                  children: [
                    ElevatedButton(
                      onPressed: () {
                        final String username = _usernameController.text.trim();
                        final String password = _passwordController.text.trim();
                        final String name = _nameController.text.trim();
                        final String organization = _organizationNameController
                            .text
                            .trim();

                        if (username.isNotEmpty &&
                            password.isNotEmpty &&
                            name.isNotEmpty &&
                            organization.isNotEmpty) {
                          signUpWithEmail(
                            username,
                            password,
                            organization,
                            name,
                          );
                          return;
                        }

                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(
                            content: Text(
                              AppLocalizations.of(context)!.fillBothFields,
                            ),
                          ),
                        );
                      },
                      child: Text(AppLocalizations.of(context)!.register),
                    ),
                    const SizedBox(height: 10),
                    ElevatedButton(
                      onPressed: () {
                        Navigator.of(context).pop();
                      },
                      child: Text(AppLocalizations.of(context)!.loginInstead),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

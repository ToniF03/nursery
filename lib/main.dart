import 'dart:async';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/core/app_locale.dart';
import 'package:nursery/core/auth_gate.dart';
import 'package:nursery/core/database_service.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/screens/messaging/messaging_desktop.dart';
import 'package:nursery/screens/messaging/messaging_sidebar.dart';
import 'package:nursery/widgets/main/main_drawer.dart';
import 'package:nursery/widgets/not_implemented_dialog.dart';

Future<void> main() async {
  await DatabaseService.instance.initialize();
  runApp(const Nursery());
}

class Nursery extends StatelessWidget {
  const Nursery({super.key});
  static const Color primaryColor = Color(0xFF4A9B9B);
  static const localizationsDelegates = <LocalizationsDelegate<dynamic>>[
    ...AppLocalizations.localizationsDelegates,
    ...GlobalMaterialLocalizations.delegates,
  ];

  // This widget is the root of your application.
  @override
  Widget build(BuildContext context) {
    // Rebuild MaterialApp whenever the app locale changes.
    return ValueListenableBuilder<Locale?>(
      valueListenable: localeNotifier,
      builder: (context, locale, child) {
        return MaterialApp(
          title: 'Nursery',
          theme: ThemeData(
            colorScheme: ColorScheme.fromSeed(seedColor: primaryColor),
            splashColor: primaryColor.withAlpha(76),
            highlightColor: primaryColor.withAlpha(25),
            hoverColor: primaryColor.withAlpha(13),
            focusColor: primaryColor.withAlpha(31),
            scaffoldBackgroundColor: const Color(0xffF5F5F5),
            appBarTheme: const AppBarTheme(
              backgroundColor: Colors.white,
              foregroundColor: Colors.black,
              elevation: 0,
              iconTheme: IconThemeData(color: Colors.black),
              titleTextStyle: TextStyle(
                color: Colors.black,
                fontSize: 20,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          home: const NurseryHomePage(),
          locale: locale,
          // If the device locale is not supported, always fall back to English.
          localeResolutionCallback: (deviceLocale, supportedLocales) {
            if (deviceLocale != null) {
              for (final supported in supportedLocales) {
                if (supported.languageCode == deviceLocale.languageCode) {
                  return supported;
                }
              }
            }
            return const Locale('en');
          },
          localizationsDelegates: Nursery.localizationsDelegates,
          supportedLocales: AppLocalizations.supportedLocales,
        );
      },
    );
  }
}

class NurseryHomePage extends StatefulWidget {
  const NurseryHomePage({super.key});

  @override
  State<NurseryHomePage> createState() => _NurseryHomePageState();
}

class _NurseryHomePageState extends State<NurseryHomePage> {
  // Tracks the mobile tab, login status, and auth stream subscription.
  int _selectedMobileIndex = 0;
  bool _isLoggedIn = false;
  final _contentNavigatorKey = GlobalKey<NavigatorState>();
  StreamSubscription<bool>? _authSubscription;

  @override
  void initState() {
    super.initState();

    // Seed login state from the current session and keep it synchronized.
    final database = DatabaseService.instance;
    _isLoggedIn = database.hasCurrentSession;
    _authSubscription = database.authSessionChanges.listen((isLoggedIn) {
      if (_isLoggedIn == isLoggedIn || !mounted) return;

      setState(() {
        _isLoggedIn = isLoggedIn;
      });
    });
  }

  @override
  void dispose() {
    _authSubscription?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        // Desktop navigation starts at 900 pixels of available width.
        final bool desktopLayout = constraints.maxWidth >= 900;
        final bool smallLayout = constraints.maxWidth < 600;
        setIsDesktop(desktopLayout);
        setIsSmall(smallLayout);

        return Scaffold(
          body: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (desktopLayout && _isLoggedIn)
                MainDrawer(
                  onSelectedMobileIndex: (index) {
                    setState(() {
                      _selectedMobileIndex = index;
                    });
                  },
                  onDashboardTap: () {
                    _contentNavigatorKey.currentState!.popUntil(
                      (route) => route.isFirst,
                    );
                  },
                  onMessagingTap: () {
                    if (isDesktop) {
                      _contentNavigatorKey.currentState!.push(
                        MaterialPageRoute<void>(
                          builder: (context) => const MessagingDesktop(),
                        ),
                      );
                    }
                    else {
                      _contentNavigatorKey.currentState!.push(
                        MaterialPageRoute<void>(
                          builder: (context) => const MessagingSidebar(),
                        ),
                      );
                    }
                  },
                ),

              Expanded(
                // Keep pushed pages inside the content area, beside the sidebar.
                child: Navigator(
                  key: _contentNavigatorKey,
                  onGenerateRoute: (settings) => MaterialPageRoute<void>(
                    settings: settings,
                    builder: (context) => AuthGate(
                      onAuthStateChanged: (value) {
                        if (_isLoggedIn == value) return;
                        setState(() {
                          _isLoggedIn = value;
                        });
                      },
                    ),
                  ),
                ),
              ),
            ],
          ),

          bottomNavigationBar: desktopLayout || !_isLoggedIn
              ? null
              : BottomNavigationBar(
                  currentIndex: _selectedMobileIndex,
                  selectedItemColor: Colors.blue,
                  unselectedItemColor: Colors.grey,
                  onTap: (index) {
                    setState(() {
                      _selectedMobileIndex = index;
                    });

                    switch (index) {
                      case 0:
                        _contentNavigatorKey.currentState!.popUntil(
                          (route) => route.isFirst,
                        );
                        break;
                      case 1:
                        showDialog(
                          context: context,
                          builder: (context) => const NotImplementedDialog(),
                        );
                        break;
                      case 2:
                        showDialog(
                          context: context,
                          builder: (context) => const NotImplementedDialog(),
                        );
                        break;
                      case 3:
                        if (isDesktop) {
                          _contentNavigatorKey.currentState!.push(
                            MaterialPageRoute<void>(
                              builder: (context) => const MessagingDesktop(),
                            ),
                          );
                        }
                        else {
                          _contentNavigatorKey.currentState!.push(
                            MaterialPageRoute<void>(
                              builder: (context) => const MessagingSidebar(),
                            ),
                          );
                        }
                        break;
                    }
                  },
                  items: [
                    BottomNavigationBarItem(
                      icon: const Icon(Icons.dashboard),
                      label: AppLocalizations.of(context)!.dashboard,
                    ),
                    BottomNavigationBarItem(
                      icon: const Icon(Icons.people),
                      label: AppLocalizations.of(context)!.patients,
                    ),
                    BottomNavigationBarItem(
                      icon: const Icon(Icons.calendar_today),
                      label: AppLocalizations.of(context)!.schedule,
                    ),
                    BottomNavigationBarItem(
                      icon: const Icon(Icons.mail_outline),
                      label: AppLocalizations.of(context)!.messaging,
                    ),
                  ],
                ),
        );
      },
    );
  }
}

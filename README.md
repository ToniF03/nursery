![nursery logo title](./assets/images/title.svg)

![](./assets/images/subtitle.svg)

---

# Nursing Professional Management System
[![style: lint](https://img.shields.io/badge/style-lint-4BC0F5.svg)](https://pub.dev/packages/lint)
[![Flutter Tests](https://github.com/ToniF03/nursery/actions/workflows/flutter_tests.yml/badge.svg)](https://github.com/ToniF03/nursery/actions/workflows/flutter_tests.yml)

A modern, cross-platform Flutter application designed for healthcare professionals to efficiently manage their daily nursing duties and improve patient care coordination.

## Overview

**Nursery** is a comprehensive mobile and desktop application built for nurses, nursing assistants, and healthcare workers to streamline their workflow. The app provides essential tools for patient management, real-time alerts, team communication, and shift planning all in one intuitive interface.

## ✨ Features

- **📊 Intelligent Dashboard** - Real-time overview of patient information and key metrics with live clock synchronization
- **🚨 Smart Alert System** - Immediate notifications for critical patient events and important care reminders
- **📅 Timeline View** - Visual representation of medication schedules, appointments, and daily patient care activities
- **🔍 Quick Search** - Rapidly access patient files and information across the system
- **👥 Patient Files Management** - Complete view and management of patient records with organized information cards
- **💬 Team Collaboration** - Secure messaging with healthcare team members for coordinated care
- **🔐 Login System** - Secure authentication with role-based access control for healthcare professionals
- **⏰ Shift Planning** - Comprehensive shift management and nurse scheduling system

## 🌍 Platform Support

This application runs seamlessly on multiple platforms:

- 📱 **Mobile**: Android and iOS
- 🌐 **Web**: Browser-based access for any device
- 🖥️ **Desktop**: Windows, macOS, and Linux support

## 🚀 Getting Started

### Prerequisites

- **Flutter SDK**: `>=3.50.1`
- **Dart SDK**: `>=3.14.0` (included with Flutter)
- **Android SDK** (for Android development)
- **Xcode** (for iOS development)
- **Git** (for version control)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/ToniF03/nursery.git
   cd nursery
   ```

2. **Install Flutter dependencies**

   ```bash
   flutter pub get
   ```

3. **Run the application**

   For mobile devices:

   ```bash
   flutter run
   ```

   For web:

   ```bash
   flutter run -d chrome
   ```

   For desktop (Windows/macOS/Linux):

   ```bash
   flutter run -d windows    # or macos, linux
   ```

## 📁 Project Structure

```
lib/
├── core/
│   ├── document_scanner/
│   │   ├── processing/
│   │   │   ├── captured_image_processor.dart  # Image processing for document scanning
│   │   │   ├── contour_detector.dart            # Contour detection
│   │   │   ├── contour_simplifier.dart          # Contour simplification
│   │   │   ├── edge_detection.dart              # Edge detection
│   │   │   ├── gaussian_blur.dart               # Gaussian blur
│   │   │   ├── image_helper.dart                # Image helper functions
│   │   │   ├── image_transformer.dart           # Image transformation functions
│   │   │   ├── perspective_transform.dart       # Perspective transformation
│   │   │   ├── quadrilateral_detector.dart      # Quadrilateral detection
│   │   │   └── tresholding.dart                 # Image thresholding
│   │   │
│   │   ├── document_scanner_pipeline.dart   # Document scanning functionality
│   │   └── document_scanner.dart   # Document scanning functionality
│   │
│   ├── app_layout_state.dart       # Application layout and state management
│   ├── app_locale.dart             # Localization helper functions
│   ├── auth_gate.dart              # Authentication state management
│   ├── auth_service.dart           # Authentication service for user login and registration
│   ├── globals.dart                # Global application state
│   └── logout_helper.dart          # Helper functions for user logout
│
├── data/
│   ├── demo_employee_data_generator.dart # Generates demo employee profiles
│   └── demo_patient_data_generator.dart  # Generates demo patient and handover data
│
├── l10n/
│   ├── app_en.arb                  # English translations
│   ├── app_de.arb                  # German translations
│   ├── app_localizations_de.dart   # Generated localization delegate for German
│   ├── app_localizations_en.dart   # Generated localization delegate for English
│   └── app_localizations.dart      # Generated localization delegate
│
├── models/
│   ├── contour.dart                # Contour model
│   ├── demo_employee.dart          # Demo employee profile
│   ├── document_corners.dart       # Document corners model
│   ├── priority_patient_row.dart   # Priority patient table row
│   ├── shift_handover_note.dart    # Shift handover note
│   └── sobel_result.dart           # Sobel edge detection result
│
├── screens/
│   ├── login/
│   │   ├── login_screen.dart       # Secure authentication screen
│   │   └── register_screen.dart    # Secure registration screen
│   │
│   ├── scanner/
│   │   ├── camera_screen_widgets.dart       # Camera screen widgets for document scanning
│   │   └── camera_screen.dart                # Camera screen for document scanning
│   │
│   ├── dashboard.dart              # Main dashboard with real-time updates
│   └── user_menu.dart              # User profile and settings menu
│
├── widgets/
│   ├── dashboard/
│   │   ├── dashboard_active_staff_section.dart       # Active staff section on the dashboard
│   │   ├── dashboard_info_bar.dart                   # Information bar with real-time clock and staff ratio
│   │   ├── dashboard_info_card.dart                  # Information card for displaying key metrics
│   │   ├── dashboard_priority_patients_table.dart    # Priority patients table on the dashboard
│   │   ├── dashboard_quick_actions.dart              # Quick action buttons for common tasks
│   │   ├── dashboard_shift_handover.dart             # Shift handover information
│   │   ├── dashboard_timeline.dart                   # Timeline for displaying events
│   │   └── dashboard_top_bar.dart                    # Top bar with navigation and user menu
│   │
│   ├── main/
│   │   └── main_drawer.dart        # Navigation drawer for main application
│   │
│   ├── alert_card.dart             # Alert notification component
│   ├── horizontal_fade_list.dart   # Horizontal list with fade effect
│   ├── not_implemented_dialog.dart # Placeholder for future features
│   ├── pill.dart                   # Reusable pill-shaped UI component
│   ├── quick_action_button.dart    # Quick action button component
│   ├── staff_card.dart             # Staff member information card
│   ├── table_view.dart             # Reusable table view component
│   └── user_button.dart            # User profile button
│
├── main.dart                       # Application entry point
└── l10n.yaml                       # Localization configuration

ml/
└── ocr/
    └── config/
        └── charset.py

test/
├── demo_employee_data_generator_test.dart # Employee generator tests
├── demo_patient_data_generator_test.dart  # Patient generator tests
├── dashboard_info_bar_test.dart
├── main_drawer_test.dart
├── pill_test.dart
└── table_view_test.dart

tool/
├── generate_database_architecture.dart  # Script to generate database architecture diagram
└── generate_uml_diagrams.dart           # Script to generate UML diagrams

android/, ios/, web/, windows/, macos/, linux/
└── Platform-specific configurations and native code
```

## 🎯 Target Audience

This application is designed for healthcare professionals including:

- Registered Nurses (RNs)
- Licensed Practical Nurses (LPNs)
- Nursing Assistants (NAs)
- Clinical Staff
- Hospital and Healthcare Facility Workers

## 🛠️ Development

### Running Tests

Execute the test suite:

```bash
flutter test
```

### Building for Release

**Android**:

```bash
flutter build apk
flutter build appbundle  # for Google Play Store
```

**iOS**:

```bash
flutter build ios
```

**Web**:

```bash
flutter build web
```

**Desktop** (Windows/macOS/Linux):

```bash
flutter build windows   # or macos, linux
```

### Code Style & Linting

This project follows Flutter and Dart best practices with analysis enabled via `analysis_options.yaml`. Run linting with:

```bash
flutter analyze
```

### Demo Employee Data

`DemoEmployeeDataGenerator` creates local demo profiles using the employee fields
from the `userData` schema: first name, last name, role, company, and birthday.
Pass a seed to get repeatable data:

```dart
import 'package:nursery/data/demo_employee_data_generator.dart';

final employees = DemoEmployeeDataGenerator(seed: 42).generateEmployees(20);
```

The generator is implemented in
[`lib/data/demo_employee_data_generator.dart`](lib/data/demo_employee_data_generator.dart);
the returned profiles use [`lib/models/demo_employee.dart`](lib/models/demo_employee.dart).

## 🏗️ Architecture

The application uses:

- **Stateful Widgets**: For dynamic, responsive UI updates
- **Material Design**: Modern, accessible UI components
- **State Management**: Currently using direct setState() (ready to scale to Provider, BLoC, or Riverpod patterns)
- **Responsive Layout**: Adapts to mobile, tablet, and desktop screen sizes

## Database Architecture Diagram

The database architecture in the generated documentation is created dynamically from
[`assets/database_schema.yaml`](assets/database_schema.yaml). The YAML file defines
the tables, their columns, key types, layout side, and relationships.

```yaml
tables:
  - name: userData
    side: left
    columns:
      - name: id
        type: uuid
        key: PK

relationships:
  - from: userData.id
    to: auth.users.uid
```

Generate or update [`assets/images/database_architecture.svg`](assets/images/database_architecture.svg)
after changing the schema:

```bash
dart pub get
dart run tool/generate_database_architecture.dart
```

You can add more tables by adding entries to `tables`, and you can add more
column-to-column references by adding entries to `relationships`.
Relationship endpoints use the fully qualified format
`TableName.ColumnName`.

## UML Diagrams

The use-case and class diagrams are generated as separate SVG files from
[`assets/diagrams.yaml`](assets/diagrams.yaml). This keeps the diagrams editable
and avoids the very small rendering produced by the previous inline Pintora blocks.

Update `use_cases`, `classes`, `actor_links`, `includes`, and
`class_relationships` in the YAML specification, then run:

```bash
dart run tool/generate_uml_diagrams.dart
```

The generated files are:

- [`assets/images/diagrams/use_case_diagram_1.svg`](assets/images/diagrams/use_case_diagram_1.svg)
- [`assets/images/diagrams/use_case_diagram_2.svg`](assets/images/diagrams/use_case_diagram_2.svg)
- [`assets/images/diagrams/class_diagram_application.svg`](assets/images/diagrams/class_diagram_application.svg)
- [`assets/images/diagrams/class_diagram_authentication.svg`](assets/images/diagrams/class_diagram_authentication.svg)
- [`assets/images/diagrams/class_diagram_dashboard.svg`](assets/images/diagrams/class_diagram_dashboard.svg)
- [`assets/images/diagrams/class_diagram_widgets.svg`](assets/images/diagrams/class_diagram_widgets.svg)
- [`assets/images/diagrams/class_diagram_services.svg`](assets/images/diagrams/class_diagram_services.svg)

## Test Case Diagram

The generator reads the literal descriptions of `test()` and `testWidgets()`
from Dart test files. Each file becomes a hierarchical tree: the test file name
is the root and each test case is a connected leaf. The generator packs trees
from multiple files onto each page to minimize the number of A4 SVGs while
keeping them within the printable area (166 × 247 mm).

```bash
dart run tool/generate_test_case_diagrams.dart
```

The default output directory is
[`assets/images/test_cases`](assets/images/test_cases). Generated pages are
named `test_case_diagrams_1.svg`, `test_case_diagrams_2.svg`, and so on. You can
pass a test directory and output directory as positional arguments. The
generator also writes `test_case_diagrams.json`, which the Typst documentation
uses to include every generated page automatically.

```bash
dart run tool/generate_test_case_diagrams.dart test assets/images/test_cases
```

Compile the documentation locally with:

```bash
typst compile --root=. assets/documentation.typ assets/documentation.pdf
```

## 📦 Built With

- [Flutter](https://flutter.dev/) (3.50.1) - Cross-platform UI framework
- [Dart](https://dart.dev/) (3.14.0) - Modern, strongly-typed programming language
- [Material Design](https://material.io/) - Google's design system
- [Cupertino Icons](https://pub.dev/packages/cupertino_icons) - iOS-style icon set
- [Flutter Lints](https://pub.dev/packages/flutter_lints) - Recommended linting rules

## 🔮 Planned Features & Enhancements

- 🔄 Real-time push notifications
- 📸 Patient photo and medical records integration
- 💬 Advanced team messaging with notification preferences
- 📊 Comprehensive analytics and reporting dashboard
- 🔗 Electronic Health Records (EHR) integration
- 📱 Offline mode with data synchronization
- 🌐 Multi-language support
- ♿ Enhanced accessibility features

## 📄 License

This project is intended purely for portfolio purposes and is not for public distribution. No person or organization may modify, publish, distribute, or use this project for commercial purposes without my prior written permission. I exclusively retain the right to sell this product.

## 💬 Support & Contribution

For questions, bug reports, or feature requests, please contact the developer.

## 📚 Resources

- [Flutter Documentation](https://docs.flutter.dev/)
- [Dart Language Guide](https://dart.dev/guides)
- [Material Design Guidelines](https://material.io/design)
- [Flutter Best Practices](https://flutter.dev/docs/testing/best-practices)

---

**Version**: 1.0.0  
**Status**: 🔄 In Development  
**Built with**: Flutter 3.50.1 & Dart 3.14.0  
**Last Updated**: 2026

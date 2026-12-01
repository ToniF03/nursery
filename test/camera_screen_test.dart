import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/document_scanner/processing/image_transformer.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/screens/scanner/camera_screen.dart';
import 'package:nursery/screens/scanner/camera_screen_widgets.dart';

void main() {
  testWidgets('refreshes captured photo after flipping it', (tester) async {
    final sourceImage = img.Image(width: 2, height: 1)
      ..setPixelRgb(0, 0, 255, 0, 0)
      ..setPixelRgb(1, 0, 0, 0, 255);
    final originalBytes = Uint8List.fromList(img.encodePng(sourceImage));
    var photoBytes = Future<Uint8List>.value(originalBytes);

    await tester.pumpWidget(
      MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: StatefulBuilder(
          builder: (context, setState) => Scaffold(
            body: CapturedPhotoView(
              photoBytes: photoBytes,
              onFlip: () {
                setState(() {
                  photoBytes = photoBytes.then(mirrorImage);
                });
              },
              onRetake: () {},
              onUse: () {},
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byIcon(Icons.flip_outlined));
    await tester.pumpAndSettle();

    final preview = tester.widget<Image>(find.byType(Image));
    expect(
      (preview.image as MemoryImage).bytes,
      orderedEquals(mirrorImage(originalBytes)),
    );
  });

  testWidgets('shows a clear message on an unsupported platform', (
    tester,
  ) async {
    debugDefaultTargetPlatformOverride = TargetPlatform.linux;
    addTearDown(() {
      debugDefaultTargetPlatformOverride = null;
    });

    await tester.pumpWidget(
      const MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: CameraScreen(),
      ),
    );

    expect(
      find.text('Camera access is not available on this platform.'),
      findsOneWidget,
    );
    expect(find.byType(CircularProgressIndicator), findsNothing);
  });

  testWidgets('attempts camera initialization on Windows', (tester) async {
    debugDefaultTargetPlatformOverride = TargetPlatform.windows;
    addTearDown(() {
      debugDefaultTargetPlatformOverride = null;
    });

    await tester.pumpWidget(
      const MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: CameraScreen(),
      ),
    );

    expect(
      find.text('Camera access is not available on this platform.'),
      findsNothing,
    );
    expect(find.byType(CircularProgressIndicator), findsOneWidget);

    await tester.pumpWidget(const SizedBox.shrink());
  });
}

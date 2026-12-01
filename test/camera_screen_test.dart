import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/document_scanner/processing/image_transformer.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/screens/scanner/camera_screen.dart';
import 'package:nursery/screens/scanner/camera_screen_widgets.dart';

void main() {
  test(
    'transforms images with clockwise and counterclockwise rotations',
    () async {
      final sourceImage = img.Image(width: 32, height: 16);
      for (var y = 0; y < sourceImage.height; y++) {
        for (var x = 0; x < sourceImage.width; x++) {
          sourceImage.setPixelRgb(x, y, x < 16 ? 255 : 0, 0, x < 16 ? 0 : 255);
        }
      }
      final originalBytes = Uint8List.fromList(img.encodePng(sourceImage));

      final clockwiseBytes = await compute(transformImage, (
        imageBytes: originalBytes,
        flipHorizontal: false,
        quarterTurns: 1,
      ));
      final clockwise = img.decodeImage(clockwiseBytes)!;
      expect(clockwise.width, 16);
      expect(clockwise.height, 32);
      expect(
        clockwise.getPixel(8, 4).r,
        greaterThan(clockwise.getPixel(8, 4).b),
      );
      expect(
        clockwise.getPixel(8, 28).b,
        greaterThan(clockwise.getPixel(8, 28).r),
      );

      final counterClockwiseBytes = await compute(transformImage, (
        imageBytes: originalBytes,
        flipHorizontal: false,
        quarterTurns: -1,
      ));
      final counterClockwise = img.decodeImage(counterClockwiseBytes)!;
      expect(counterClockwise.width, 16);
      expect(counterClockwise.height, 32);
      expect(
        counterClockwise.getPixel(8, 4).b,
        greaterThan(counterClockwise.getPixel(8, 4).r),
      );
      expect(
        counterClockwise.getPixel(8, 28).r,
        greaterThan(counterClockwise.getPixel(8, 28).b),
      );
    },
  );

  testWidgets('keeps original bytes while repeatedly flipping the preview', (
    tester,
  ) async {
    final sourceImage = img.Image(width: 2, height: 1)
      ..setPixelRgb(0, 0, 255, 0, 0)
      ..setPixelRgb(1, 0, 0, 0, 255);
    final originalBytes = Uint8List.fromList(img.encodePng(sourceImage));
    final photoBytes = Future<Uint8List>.value(originalBytes);
    var mirrored = false;
    var rotationQuarterTurns = 0;

    await tester.pumpWidget(
      MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: StatefulBuilder(
          builder: (context, setState) => Scaffold(
            body: CapturedPhotoView(
              photoBytes: photoBytes,
              mirrored: mirrored,
              rotationQuarterTurns: rotationQuarterTurns,
              onFlip: () {
                setState(() => mirrored = !mirrored);
              },
              onRotateClockwise: () {
                setState(
                  () => rotationQuarterTurns = (rotationQuarterTurns + 1) % 4,
                );
              },
              onRotateCounterClockwise: () {
                setState(
                  () => rotationQuarterTurns = (rotationQuarterTurns + 3) % 4,
                );
              },
              onRetake: () {},
              onUse: () {},
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    for (var index = 0; index < 3; index++) {
      await tester.tap(find.byIcon(Icons.flip_outlined));
      await tester.pumpAndSettle();
    }

    await tester.tap(find.byIcon(Icons.rotate_90_degrees_cw_outlined));
    await tester.pumpAndSettle();
    expect(tester.widget<RotatedBox>(find.byType(RotatedBox)).quarterTurns, 1);

    await tester.tap(find.byIcon(Icons.rotate_90_degrees_ccw_outlined));
    await tester.pumpAndSettle();
    expect(tester.widget<RotatedBox>(find.byType(RotatedBox)).quarterTurns, 0);

    await tester.tap(find.byIcon(Icons.rotate_90_degrees_ccw_outlined));
    await tester.pumpAndSettle();
    expect(tester.widget<RotatedBox>(find.byType(RotatedBox)).quarterTurns, 3);

    final preview = tester.widget<Image>(find.byType(Image));
    expect((preview.image as MemoryImage).bytes, orderedEquals(originalBytes));
    final hasHorizontalFlip = tester
        .widgetList<Transform>(find.byType(Transform))
        .any((transform) => transform.transform.storage[0] == -1);
    expect(hasHorizontalFlip, isTrue);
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

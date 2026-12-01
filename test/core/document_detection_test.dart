import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/core/document_scanner/document_scanner_pipeline.dart';

void main() {
  test('finds a page when a fingertip interrupts one border', () {
    const width = 300;
    const height = 240;
    final grayscale = Uint8List(width * height)
      ..fillRange(0, width * height, 24);

    for (var y = 30; y <= 210; y++) {
      for (var x = 40; x <= 260; x++) {
        grayscale[y * width + x] = 230;
      }
    }
    for (var y = 18; y <= 42; y++) {
      for (var x = 132; x <= 148; x++) {
        grayscale[y * width + x] = 150;
      }
    }

    final corners = const DocumentScannerPipeline().detect(
      grayscale,
      width,
      height,
    );
    expect(corners, isNotNull);
    expect(corners!.topLeft.x, closeTo(40, 15));
    expect(corners.topLeft.y, closeTo(30, 15));
    expect(corners.bottomRight.x, closeTo(260, 15));
    expect(corners.bottomRight.y, closeTo(210, 15));
  });
}

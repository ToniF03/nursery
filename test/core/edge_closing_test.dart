import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/core/document_scanner/document_scanner.dart';

void main() {
  test('closes a short break in a document border', () {
    const width = 120;
    const height = 100;
    final edges = Uint8List(width * height);

    for (var x = 10; x <= 45; x++) {
      edges[15 * width + x] = 255;
    }
    for (var x = 50; x <= 110; x++) {
      edges[15 * width + x] = 255;
    }
    for (var y = 15; y <= 85; y++) {
      edges[y * width + 10] = 255;
      edges[y * width + 110] = 255;
    }
    for (var x = 10; x <= 110; x++) {
      edges[85 * width + x] = 255;
    }

    final closed = morphologicalClosing(edges, width, height, kernelSize: 5);
    final contours = findContours(closed, width, height);
    final corners = findDocumentCorners(contours, width, height);

    expect(corners, isNotNull);
    expect(corners!.topLeft.x, closeTo(10, 4));
    expect(corners.topRight.x, closeTo(110, 4));
    expect(corners.bottomRight.y, closeTo(85, 4));
  });
}

import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:nursery/core/document_scanner/document_scanner.dart';

void main() {
  test('Sobel gradients detect a vertical edge with signed kernels', () {
    final pixels = Uint8List.fromList([0, 0, 255, 0, 0, 255, 0, 0, 255]);

    final gradients = detectGradients(pixels, 3, 3);

    expect(gradients.magnitude[4], 1020);
    expect(gradients.magnitude[0], 0);
  });

  test('Sauvola threshold keeps text dark over changing paper brightness', () {
    const width = 80;
    const height = 40;
    final pixels = Uint8List(width * height);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        pixels[y * width + x] = 80 + x;
      }
    }
    for (var x = 10; x < 70; x++) {
      pixels[20 * width + x] = 15;
    }

    final thresholded = sauvolaThreshold(pixels, width, height);

    expect(thresholded[20 * width + 30], 0);
    expect(thresholded[5 * width + 30], 255);
    expect(thresholded[5 * width + 75], 255);
    expect(thresholded.toSet(), {0, 255});
  });

  test(
    'Sauvola threshold handles tiny images and rejects invalid settings',
    () {
      expect(sauvolaThreshold(Uint8List.fromList([0]), 1, 1), [0]);
      expect(sauvolaThreshold(Uint8List.fromList([255]), 1, 1), [255]);
      expect(
        () => sauvolaThreshold(Uint8List.fromList([1, 2]), 2, 1, windowSize: 4),
        throwsArgumentError,
      );
      expect(
        () => sauvolaThreshold(Uint8List.fromList([1]), 2, 1),
        throwsArgumentError,
      );
    },
  );
}

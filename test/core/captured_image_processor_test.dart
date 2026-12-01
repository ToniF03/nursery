import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/processing/captured_image_processor.dart';

void main() {
  test('unmirrors desktop captures before returning the image', () {
    final image = img.Image(width: 16, height: 8);
    for (var y = 0; y < image.height; y++) {
      for (var x = 0; x < image.width; x++) {
        image.setPixelRgb(x, y, x < 8 ? 255 : 0, 0, x < 8 ? 0 : 255);
      }
    }

    final output = processCapturedDocument({
      'imageBytes': Uint8List.fromList(img.encodePng(image)),
      'mirrorInput': true,
    });
    final decoded = img.decodeJpg(output)!;

    expect(decoded.getPixel(2, 4).b, greaterThan(decoded.getPixel(2, 4).r));
    expect(decoded.getPixel(13, 4).r, greaterThan(decoded.getPixel(13, 4).b));
  });

  test('uses the last live border when still-image detection misses', () {
    final image = img.Image(width: 100, height: 100);
    img.fill(image, color: img.ColorRgb8(100, 100, 100));

    final output = processCapturedDocument({
      'imageBytes': Uint8List.fromList(img.encodePng(image)),
      'fallbackCorners': <double>[10, 10, 90, 10, 90, 90, 10, 90],
      'frameWidth': 100,
      'frameHeight': 100,
      'mirrorInput': false,
    });
    final decoded = img.decodeJpg(output)!;

    expect(decoded.width, 80);
    expect(decoded.height, 80);
  });
}

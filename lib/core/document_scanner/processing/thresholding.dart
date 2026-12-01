import 'dart:math';
import 'dart:typed_data';

import 'package:nursery/core/document_scanner/processing/image_helper.dart';

Uint8List sauvolaThreshold(
  Uint8List pixels,
  int width,
  int height, {
  int windowSize = 31,
  double k = 0.2,
  double dynamicRange = 128,
}) {
  validatePixelBuffer(pixels, width, height);
  if (windowSize < 3 || windowSize.isEven) {
    throw ArgumentError.value(
      windowSize,
      'windowSize',
      'Must be odd and at least 3.',
    );
  }
  if (!k.isFinite || k < 0 || k > 1) {
    throw ArgumentError.value(k, 'k', 'Must be between 0 and 1.');
  }
  if (!dynamicRange.isFinite || dynamicRange <= 0) {
    throw ArgumentError.value(
      dynamicRange,
      'dynamicRange',
      'Must be positive.',
    );
  }
  final radius = windowSize ~/ 2;
  final sums = Uint32List(width);
  final squares = Float64List(width);
  final output = Uint8List(pixels.length);
  var top = 0;
  var bottom = -1;
  void update(int y, int sign) {
    for (var x = 0; x < width; x++) {
      final value = pixels[y * width + x];
      sums[x] += sign * value;
      squares[x] += sign * value * value;
    }
  }

  for (var y = 0; y < height; y++) {
    final wantedTop = max(0, y - radius);
    final wantedBottom = min(height - 1, y + radius);
    while (top < wantedTop) {
      update(top++, -1);
    }
    while (bottom < wantedBottom) {
      update(++bottom, 1);
    }
    var left = 0;
    var right = -1;
    var sum = 0;
    var square = 0.0;
    for (var x = 0; x < width; x++) {
      final wantedLeft = max(0, x - radius);
      final wantedRight = min(width - 1, x + radius);
      while (right < wantedRight) {
        right++;
        sum += sums[right];
        square += squares[right];
      }
      while (left < wantedLeft) {
        sum -= sums[left];
        square -= squares[left];
        left++;
      }
      final area = (right - left + 1) * (bottom - top + 1);
      final mean = sum / area;
      final deviation = sqrt(max(0.0, square / area - mean * mean));
      final threshold = mean * (1 + k * (deviation / dynamicRange - 1));
      output[y * width + x] = pixels[y * width + x] <= threshold ? 0 : 255;
    }
  }
  return output;
}

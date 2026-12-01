import 'dart:math';
import 'dart:typed_data';

import 'package:nursery/core/document_scanner/processing/image_helper.dart';
import 'package:nursery/models/sobel_result.dart';

const _sobelX = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
const _sobelY = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

SobelResult detectGradients(Uint8List pixels, int width, int height) {
  validatePixelBuffer(pixels, width, height);
  final gx = Int16List(pixels.length);
  final gy = Int16List(pixels.length);
  final magnitude = Uint16List(pixels.length);
  for (var y = 1; y < height - 1; y++) {
    for (var x = 1; x < width - 1; x++) {
      var dx = 0;
      var dy = 0;
      for (var ky = -1; ky <= 1; ky++) {
        for (var kx = -1; kx <= 1; kx++) {
          final kernel = (ky + 1) * 3 + kx + 1;
          final value = pixels[(y + ky) * width + x + kx];
          dx += value * _sobelX[kernel];
          dy += value * _sobelY[kernel];
        }
      }
      final index = y * width + x;
      gx[index] = dx;
      gy[index] = dy;
      magnitude[index] = dx.abs() + dy.abs();
    }
  }
  return SobelResult(gx: gx, gy: gy, magnitude: magnitude);
}

Uint8List applyCanny(
  SobelResult sobel,
  int width,
  int height, {
  int lowThreshold = 40,
  int highThreshold = 100,
}) {
  final count = width * height;
  if (width <= 0 ||
      height <= 0 ||
      sobel.gx.length != count ||
      sobel.gy.length != count ||
      sobel.magnitude.length != count) {
    throw ArgumentError('Invalid image dimensions or Sobel data.');
  }
  if (lowThreshold < 0 || highThreshold <= lowThreshold) {
    throw ArgumentError('Invalid Canny thresholds.');
  }
  final suppressed = Uint16List(count);
  for (var y = 1; y < height - 1; y++) {
    for (var x = 1; x < width - 1; x++) {
      final i = y * width + x;
      var angle = atan2(sobel.gy[i], sobel.gx[i]) * 180 / pi;
      if (angle < 0) angle += 180;
      final a = angle < 22.5 || angle >= 157.5
          ? i - 1
          : angle < 67.5
          ? i - width + 1
          : angle < 112.5
          ? i - width
          : i - width - 1;
      final b = angle < 22.5 || angle >= 157.5
          ? i + 1
          : angle < 67.5
          ? i + width - 1
          : angle < 112.5
          ? i + width
          : i + width + 1;
      if (sobel.magnitude[i] >= sobel.magnitude[a] &&
          sobel.magnitude[i] >= sobel.magnitude[b]) {
        suppressed[i] = sobel.magnitude[i];
      }
    }
  }
  final state = Uint8List(count);
  final queue = Int32List(count);
  var tail = 0;
  for (var i = 0; i < count; i++) {
    if (suppressed[i] >= highThreshold) {
      state[i] = 2;
      queue[tail++] = i;
    } else if (suppressed[i] >= lowThreshold) {
      state[i] = 1;
    }
  }
  var head = 0;
  while (head < tail) {
    final i = queue[head++];
    final x = i % width;
    final y = i ~/ width;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        final nx = x + dx;
        final ny = y + dy;
        if ((dx == 0 && dy == 0) ||
            nx < 0 ||
            nx >= width ||
            ny < 0 ||
            ny >= height) {
          continue;
        }
        final neighbor = ny * width + nx;
        if (state[neighbor] == 1) {
          state[neighbor] = 2;
          queue[tail++] = neighbor;
        }
      }
    }
  }
  return Uint8List.fromList(
    List.generate(count, (i) => state[i] == 2 ? 255 : 0),
  );
}

Uint8List morphologicalClosing(
  Uint8List pixels,
  int width,
  int height, {
  int kernelSize = 3,
}) {
  validatePixelBuffer(pixels, width, height);
  if (kernelSize < 1 || kernelSize.isEven) {
    throw ArgumentError.value(kernelSize, 'kernelSize');
  }
  final radius = kernelSize ~/ 2;
  final horizontalDilation = Uint8List(pixels.length);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final rowOffset = y * width;
      for (var dx = -radius; dx <= radius; dx++) {
        final nx = x + dx;
        if (nx >= 0 && nx < width && pixels[rowOffset + nx] > 0) {
          horizontalDilation[rowOffset + x] = 255;
          break;
        }
      }
    }
  }
  final dilated = Uint8List(pixels.length);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      for (var dy = -radius; dy <= radius; dy++) {
        final ny = y + dy;
        if (ny >= 0 && ny < height && horizontalDilation[ny * width + x] > 0) {
          dilated[y * width + x] = 255;
          break;
        }
      }
    }
  }

  final horizontalErosion = Uint8List(pixels.length);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      var foreground = true;
      for (var dx = -radius; dx <= radius; dx++) {
        final nx = x + dx;
        if (nx >= 0 && nx < width && dilated[y * width + nx] == 0) {
          foreground = false;
          break;
        }
      }
      if (foreground) horizontalErosion[y * width + x] = 255;
    }
  }

  final result = Uint8List(pixels.length);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      var foreground = true;
      for (var dy = -radius; dy <= radius; dy++) {
        final ny = y + dy;
        if (ny >= 0 && ny < height && horizontalErosion[ny * width + x] == 0) {
          foreground = false;
          break;
        }
      }
      if (foreground) result[y * width + x] = 255;
    }
  }
  return result;
}
